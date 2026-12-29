import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from detector import Box
from fusion import Fusion, combine
from hub import Hub
from locate import Locator
from output import draw_overlay
from tools.benchmark_tracking import hello, simulate
from tracking import Tracker, associate


def obs(x, y=2., c=.9):
    return dict(x=x, y=y, u=960, v=540, conf=c)


def frame(dev, t, *objs):
    return dict(type='frame', dev=dev, t=t, seq=int(t*1000), objs=list(objs))


class Local(unittest.TestCase):
    def test_two_pass(self):
        tr = Tracker()
        tr.update(0, [], [obs(1)])
        self.assertFalse(tr.tracks)
        start = [obs(1), obs(3)]
        tr.update(.1, start)
        weak = [obs(1.2, c=.2)]
        strong = [obs(3.1)]
        tr.update(.2, strong, weak)
        self.assertGreater(tr.tracks[1].state[0], 1)
        self.assertNotIn('track_id', weak[0])
        self.assertEqual(strong[0]['track_id'], 2)
        self.assertEqual(len(tr.tracks), 2)

    def test_crossing(self):
        tr = Tracker()
        for i in range(21):
            a, b = obs(1 + .1*i, 2), obs(3 - .1*i, 2.08)
            tr.update(i*.1, [a, b] if i%2 == 0 else [b, a])
            self.assertEqual((a['track_id'], b['track_id']), (1, 2))

    def test_expiry(self):
        tr = Tracker()
        tr.update(0, [obs(1)])
        self.assertEqual(len(tr.update(.25, [])), 1)
        self.assertFalse(tr.update(.5, []))
        rows = [obs(1)]
        tr.update(.9, rows)
        self.assertEqual(rows[0]['track_id'], 2)

    def test_assignment_not_greedy(self):
        pairs = associate([(0,0),(.4,0)], [(.1,0),(-.2,0)], .5)
        self.assertEqual(pairs, [(0,1),(1,0)])

    def test_overlay(self):
        tr = Tracker()
        loc = Locator()
        img = np.zeros((720,1280,3), np.uint8)
        loc.match_frame_size(1280,720)
        for i in range(3):
            box = Box(600,50,680+i*4,360,.9)
            records = [loc.project(box)]
            tr.update(i/10, records)
            draw_overlay(img, loc, records, [box], tracker=tr)
        self.assertTrue(img.any())


class Multi(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.clock = 0
        self.path = self.directory/'test.csv'
        self.f = Fusion(self.path, clock=lambda: self.clock)
        self.addCleanup(self.f.close)
        for dev in 'AB':
            self.f.register(hello(dev))

    def test_weight_and_skew(self):
        later = dict(obs(1.35, c=.8), vx=1)
        rows = combine(frame('A', 1, obs(1,c=.4), obs(4)), frame('B', 1.05, later))
        self.assertEqual([r['kind'] for r in rows], ['dual','single'])
        self.assertAlmostEqual(rows[0]['x'], 1.2)
        self.assertAlmostEqual(rows[0]['gap'], .30)

    def test_reorder_cross_window_and_late(self):
        self.f.push(frame('B', 100.11, obs(1.1)))
        self.f.push(frame('A', 100.09, obs(1.0)))
        self.clock = .2
        data = self.f.snapshot()
        self.assertEqual(data['counts']['dual'], 1)
        self.f.push(frame('B', 99., obs(1.1)))
        self.f.flush(force=True)
        self.assertEqual(self.f.counts['late_frames'], 1)
        self.clock = 2.
        self.assertFalse(self.f.snapshot()['targets'])

    def test_skew_and_distance_gates(self):
        self.f.push(frame('A', 1., obs(1)))
        self.f.push(frame('B', 1.09, obs(1)))
        self.f.push(frame('A', 2., obs(1)))
        self.f.push(frame('B', 2.01, obs(3)))
        self.f.flush(force=True)
        self.assertEqual(self.f.counts['dual'], 0)
        self.assertEqual(self.f.counts['single'], 4)

    def test_inconsistent_order_and_missing_hash(self):
        b = hello('B')
        b['corners_world'] = b['corners_world'][::-1]
        self.f.register(b)
        self.assertTrue(self.f.reason)
        self.f.push(frame('A', 1., obs(1)))
        self.assertEqual(self.f.counts['blocked_frames'], 1)
        self.f.register(hello('B'))
        self.assertFalse(self.f.reason)
        self.f.register(dict(dev='B'))
        self.assertTrue(self.f.reason)

    def test_hub_preserves_raw_and_flushes(self):
        path = self.directory/'hub.csv'
        hub = Hub(path)
        try:
            with redirect_stdout(io.StringIO()):
                for dev in 'AB':
                    hub.on_message(hello(dev))
                    hub.on_message(frame(dev, 5., obs(1)))
            hub.fusion.flush(force=True)
            self.assertTrue(hub.draw().any())
            self.assertEqual(hub.stats()['fusion']['counts']['dual'], 1)
            hub.on_message(frame('A', 5.1))
            hub.on_message(frame('B', 5.1))
        finally:
            hub.close()
        with path.open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)
        with hub.fused_path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['kind'] for r in rows], ['dual','predicted'])
        self.assertEqual(len(json.loads(rows[0]['sources'])), 2)
        self.assertEqual(rows[0]['global_id'], rows[1]['global_id'])

    def test_fixed_simulation(self):
        report = simulate(self.directory)
        self.assertEqual(report['static']['complete'], 9)
        self.assertEqual(sum(p['n'] for p in report['static']['points']), 360)
        errors = report['static']['mean']
        self.assertLess(errors['dual'], errors['filtered'])
        self.assertLess(errors['filtered'], errors['raw'])
        self.assertEqual(report['walk']['global_ids'], 1)
        self.assertEqual(report['walk']['counts']['predicted'], 3)

class DetectionBoundary(unittest.TestCase):
    def test_low_candidates_do_not_change_high_count(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, MagicMock
        from detector import PersonDetector
        def tensor(values):
            return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(values)))
        boxes = MagicMock(xyxy=tensor([[0,0,70,200],[5,5,80,175],[3,3,15,15]]),
                                conf=tensor([.9,.2,.7]))
        boxes.__len__.return_value = 3
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=boxes)]
        det = PersonDetector.__new__(PersonDetector)
        det.__dict__.update(model=model, conf=.4, min_box_h=40, device='cpu', half=False,
                            iou=.45, imgsz=640, collect_weak=True)
        good = det.detect(None)
        self.assertEqual(model.predict.call_args.kwargs['conf'], .1)
        self.assertEqual((len(good), len(det.weak_boxes)), (1,1))
        self.assertEqual(det.last_stats, dict(raw=2, drop_height=1, kept=1))
