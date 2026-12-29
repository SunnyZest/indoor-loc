"""Run from the project root: python -m unittest discover -s tests -v"""
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import hub
import main
import metrics
import node
import protocol
from capture import FrameSource
from detector import Box
from diagnostics import frame_path
from locate import Locator


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


class Geometry(unittest.TestCase):
    def test_resize(self):
        for filename in ('calibration.json', 'calib_cam-A.json'):
            loc = Locator(filename)
            center = loc.to_world(960, 540)
            for w, h in [(1280, 720), (3840, 2160), (1920, 1080)]:
                scale = w / 1920
                loc.match_frame_size(w, h)
                self.assertTrue(loc.in_region(w / 2, h / 2))
                self.assertFalse(loc.in_region(0, 0))
                np.testing.assert_allclose(loc.to_world(w / 2, h / 2), center)
                np.testing.assert_allclose(loc.polygon_in_frame(), loc.corners_pixel * scale, atol=1)
                for pixel, world in zip(loc.corners_pixel, loc.corners_world):
                    np.testing.assert_allclose(loc.to_world(*(pixel * scale)), world, atol=1e-6)

    def test_reject_aspect_change(self):
        with self.assertRaisesRegex(ValueError, '重新标定'):
            Locator().match_frame_size(640, 480)

    def test_failed_projection(self):
        loc = Locator()
        loc.H[2] = 0
        records, stats = loc.project_boxes([Box(920, 310, 1000, 540, .9)])
        self.assertFalse(records)
        self.assertEqual(stats, dict(drop_region=0, drop_projection=1))


class Files(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csv = self.root / 'results.csv'
        self.summary = self.root / 'run_summary.json'


class Evaluation(Files):
    def evaluate(self, offsets, count=9, duplicate=False):
        with self.csv.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['frame_id', 'point_id', 'x', 'y'])
            for p in rows(Path('groundtruth.example.csv'))[:count]:
                pid = int(p['point_id'])
                for i, dx in enumerate(offsets):
                    writer.writerow([100 * pid + (0 if duplicate else i), pid,
                                     float(p['X']) + dx, p['Y']])
        args = SimpleNamespace(csv=self.csv, gt='groundtruth.example.csv', min_samples=20,
                               threshold=.3, report=self.root / 'report.txt')
        with redirect_stdout(io.StringIO()) as output:
            code = metrics.cmd_locate(args)
        return code, output.getvalue()

    def test_signed_errors_cannot_cancel(self):
        code, report = self.evaluate([-.5, .5] * 10)
        self.assertEqual(code, 1)
        self.assertIn('0.5000 m', report)

    def test_complete(self):
        self.assertEqual(self.evaluate([.3] * 20)[0], 0)

    def test_incomplete(self):
        for n, count, duplicate in [(20, 8, False), (19, 9, False), (20, 9, True), (0, 0, False)]:
            code, report = self.evaluate([0] * n, count, duplicate)
            self.assertEqual(code, 2)
            self.assertNotIn('PASS', report)


class FakeDetector:
    device, half, imgsz, conf, min_box_h = 'cpu', False, 640, .4, 40

    def __init__(self, **kwargs):
        self.steps = iter([(0, []), (1, []), (0, [Box(0, 0, 30, 100, .8)]),
                           (0, [Box(600, 100, 680, 360, .9)])])

    def warmup(self, n):
        pass

    def detect(self, frame):
        dropped, boxes = next(self.steps)
        self.last_stats = dict(raw=dropped + len(boxes), drop_height=dropped, kept=len(boxes))
        return boxes


class Pipeline(Files):
    def setUp(self):
        super().setUp()
        for i in range(4):
            self.assertTrue(cv2.imwrite(str(self.root / ('%d.png' % i)),
                                        np.zeros((720, 1280, 3), np.uint8)))

    def check_outputs(self):
        self.assertEqual([r['status'] for r in rows(frame_path(self.csv))],
                         ['no_detection', 'too_short', 'outside_region', 'ok'])
        targets = rows(self.csv)
        self.assertEqual(len(targets), 1)
        self.assertEqual((targets[0]['x'], targets[0]['y']), ('3.04', '2.51'))

    def test_local_and_archive(self):
        self.csv.write_text('previous results')
        with patch.object(main, 'PersonDetector', FakeDetector), patch('sys.argv', [
                'main.py', '--source', str(self.root), '--out', str(self.csv),
                '--summary', str(self.summary), '--no-show', '--tag', '5']):
            main.main()
        self.check_outputs()
        self.assertEqual(json.loads(self.summary.read_text())['diagnostics']['raw'], 3)
        self.assertEqual(next(self.root.glob('runs/*/results.csv')).read_text(), 'previous results')
        self.assertEqual(rows(self.csv)[0]['point_id'], '5')

    def test_node_to_hub(self):
        center = hub.Hub(self.csv)
        self.addCleanup(center.close)
        link = SimpleNamespace(send=lambda msg: center.on_message(protocol.decode(protocol.encode(msg))))
        src = FrameSource(self.root)
        self.addCleanup(src.release)
        node.run_loop('cam-A', src, FakeDetector(), Locator(), link)
        self.check_outputs()
        self.assertEqual(center.stats()['diagnostics']['outside_region'], 1)
        link.send(dict(type='frame', dev='old', t=100, objs=[]))
        self.assertEqual(rows(frame_path(self.csv))[-1]['status'], 'unknown')

    def test_bad_resolution_stops_and_reports(self):
        cv2.imwrite(str(self.root / '0.png'), np.zeros((480, 640, 3), np.uint8))
        with patch.object(main, 'PersonDetector', FakeDetector), patch('sys.argv', [
                'main.py', '--source', str(self.root), '--out', str(self.csv),
                '--summary', str(self.summary), '--no-show']):
            with self.assertRaisesRegex(SystemExit, '重新标定'):
                main.main()
        self.assertIn('重新标定', json.loads(self.summary.read_text())['error'])
        self.assertEqual(rows(self.csv), [])


class KnownPoint(Files):
    def check(self, offsets, extra=None):
        from tools import check_known_point
        with self.csv.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['dev', 't', 'obj_idx', 'x', 'y'])
            for i, dx in enumerate(offsets):
                writer.writerow(['cam-A', i, 1, 3 + dx, 2])
        with patch('sys.argv', ['check_known_point.py', '--truth', '3,2',
                                '--csv', str(self.csv)] + (extra or [])), redirect_stdout(io.StringIO()):
            return check_known_point.main()

    def test_check_single_and_missing_device(self):
        self.assertEqual(self.check([.1] * 20), 0)
        self.assertEqual(self.check([-.5, .5] * 10), 1)
        self.assertEqual(self.check([0] * 19), 2)
        self.assertEqual(self.check([0] * 20, ['--dev', 'cam-A', '--dev', 'cam-B']), 2)

    def test_last_window_includes_empty_frames(self):
        frame_path(self.csv).write_text('dev,timestamp\ncam-A,50\n')
        self.assertEqual(self.check([0] * 20, ['--last', '20']), 2)
