import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree
from zipfile import ZipFile

from experiment import Experiment
from experiment_export import archive
from metrics import cmd_locate


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = 10.
        self.exp = Experiment(self.root, 'cam-A', lambda: self.now)
        self.camera = dict(world=[[0, 0], [6, 0], [6, 4], [0, 4]])
        self.truth = [[x, y] for y in (1, 2, 3) for x in (1, 3, 5)]
        self.exp.connect(self.camera)
        self.exp.feed(0, self.now, [], {})
        self.exp.start(self.truth, 3)
        self.key = self.exp.run['id']

    def take(self, pid, offsets):
        self.exp.sample(self.key, pid)
        x, y = self.truth[pid-1]
        start = self.now
        for seq, dx in enumerate(offsets):
            self.now = start + 3 * seq / len(offsets)
            rec = dict(x=x+(0 if dx in (None, 'many') else dx), y=y, u=12, v=23, conf=.8)
            records = [] if dx is None else [rec] * (2 if dx == 'many' else 1)
            self.exp.feed(seq, self.now, records, dict(raw=len(records)))
        self.now = start + 3
        return self.exp.state()['run']

    def test_invalid_truth_and_history_paths(self):
        for xy in ([9, 9], [1, 1], [float('nan'), 3]):
            with self.assertRaises(ValueError):
                self.exp.start(self.truth[:8]+[xy], 3)
        with self.assertRaises(ValueError):
            self.exp.load('../file')
        self.assertEqual(self.exp.history(), [self.key])

    def test_invalid_frames_and_retry(self):
        first = self.take(1, [0]*19 + [None, 'many', float('nan')])
        self.assertEqual(first['points'][0]['total'], 22)
        self.assertEqual(first['points'][0]['valid'], 19)
        self.assertIsNone(first['mean'])
        good = self.take(1, [.1]*20)
        self.assertEqual(good['complete'], 1)
        self.assertEqual(self.take(1, [None]*21), good)
        self.assertEqual(self.take(1, [.2]*22)['points'][0]['valid'], 22)

    def test_interruptions(self):
        self.exp.sample(self.key, 1)
        self.exp.feed(1, self.now-.01, [], {})
        self.assertEqual(self.exp.state()['progress']['total'], 0)
        with self.assertRaises(ValueError):
            self.exp.sample(self.key, 2)
        self.exp.cancel(self.key)
        self.exp.sample(self.key, 3)
        self.exp.disconnect()
        self.assertIsNone(self.exp.state()['progress'])
        self.exp.connect(dict(self.camera, H='changed'))
        self.exp.feed(0, self.now, [], {})
        with self.assertRaises(ValueError):
            self.exp.sample(self.key, 1)

    def test_complete_and_export(self):
        for pid in range(1, 10):
            result = self.take(pid, [-.5, .5]*10 if pid == 1 else [.05]*30)
        self.assertEqual(result['verdict'], '通过')
        self.assertAlmostEqual(result['mean'], .1)
        self.assertAlmostEqual(result['points'][0]['bias'], 0)
        data = self.exp.load(self.key)
        with ZipFile(io.BytesIO(archive(data))) as z:
            self.assertEqual(len(z.namelist()), 7)
            for chart in ('positions.svg', 'errors.svg'):
                ElementTree.fromstring(z.read(chart))
            self.assertEqual(json.loads(z.read('summary.json'))['complete'], 9)
            z.extractall(self.root)
        args = SimpleNamespace(csv=self.root/'results.csv', gt=self.root/'groundtruth.csv',
                               report=self.root/'report.txt', threshold=.3, min_samples=20)
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cmd_locate(args), 0)
        self.assertIn('0.1000 m', out.getvalue())
        with args.csv.open(encoding='utf-8-sig') as f:
            self.assertEqual(len(list(csv.DictReader(f))), 260)

    def test_opposite_offsets_fail(self):
        for pid in range(1, 10):
            result = self.take(pid, [-.5, .5]*10)
        self.assertEqual(result['verdict'], '未通过')

    def test_capture_pipeline(self):
        import time
        import numpy as np
        from detector import Box
        from locate import Locator
        from node import run_loop
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        src = SimpleNamespace(read=lambda: (True, frame), size_of=lambda f: (1280, 720))
        detector = SimpleNamespace(detect=lambda f: [Box(600, 100, 680, 360, .9)],
                                   last_stats={'raw': 1})
        messages = []
        self.exp.clock = time.monotonic
        self.exp.feed(0, time.monotonic(), [], {})
        self.exp.sample(self.key, 5)
        run_loop('A', src, detector, Locator(), SimpleNamespace(send=messages.append),
                 max_frames=1, on_observation=self.exp.feed)
        row = self.exp.active['rows'][0]
        self.assertAlmostEqual(row['t'], messages[0]['t'], places=3)
        self.assertEqual(row['status'], 'ok')
        self.assertAlmostEqual(row['x'], 3.04055, places=4)
