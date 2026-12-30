"""新增能力回归：标定校验/留出点/ROI、自适应框高、时间基准、畸变加载、召回匹配。"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import cv2
import numpy as np

import calib
from capture import FrameSource
from detector import PersonDetector
from metrics import match_detections


class CalibrationUpgrade(unittest.TestCase):
    PIXEL = [[100, 100], [500, 120], [480, 500], [80, 480]]
    WORLD = [[0, 0], [6, 0], [6, 4], [0, 4]]

    def test_holdout_and_roi(self):
        base = calib.solve(self.PIXEL, self.WORLD)
        H = np.array(base['H'])
        p = np.linalg.inv(H).dot(np.array([3.0, 2.0, 1.0]))
        u, v = p[0] / p[2], p[1] / p[2]
        roi = [[0, 0], [640, 0], [640, 480], [0, 480]]
        res = calib.solve(self.PIXEL, self.WORLD, holdout=[(u, v, 3.0, 2.0)],
                          roi_polygon=roi, roi_source='full')
        self.assertAlmostEqual(res['holdout_mean_error_m'], 0.0, places=6)
        self.assertEqual(res['roi_source'], 'full')
        self.assertEqual(res['valid_polygon'][2], [640.0, 480.0])
        self.assertAlmostEqual(res['check_mean_error_m'], 0.0, places=6)
        self.assertIn('check_note', res)

    def test_holdout_error_is_reported(self):
        base = calib.solve(self.PIXEL, self.WORLD)
        H = np.array(base['H'])
        p = np.linalg.inv(H).dot(np.array([3.0, 2.0, 1.0]))
        u, v = p[0] / p[2], p[1] / p[2]
        res = calib.solve(self.PIXEL, self.WORLD, holdout=[(u, v, 4.0, 2.0)])
        self.assertGreater(res['holdout_mean_error_m'], 0.5)
        self.assertEqual(res['holdout_points'][0]['u'], u)

    def test_bowtie_rejected(self):
        bowtie = [[100, 100], [500, 120], [100, 500], [480, 480]]
        with self.assertRaises(ValueError):
            calib.solve(bowtie, self.WORLD)

    def test_parse_observations_and_roi(self):
        obs = calib.parse_observations('1,2,0,0;3,4,6,0;5,6,6,4;7,8,0,4;9,10,3,2')
        self.assertEqual(len(obs), 5)
        poly, src = calib.build_roi('full', 1920, 1080)
        self.assertEqual(src, 'full')
        self.assertEqual(poly[2], [1920.0, 1080.0])
        poly2, src2 = calib.build_roi('100,100;900,100;900,700;100,700', 1920, 1080)
        self.assertEqual(src2, 'custom')
        self.assertEqual(len(poly2), 4)


class AdaptiveMinBoxH(unittest.TestCase):
    def _det(self):
        det = PersonDetector.__new__(PersonDetector)
        det.__dict__.update(model=Mock(), conf=.4, min_box_h=40, device='cpu', half=False,
                            iou=.45, imgsz=640, collect_weak=False, ref_height=1080.0)
        return det

    def test_scale_by_frame_height(self):
        det = self._det()
        self.assertAlmostEqual(det.min_height_for(np.zeros((1080, 1920, 3), np.uint8)), 40.0)
        self.assertAlmostEqual(det.min_height_for(np.zeros((720, 1280, 3), np.uint8)), 40 * 720 / 1080)
        self.assertAlmostEqual(det.min_height_for(None), 40.0)

    def test_detect_uses_scaled_threshold(self):
        def tensor(values):
            return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(values)))

        boxes = MagicMock(xyxy=tensor([[0, 0, 70, 30], [5, 5, 80, 30]]),
                          conf=tensor([.9, .9]))
        boxes.__len__.return_value = 2
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=boxes)]
        det = self._det()
        det.model = model
        frame = np.zeros((720, 1280, 3), np.uint8)   # 缩放后阈值 26.67，高 30 保留、高 25 丢弃
        kept = det.detect(frame)
        self.assertEqual(len(kept), 1)
        self.assertEqual(det.last_stats, dict(raw=2, drop_height=1, kept=1))


class SourceTime(unittest.TestCase):
    def test_offline_timeline_is_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(3):
                cv2.imwrite(os.path.join(d, '%d.png' % i), np.zeros((240, 320, 3), np.uint8))
            src = FrameSource(d, fps=10.0, camera_file=None)
            ok, _ = src.read()
            self.assertTrue(ok)
            self.assertAlmostEqual(src.timestamp(), 0.0)
            self.assertAlmostEqual(src.clock(), 0.0)
            src.read()
            self.assertAlmostEqual(src.timestamp(), 0.1)
            self.assertAlmostEqual(src.clock(), 0.1)
            src.release()

    def test_camera_file_applied_and_mismatch_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            img_path = os.path.join(d, '0.png')
            cv2.imwrite(img_path, np.zeros((240, 320, 3), np.uint8))
            cam_path = os.path.join(d, 'camera.json')
            cam = {'camera_matrix': [[300., 0, 160], [0, 300, 120], [0, 0, 1]],
                   'dist_coeffs': [0, 0, 0, 0], 'image_size': [320, 240]}
            Path(cam_path).write_text(json.dumps(cam), encoding='utf-8')
            src = FrameSource(d, camera_file=cam_path)
            with contextlib.redirect_stdout(io.StringIO()):
                ok, frame = src.read()
            self.assertTrue(ok)
            self.assertTrue(src.camera_loaded)
            self.assertEqual(frame.shape, (240, 320, 3))
            src.release()

            bad = dict(cam, image_size=[640, 480])
            Path(cam_path).write_text(json.dumps(bad), encoding='utf-8')
            src2 = FrameSource(d, camera_file=cam_path)
            with contextlib.redirect_stdout(io.StringIO()):
                ok, frame2 = src2.read()
            self.assertTrue(ok)
            self.assertFalse(src2.camera_loaded)
            self.assertEqual(frame2.shape, (240, 320, 3))
            src2.release()


class RecallMatching(unittest.TestCase):
    def test_one_to_one_matching(self):
        gts = [(0, 0, 10, 10), (20, 0, 30, 10)]
        dets = [(0, 0, 10, 10), (1, 0, 11, 10), (50, 50, 60, 60)]
        self.assertEqual(match_detections(gts, dets, 0.5), 1)
        self.assertEqual(match_detections(gts, [(0, 0, 10, 10), (20, 0, 30, 10)], 0.5), 2)
        self.assertEqual(match_detections(gts, [], 0.5), 0)

    def test_recall_accepts_mot_layout_dir(self):
        from unittest.mock import patch
        import metrics
        from detector import Box
        with tempfile.TemporaryDirectory() as d:
            img1, gt_dir = os.path.join(d, 'img1'), os.path.join(d, 'gt')
            os.makedirs(img1)
            os.makedirs(gt_dir)
            cv2.imwrite(os.path.join(img1, '000001.jpg'), np.zeros((480, 640, 3), np.uint8))
            Path(gt_dir, 'gt.txt').write_text('1,1,10,20,30,60,1,1,1\n', encoding='utf-8')

            class FakeDet:
                def __init__(self, *a, **k):
                    pass

                def warmup(self, n):
                    pass

                def detect(self, frame):
                    return [Box(10, 20, 40, 80, .9)]

            args = SimpleNamespace(seq=d, gt=os.path.join(gt_dir, 'gt.txt'), min_visibility=0.0,
                                   weights='x', imgsz=640,
                                   conf=.4, min_box_h=40, device='cpu', camera='none',
                                   iou_thres=.5, max_frames=0,
                                   report=os.path.join(d, 'metrics.txt'), threshold=.9)
            with patch('detector.PersonDetector', FakeDet), contextlib.redirect_stdout(io.StringIO()) as out:
                metrics.cmd_recall(args)
            text = out.getvalue()
            self.assertIn('召回率    = 1.0000', text)
            self.assertIn('精确率    = 1.0000', text)


if __name__ == '__main__':
    unittest.main()
