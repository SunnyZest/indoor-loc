"""脚部关键点定位与多视角几何融合测试。"""
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np

import protocol
from detector import Box, PersonDetector
from fusion import Fusion
from locate import Locator
from multiview import GroundModel, fuse_frames, fuse_observations
from output import draw_overlay
from pose import FootKeypointEstimator, ankle_foot_point, match_feet, refine_box_foot_point
from tracking import PALETTE, Tracker

WORLD = [[0, 0], [6, 0], [6, 4], [0, 4]]


def hello(dev, H=None, foot_mode='box'):
    msg = dict(type='hello', dev=dev, corners_world=WORLD,
               world_hash=protocol.world_hash(WORLD), image_size=[1920, 1080],
               foot_mode=foot_mode)
    if H is not None:
        msg['H'] = np.asarray(H, dtype=float).tolist()
    return msg


def frame(dev, t, *objs, **extra):
    msg = dict(type='frame', dev=dev, t=t, seq=int(round(t * 1000)), objs=list(objs))
    msg.update(extra)
    return msg


def obs(x, y, conf=.9, u=960, v=540):
    return dict(x=x, y=y, conf=conf, u=u, v=v)


class FootKeypoints(unittest.TestCase):
    def test_ankle_midpoint_weighted(self):
        pts = np.zeros((17, 2), dtype=float)
        conf = np.zeros(17, dtype=float)
        pts[15], pts[16] = (100.0, 200.0), (110.0, 204.0)
        conf[15], conf[16] = 0.9, 0.7
        u, v = ankle_foot_point(pts, conf, 0.25, 1920, 1080)
        self.assertAlmostEqual(u, (100 * .9 + 110 * .7) / 1.6)
        self.assertAlmostEqual(v, (200 * .9 + 204 * .7) / 1.6)
        conf[16] = 0.1
        self.assertEqual(ankle_foot_point(pts, conf, 0.25, 1920, 1080), (100.0, 200.0))
        self.assertIsNone(ankle_foot_point(pts, np.zeros(17), 0.25, 1920, 1080))

    def test_match_feet_one_to_one(self):
        boxes = [Box(0, 0, 100, 200, .9), Box(200, 0, 300, 200, .9)]
        pd = [dict(box=(0, 0, 100, 200), foot=(50, 190), conf=.9),
              dict(box=(202, 0, 302, 200), foot=(250, 198), conf=.9)]
        feet = match_feet(boxes, pd, .5)
        self.assertEqual(feet, {0: (50.0, 190.0), 1: (250.0, 198.0)})
        pd[1]['foot'] = None
        self.assertEqual(match_feet(boxes, pd, .5), {0: (50.0, 190.0)})

    def test_locator_prefers_pose_foot(self):
        loc = Locator()
        plain = Box(800, 300, 900, 600, .9)
        posed = Box(800, 300, 900, 600, .9, 850, 580)
        self.assertEqual(loc.foot_point(plain), (850.0, 600.0))
        self.assertEqual(loc.foot_point(posed), (850.0, 580.0))
        r1 = loc.project_boxes([plain], no_region=True)[0][0]
        r2 = loc.project_boxes([posed], no_region=True)[0][0]
        self.assertNotAlmostEqual(r1['y'], r2['y'], places=4)

    def test_estimator_fallback_and_annotate(self):
        with tempfile.TemporaryDirectory() as d:
            missing = os.path.join(d, 'missing-pose.pt')
            auto = FootKeypointEstimator(weights=missing, mode='auto')
            self.assertFalse(auto.enabled)
            self.assertIn('fallback', auto.reason)
            with self.assertRaises(FileNotFoundError):
                FootKeypointEstimator(weights=missing, mode='pose')
            self.assertFalse(FootKeypointEstimator(weights=missing, mode='box').enabled)

            auto.enabled = True
            auto.iou_thres = 0.5
            auto.last_foot_count = 0
            auto.estimate = lambda f: [dict(box=(0, 0, 100, 200), conf=.9, foot=(52, 190))]
            boxes = [Box(0, 0, 100, 200, .9), Box(300, 0, 400, 200, .9)]
            out = auto.annotate_boxes(np.zeros((480, 640, 3), np.uint8), boxes)
            self.assertEqual(out[0].foot_u, 52)
            self.assertEqual(out[0].foot_v, 190)
            self.assertIsNone(out[1].foot_u)
            self.assertEqual(auto.last_foot_count, 1)

    def test_refine_stride_and_sole_compensation(self):
        # 迈步场景：左脚悬空较高 (v=330)，右脚触地较低 (v=440)，框底 y2=460
        box = Box(800, 100, 940, 460, .9)
        pts = np.zeros((17, 2), dtype=float)
        conf = np.zeros(17, dtype=float)
        pts[15], pts[16] = (840.0, 330.0), (890.0, 440.0)
        conf[15], conf[16] = 0.85, 0.85
        u, v = refine_box_foot_point(box, pts, conf, 0.25, 1920, 1080)
        # 不应被悬空脚拉到小腿中部 (~385)，而应贴近支撑脚与鞋底 (>= 440 且 <= 460)
        self.assertGreaterEqual(v, 440.0)
        self.assertLessEqual(v, 460.0)
        self.assertGreater(u, 875.0)
        # 落在框上半部的异常伪脚踝（膝盖误检）应被剔除
        pts[15], pts[16] = (850.0, 130.0), (870.0, 150.0)
        self.assertIsNone(refine_box_foot_point(box, pts, conf, 0.25, 1920, 1080))

    def test_overlay_pose_box_uses_track_color(self):
        loc = Locator('calib_cam-A.json')
        tr = Tracker()
        frame_img = np.full((1080, 1920, 3), 180, dtype=np.uint8)
        # 姿态落脚点与框底中点不同，验证检测框依然命中轨迹配色而非默认纯绿
        box = Box(1050, 10, 1220, 460, .88, 1135.0, 445.0)
        records, _ = loc.project_boxes([box])
        self.assertEqual(len(records), 1)
        tr.update(1.0, records)
        draw_overlay(frame_img, loc, records, [box], fps=18.5, tracker=tr)
        expected_color = PALETTE[tr.tracks[1].color % len(PALETTE)]
        self.assertEqual(tuple(int(c) for c in frame_img[10, 1100]), expected_color)


class DetectorFilters(unittest.TestCase):
    def _det(self, boxes, confs):
        def tensor(values):
            return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(values)))

        b = MagicMock(xyxy=tensor(boxes), conf=tensor(confs))
        b.__len__.return_value = len(boxes)
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=b)]
        det = PersonDetector.__new__(PersonDetector)
        det.__dict__.update(model=model, conf=.4, min_box_h=40, device='cpu', half=False,
                            iou=.45, imgsz=640, collect_weak=False, ref_height=1080.0,
                            foot_estimator=None, foot_mode='box', foot_pixel_sigma=4.0)
        return det

    def test_nested_duplicate_suppressed(self):
        det = self._det([[0, 0, 100, 200], [20, 40, 80, 160]], [.9, .8])
        kept = det.detect(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(len(kept), 1)
        self.assertEqual(det.last_stats.get('drop_duplicate'), 1)

    def test_low_conf_requires_pose_confirmation(self):
        det = self._det([[0, 0, 100, 200], [300, 0, 400, 200]], [.85, .55])
        est = SimpleNamespace(enabled=True, last_foot_count=1)
        est.annotate_boxes = lambda frame, boxes: [boxes[0]._replace(foot_u=50, foot_v=190), boxes[1]]
        det.foot_estimator = est
        kept = det.detect(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual([float(b.conf) for b in kept], [.85])
        self.assertEqual(det.last_stats.get('drop_pose'), 1)
        self.assertEqual(det.last_stats.get('kept'), 1)
        # 高置信框即使没有脚部关键点也保留
        det2 = self._det([[0, 0, 100, 200]], [.8])
        det2.foot_estimator = SimpleNamespace(enabled=True, last_foot_count=0,
                                              annotate_boxes=lambda f, bs: bs)
        self.assertEqual(len(det2.detect(np.zeros((720, 1280, 3), np.uint8))), 1)


class MultiView(unittest.TestCase):
    def test_jacobian_covariance_anisotropic(self):
        H = [[0.01, 0, 0], [0, 0.02, 0], [0, 0, 1]]
        m = GroundModel(H, image_size=(1000, 1000), pixel_sigma=4.0, calib_sigma=0.08)
        cov = m.covariance(100, 100, 1.0)
        self.assertAlmostEqual(cov[0, 0], (4 * .01) ** 2 + .08 ** 2, places=8)
        self.assertAlmostEqual(cov[1, 1], (4 * .02) ** 2 + .08 ** 2, places=8)
        self.assertAlmostEqual(cov[0, 1], 0.0, places=10)
        # 同一世界点在 2 倍分辨率画面里像素误差对应更小的地面方差（标定项不变）
        cov2 = m.covariance(200, 200, 1.0, frame_size=(2000, 2000))
        self.assertAlmostEqual(cov2[0, 0], (4 * .005) ** 2 + .08 ** 2, places=8)

    def test_information_filter_weights(self):
        o1 = dict(x=0.0, y=0.0, conf=.9, cov=np.diag([.01, .01]))
        o2 = dict(x=0.5, y=0.0, conf=.9, cov=np.diag([.04, .04]))
        x, y, cov = fuse_observations([o1, o2])
        self.assertAlmostEqual(x, 0.1)
        self.assertAlmostEqual(y, 0.0)
        self.assertAlmostEqual(cov[0, 0], 0.008)

    def test_three_view_fusion_and_gate(self):
        H = np.eye(3)
        models = {d: GroundModel(H, image_size=(1920, 1080),
                                 pixel_sigma=0.1, calib_sigma=0.1) for d in 'ABC'}
        frames = [frame('A', 10.0, obs(1.0, 2.0)),
                  frame('B', 10.0, obs(1.02, 2.0)),
                  frame('C', 10.0, obs(1.04, 2.0))]
        rows = fuse_frames(frames, models, t=10.0)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r['kind'], 'multi')
        self.assertEqual(r['n_views'], 3)
        self.assertEqual(len(r['sources']), 3)
        self.assertAlmostEqual(r['x'], 1.02, places=6)
        self.assertAlmostEqual(r['y'], 2.0, places=6)

        frames2 = [frame('A', 10.0, obs(1.0, 2.0)),
                   frame('B', 10.0, obs(3.0, 2.0)),
                   frame('C', 10.0, obs(3.02, 2.0))]
        rows2 = fuse_frames(frames2, models, t=10.0)
        kinds = sorted(x['kind'] for x in rows2)
        self.assertEqual(kinds, ['dual', 'single'])
        dual = [x for x in rows2 if x['kind'] == 'dual'][0]
        self.assertAlmostEqual(dual['x'], 3.01, places=6)

    def test_fusion_three_devices_and_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'fused.csv'
            clock = [0.0]
            f = Fusion(path, clock=lambda: clock[0])
            H = np.eye(3)
            for dev in 'ABC':
                f.register(hello(dev, H))
            self.assertEqual(f.reason, '')
            for dev in 'ABC':
                f.push(frame(dev, 100.0, obs(1.0, 2.0), frame_size=[1920, 1080]))
            clock[0] = 1.0
            snap = f.snapshot()
            self.assertEqual(snap['counts'].get('multi'), 1)
            self.assertEqual(snap['targets'][0]['kind'], 'multi')
            json.dumps(snap)   # 快照必须可 JSON 序列化（cov 已剔除）
            f.close()
            with path.open(encoding='utf-8') as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]['kind'], 'multi')
            self.assertEqual(rows[0]['n_views'], '3')
            self.assertEqual(len(json.loads(rows[0]['sources'])), 3)
            self.assertNotEqual(rows[0]['sigma_m'], '')

    def test_max_views_pauses_fusion(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'fused.csv'
            f = Fusion(path)
            for dev in 'ABCDE':
                f.register(hello(dev, np.eye(3)))
            self.assertIn('超过4路', f.reason)
            self.assertTrue(f.worlds)
            f.push(frame('A', 1.0, obs(1.0, 2.0)))
            self.assertEqual(f.counts.get('blocked_frames'), 1)
            f.close()

    def test_hub_live_clock_skew_auto_sync(self):
        import io
        import time
        from contextlib import redirect_stdout
        from hub import Hub
        with tempfile.TemporaryDirectory() as d:
            center = Hub(Path(d) / 'hub.csv')
            try:
                with redirect_stdout(io.StringIO()):
                    center.on_message(hello('cam-A', np.eye(3)))
                    center.on_message(hello('cam-B', np.eye(3)))
                # 模拟两台笔记本系统时钟相差 1.5 秒，但物理上同一时刻发包
                for k in range(5):
                    now = time.time()
                    center.on_message(frame('cam-A', now - 0.02, obs(2.0, 2.0)))
                    center.on_message(frame('cam-B', now + 1.48, obs(2.05, 2.0)))
                    time.sleep(0.02)
                center.fusion.flush(force=True)
                st = center.stats()
                self.assertTrue(st['clock_synced'].get('cam-B'))
                self.assertGreaterEqual(st['fusion']['counts'].get('dual', 0), 2)
            finally:
                center.close()


if __name__ == '__main__':
    unittest.main()
