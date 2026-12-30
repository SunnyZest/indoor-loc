"""M3 坐标解算：落脚点 + 单应矩阵映射。

几何约定（重要，别搞反）：
    calib.py 求解时用 getPerspectiveTransform(像素点, 世界点)，
    因此 calibration.json 里的 H 是「像素 -> 世界」方向，
    直接正乘即可：  [X, Y, 1]^T = H · [u, v, 1]^T ，再除以第三分量归一化。
    文档里写的 H^-1 是「世界 -> 像素」版本的等价形式，两种写法都对，混用必错。
"""
import json

import cv2
import numpy as np

import config


class Locator:
    def __init__(self, calib_path=config.CALIB_FILE):
        with open(calib_path, 'r', encoding='utf-8') as f:
            calib = json.load(f)

        self.H = np.array(calib['H'], dtype=np.float64)
        # valid_polygon 是独立的有效区域 ROI（可能来自整幅画面/自定义多边形/标定四角）
        poly = calib.get('valid_polygon')
        if not poly:
            poly = calib.get('corners_pixel', [])
        self.valid_polygon = np.array(poly, dtype=np.float32)
        self.roi_source = calib.get('roi_source', 'calib')
        self.image_size = tuple(calib.get('image_size', (0, 0)))
        self.corners_pixel = np.array(calib.get('corners_pixel', []), dtype=np.float64)
        self.corners_world = np.array(calib.get('corners_world', []), dtype=np.float64)

        # 标定分辨率和运行分辨率不一致时，像素坐标要先等比缩放
        self._sx = 1.0
        self._sy = 1.0

    def match_frame_size(self, width, height):
        """把标定时的像素坐标系对齐到当前帧。返回 (sx, sy)。"""
        cw, ch = self.image_size
        if width <= 0 or height <= 0:
            raise ValueError('无效的运行分辨率')
        if cw and ch and width * ch != height * cw:
            raise ValueError('画面 %dx%d 与标定 %dx%d 宽高比不同，请恢复原分辨率或重新标定'
                             % (width, height, cw, ch))
        if cw and ch and (cw != width or ch != height):
            self._sx = width / float(cw)
            self._sy = height / float(ch)
        else:
            self._sx = 1.0
            self._sy = 1.0
        return self._sx, self._sy

    @property
    def frame_scale(self):
        return self._sx, self._sy

    @staticmethod
    def foot_point(box):
        """落脚点：优先用姿态关键点给出的脚部位置，否则用框底边中点。"""
        u = getattr(box, 'foot_u', None)
        v = getattr(box, 'foot_v', None)
        if u is not None and v is not None and np.isfinite([u, v]).all():
            return float(u), float(v)
        return (box.x1 + box.x2) / 2.0, box.y2

    def to_world(self, u, v):
        """像素 -> 世界（米）。返回 (X, Y) 或 None。"""
        p = self.H.dot(np.array([u / self._sx, v / self._sy, 1.0]))
        if not np.isfinite(p).all() or abs(p[2]) < 1e-9:
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def in_region(self, u, v):
        """有效区域判定，使用标定文件里的 valid_polygon（独立 ROI，缺省为标定四点）。"""
        if len(self.valid_polygon) < 3:
            return True
        d = cv2.pointPolygonTest(self.valid_polygon,
                                 (float(u / self._sx), float(v / self._sy)), True)
        return d >= 0.0

    def project_boxes(self, boxes, no_region=False):
        records = []
        stats = {'drop_region': 0, 'drop_projection': 0}
        for box in boxes:
            u, v = self.foot_point(box)
            if not no_region and not self.in_region(u, v):
                stats['drop_region'] += 1
                continue
            xy = self.to_world(u, v)
            if xy is None:
                stats['drop_projection'] += 1
                continue
            records.append({'u': u, 'v': v, 'x': xy[0], 'y': xy[1], 'conf': box.conf})
        return records, stats

    def project(self, box):
        records, _ = self.project_boxes([box])
        return records[0] if records else None

    def polygon_in_frame(self):
        """有效区域多边形在当前帧坐标系下的顶点，供绘制用。"""
        if len(self.valid_polygon) == 0:
            return None
        poly = self.valid_polygon.copy()
        poly[:, 0] *= self._sx
        poly[:, 1] *= self._sy
        return poly.astype(np.int32)
