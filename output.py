"""M4 结果输出：画面叠加显示 + CSV 记录。

CSV 前 8 列严格按方案表 6-1 定义，第 9 列 point_id 是评测辅助列
（按 1~9 给当前目标打控制点标签，未打标签为 -1），交作业前可以整列删掉。
"""
import csv

import cv2
import numpy as np

import config
from tracking import PALETTE

CSV_HEADER = ['frame_id', 'timestamp', 'obj_idx', 'u', 'v', 'x', 'y', 'conf', 'point_id', 'track_id', 'fx', 'fy']


def _f2(value):
    """保留两位小数，并把 -0.00 归一成 0.00。"""
    v = round(float(value), 2)
    return '%.2f' % (v if v != 0 else 0.0)


class ResultWriter:
    def __init__(self, path=config.RESULT_CSV):
        self.path = path
        self._f = open(path, 'w', newline='', encoding='utf-8')
        self._w = csv.writer(self._f)
        self._w.writerow(CSV_HEADER)
        self.rows = 0

    def write_frame(self, frame_id, timestamp, records, point_id=-1):
        for i, r in enumerate(records, 1):
            self._w.writerow([
                frame_id,
                '%.3f' % timestamp,
                i,
                int(round(r['u'])),
                int(round(r['v'])),
                _f2(r['x']),           # 坐标保留两位，与标定精度匹配
                _f2(r['y']),
                '%.3f' % r['conf'],
                point_id, r.get("track_id", ""), r.get("fx", ""), r.get("fy", ""),
            ])
            self.rows += 1
        if records:
            self._f.flush()

    def close(self):
        if not self._f.closed:
            self._f.close()


def _fmt_coord(v):
    fv = float(v)
    return '%g' % round(fv, 2) if abs(fv - round(fv)) < 1e-3 else '%.1f' % fv


def _draw_pill(frame, text, x, y, fg=(255, 255, 255), bg=(18, 24, 34),
               accent=None, scale=0.55, thickness=1, alpha=0.74, pad_x=7, pad_y=5):
    """在局部切片上绘制半透明深色胶囊底衬文字，避免浅色瓷砖/反光背景下读不清坐标。"""
    fh, fw = frame.shape[:2]
    if fh <= 0 or fw <= 0:
        return
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    bar_w = max(3, int(round(4 * scale / 0.55))) if accent is not None else 0
    w = tw + pad_x * 2 + bar_w
    h = th + base + pad_y * 2
    x1 = max(2, min(int(round(x)), fw - w - 2))
    y1 = max(2, min(int(round(y)) - th - pad_y, fh - h - 2))
    x2 = min(fw, x1 + w)
    y2 = min(fh, y1 + h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = bg
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
    if accent is not None and bar_w > 0:
        bx2 = min(x2, x1 + bar_w)
        frame[y1:y2, x1:bx2] = accent
    tx = x1 + pad_x + bar_w
    ty = y1 + pad_y + th
    cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                scale, fg, thickness, cv2.LINE_AA)


def draw_overlay(frame, locator, records, boxes, fps=None, tag=-1, tracker=None, no_region=False):
    """在帧上画有效区域、地面角点编号、检测框、落脚点、轨迹线和世界坐标。"""
    fh, fw = frame.shape[:2]
    s = max(0.55, min(1.15, fw / 1280.0))
    line_w = max(2, int(round(2.0 * s)))
    txt_w = max(1, int(round(1.4 * s)))

    poly = locator.polygon_in_frame()
    if poly is not None and not no_region:
        cv2.polylines(frame, [poly], True, (0, 210, 255), line_w, cv2.LINE_AA)

    # 始终标出四个物理地面控制点 P1..P4，便于多机核对角点对应关系与原点方向
    if len(getattr(locator, 'corners_pixel', ())) == 4 and len(getattr(locator, 'corners_world', ())) == 4:
        sx, sy = locator.frame_scale
        c_pts = (locator.corners_pixel * np.array([sx, sy], dtype=np.float64)).astype(np.int32)
        if no_region or getattr(locator, 'roi_source', 'calib') != 'calib':
            cv2.polylines(frame, [c_pts], True, (170, 200, 70), max(1, line_w - 1), cv2.LINE_AA)
        for idx, ((cu, cv), (wx, wy)) in enumerate(zip(c_pts, locator.corners_world), 1):
            cv2.circle(frame, (int(cu), int(cv)), max(3, int(round(4 * s))), (0, 215, 255), -1, cv2.LINE_AA)
            _draw_pill(frame, 'P%d(%s,%s)' % (idx, _fmt_coord(wx), _fmt_coord(wy)),
                       int(cu) + 6, int(cv) - 6, fg=(190, 235, 255),
                       scale=0.40 * s / 0.75, thickness=1, alpha=0.62, pad_x=4, pad_y=3)

    def track_color(tid):
        tr = tracker.tracks.get(tid) if tracker is not None else None
        return PALETTE[tr.color % len(PALETTE)] if tr is not None else None

    if tracker and records:
        try:
            inv = np.linalg.inv(locator.H)
            for r in records:
                tr = tracker.tracks.get(r.get('track_id'))
                if tr is not None and len(tr.path) > 1:
                    pts = np.array(tr.path, dtype=np.float64).reshape(1, -1, 2)
                    pixels = cv2.perspectiveTransform(pts, inv) * locator.frame_scale
                    cv2.polylines(frame, [pixels.astype(np.int32)], False,
                                  PALETTE[tr.color % len(PALETTE)], line_w, cv2.LINE_AA)
        except np.linalg.LinAlgError:
            pass

    foot_tid = {}
    valid_feet = set()
    for r in records:
        key = (round(r['u'], 1), round(r['v'], 1))
        valid_feet.add(key)
        if tracker and 'track_id' in r:
            foot_tid[key] = r['track_id']

    for box in boxes:
        p1 = (int(box.x1), int(box.y1))
        p2 = (int(box.x2), int(box.y2))
        fu, fv = locator.foot_point(box)
        fkey = (round(fu, 1), round(fv, 1))
        in_valid = fkey in valid_feet
        c = track_color(foot_tid.get(fkey))
        if c is not None:
            cv2.rectangle(frame, p1, p2, c, line_w)
        elif in_valid:
            cv2.rectangle(frame, p1, p2, (80, 220, 100), line_w)
        else:
            # 被有效区域过滤的目标框用细琥珀色区分，避免误看成“检出绿框却显示 0 人”
            muted = (70, 155, 235)
            cv2.rectangle(frame, p1, p2, muted, 1)
            iu, iv = int(round(fu)), int(round(fv))
            cv2.circle(frame, (iu, iv), max(4, int(round(4 * s))), muted, 1, cv2.LINE_AA)
            if not no_region and not locator.in_region(fu, fv):
                _draw_pill(frame, 'ROI out', iu + 7, iv - 6, fg=(160, 210, 255),
                           accent=muted, scale=0.42 * s / 0.75, thickness=1, alpha=0.68, pad_x=5, pad_y=3)

    r_dot = max(5, int(round(5.5 * s)))
    for i, r in enumerate(records, 1):
        u, v = int(round(r['u'])), int(round(r['v']))
        color = track_color(r.get('track_id')) or (80, 210, 100)
        # 双层对比描边落脚点：在白色运动鞋和浅灰瓷砖上均清晰可见
        cv2.circle(frame, (u, v), r_dot + 2, (20, 24, 32), -1, cv2.LINE_AA)
        cv2.circle(frame, (u, v), r_dot + 1, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.circle(frame, (u, v), r_dot, color, -1, cv2.LINE_AA)
        label = '#%d (%.2f, %.2f)m  %.2f' % (
            r.get('track_id', i), r.get('fx', r['x']), r.get('fy', r['y']), r['conf'])
        _draw_pill(frame, label, u + r_dot + 6, v - 6, fg=(248, 250, 252),
                   accent=color, scale=0.52 * s / 0.75, thickness=txt_w, alpha=0.78)

    hud = 'persons: %d' % len(records)
    if fps is not None:
        hud += '   fps: %.1f' % fps
    if no_region:
        hud += '   ROI: full'
    if tag > 0:
        hud += '   tag: P%d' % tag
    _draw_pill(frame, hud, 12, int(round(26 * s / 0.75)), fg=(255, 255, 255),
               accent=(37, 99, 235), scale=0.60 * s / 0.75, thickness=txt_w, alpha=0.78, pad_x=9, pad_y=6)
    return frame
