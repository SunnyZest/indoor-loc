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


def draw_overlay(frame, locator, records, boxes, fps=None, tag=-1, tracker=None):
    """在帧上画有效区域、检测框、落脚点和世界坐标。"""
    poly = locator.polygon_in_frame()
    if poly is not None:
        cv2.polylines(frame, [poly], True, (0, 200, 255), 2)

    def track_color(tid):
        tr = tracker.tracks.get(tid) if tracker is not None else None
        return PALETTE[tr.color % len(PALETTE)] if tr is not None else None

    if tracker and records:
        inv = np.linalg.inv(locator.H)
        for r in records:
            tr = tracker.tracks[r['track_id']]
            if len(tr.path) > 1:
                pts = np.array(tr.path, dtype=np.float64).reshape(1, -1, 2)
                pixels = cv2.perspectiveTransform(pts, inv) * locator.frame_scale
                cv2.polylines(frame, [pixels.astype(np.int32)], False,
                              PALETTE[tr.color % len(PALETTE)], 2, cv2.LINE_AA)

    foot_tid = {}
    if tracker:
        for r in records:
            if 'track_id' in r:
                foot_tid[(round(r['u'], 1), round(r['v'], 1))] = r['track_id']

    for box in boxes:
        p1 = (int(box.x1), int(box.y1))
        p2 = (int(box.x2), int(box.y2))
        color = (0, 255, 0)
        c = track_color(foot_tid.get((round((box.x1 + box.x2) / 2.0, 1), round(box.y2, 1))))
        if c is not None:
            color = c
        cv2.rectangle(frame, p1, p2, color, 2)

    for i, r in enumerate(records, 1):
        u, v = int(round(r['u'])), int(round(r['v']))
        color = track_color(r.get('track_id')) or (0, 0, 255)
        cv2.circle(frame, (u, v), 5, color, -1)
        label = '#%d (%.2f, %.2f) %.2f' % (r.get('track_id', i), r.get('fx', r['x']), r.get('fy', r['y']), r['conf'])
        cv2.putText(frame, label, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)

    hud = 'persons: %d' % len(records)
    if fps is not None:
        hud += '   fps: %.1f' % fps
    if tag > 0:
        hud += '   tag: P%d' % tag
    cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame
