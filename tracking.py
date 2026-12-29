"""地面二维 ByteTrack 式两阶段关联。每路视频和中心站各自维护独立 ID。"""
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

import config

# BGR 调色板：按「当前活跃轨迹」分配，保证同时在线的人颜色不同
PALETTE = [
    (80, 180, 255),    # 橙
    (120, 220, 120),   # 绿
    (240, 160, 120),   # 蓝
    (200, 120, 240),   # 紫
    (60, 60, 230),     # 红
    (230, 230, 60),    # 青
    (255, 105, 180),   # 粉
    (60, 200, 230),    # 黄
]


def associate(left, right, gate):
    """先排除超门限边，再求最大可行配对数下的最小总距离。"""
    if not left or not right:
        return []
    distances = cdist(left, right)
    feasible = distances <= gate
    cost = np.where(feasible, distances, (min(distances.shape) + 1) * np.max(gate))
    ii, jj = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(ii, jj) if feasible[i, j]]


class Track:
    def __init__(self, tid, t, r, trail, color=0):
        self.id = tid
        self.color = color
        self.state = np.array([r['x'], r['y'], 0., 0.], dtype=float)
        self.P = np.diag([config.TRACK_NOISE**2]*2 + [1., 1.])
        self.last = self.seen = t
        self.path = deque(maxlen=trail)

    def predict(self, t):
        dt = t - self.last
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.vstack([np.eye(2)*dt**2/2, np.eye(2)*dt])
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + config.ACCEL_NOISE**2 * (G @ G.T)
        self.last = t

    def correct(self, r, weak=False):
        noise = config.TRACK_NOISE**2 / max(.1, min(1., r['conf']))
        R = np.eye(2) * noise * (3 if weak else 1)
        K = np.linalg.solve(self.P[:2, :2] + R, self.P[:2, :]).T
        self.state += K @ (np.array([r['x'], r['y']]) - self.state[:2])
        A = np.eye(4)
        A[:, :2] -= K
        self.P = A @ self.P @ A.T + K @ R @ K.T
        if not weak:
            self.seen = self.last

    def annotate(self, r):
        x, y, vx, vy = self.state.tolist()
        r.update(track_id=self.id, fx=x, fy=y, vx=vx, vy=vy)
        self.path.append((x, y))


class Tracker:
    def __init__(self, trail=24):
        self.tracks = {}
        self.trail = max(1, trail)
        self.next_id = 1
        self.last = None

    def _free_color(self):
        """取一个当前活跃轨迹没占用的颜色索引；满了再按 id 取模兜底。"""
        used = {tr.color for tr in self.tracks.values()}
        for i in range(len(PALETTE)):
            if i not in used:
                return i
        return self.next_id % len(PALETTE)

    def update(self, t, records, weak=()):
        """只给强观测附加数字字段。预测和弱框均不写入原始检测结果。"""
        if self.last is not None and t < self.last:
            raise ValueError('轨迹时间倒退')
        self.last = t
        self.tracks = {k: tr for k, tr in self.tracks.items() if t-tr.seen <= config.TRACK_KEEP}
        available = list(self.tracks.values())
        for tr in available:
            tr.predict(t)
        matched = set()
        for low, rows in ((False, records), (True, weak)):
            if not available or not rows:
                continue
            gate = np.array([[config.TRACK_GATE * .65 if low else
                              config.TRACK_GATE + min(.6, (t-tr.seen)*1.2)] for tr in available])
            pairs = associate([tr.state[:2] for tr in available],
                              [(r['x'], r['y']) for r in rows], gate)
            for i, j in pairs:
                tr = available[i]
                tr.correct(rows[j], low)
                if not low:
                    matched.add(j)
                    tr.annotate(rows[j])
            used = {i for i, _ in pairs}
            available = [tr for i, tr in enumerate(available) if i not in used]
        for j, r in enumerate(records):
            if j not in matched:
                tr = Track(self.next_id, t, r, self.trail, self._free_color())
                self.tracks[self.next_id] = tr
                self.next_id += 1
                tr.annotate(r)
        return [dict(track_id=tr.id, x=float(tr.state[0]), y=float(tr.state[1]))
                for tr in self.tracks.values() if 0 < t-tr.seen <= config.PREDICT_FOR]


def track_frame(tracker, t, det, loc, records, no_region=False):
    weak, _ = loc.project_boxes(getattr(det, 'weak_boxes', ()), no_region)
    tracker.update(t, records, weak)
