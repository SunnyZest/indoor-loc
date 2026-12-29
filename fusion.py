"""按采集时间缓冲，至多两路相机做地面匹配。调用者负责持锁。"""
import csv
import json
import math
import time
from collections import Counter

import config
import protocol
from tracking import Tracker, associate


def aligned(frame, t):
    rows = []
    dt = t - frame['t']
    for i, obj in enumerate(frame['objs'], 1):
        x = obj.get('fx', obj['x']) + dt * obj.get('vx', 0.)
        y = obj.get('fy', obj['y']) + dt * obj.get('vy', 0.)
        if not all(math.isfinite(v) for v in (x, y, obj['conf'])) or not 0 < obj['conf'] <= 1:
            continue
        source = [frame['dev'], frame.get('seq'), obj.get('track_id'), i, frame['t']]
        rows.append(dict(x=x, y=y, conf=obj['conf'], sources=[source], kind='single'))
    return rows


def combine(a, b=None):
    """以后视角的速度反推至较早帧时刻。没有匹配的观测单独保留。"""
    left = aligned(a, a['t'])
    if b is None:
        return left
    right = aligned(b, a['t'])
    pairs = associate([(r['x'], r['y']) for r in left],
                      [(r['x'], r['y']) for r in right], config.FUSION_GATE)
    used = set()
    for i, j in pairs:
        u, v = left[i], right[j]
        weight = v['conf'] / (u['conf'] + v['conf'])
        u['gap'] = math.hypot(u['x']-v['x'], u['y']-v['y'])
        for k in ('x', 'y'):
            u[k] += weight * (v[k]-u[k])
        u.update(kind='dual', conf=max(u['conf'], v['conf']))
        u['sources'].extend(v['sources'])
        used.add(j)
    return left + [r for j, r in enumerate(right) if j not in used]


class Fusion:
    def __init__(self, path, trail=20, clock=time.monotonic):
        self.clock = clock
        self.pending = []
        self.tracker = Tracker(trail)
        self.latest = []
        self.updated = None
        self.counts = Counter()
        self.worlds = {}
        self.reason = '等待标定信息'
        self.file = path.open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['t', 'global_id', 'kind', 'x', 'y', 'conf', 'skew_ms',
                              'gap_m', 'sources', 'world_hash'])
        self.file.flush()

    def _refresh_reason(self):
        if len(self.worlds) > 2:
            self.reason = '超过两路，仅保留原始记录'
        elif not self.worlds:
            self.reason = '等待标定信息'
        elif not all(self.worlds.values()):
            self.reason = '缺少有效标定信息'
        elif len(set(self.worlds.values())) != 1:
            self.reason = '世界坐标或角点顺序不一致'
        else:
            self.reason = ''
        if self.reason:
            self.pending.clear()
            self.latest = []
            self.tracker.tracks.clear()

    def register(self, hello):
        pts = hello.get('corners_world') or []
        key = hello.get('world_hash')
        world = None
        if len(pts) == 4 and key and key == protocol.world_hash(pts):
            world = tuple(tuple(round(float(v), 3) for v in p) for p in pts)
        dev = hello['dev']
        if dev in self.worlds and self.worlds[dev] != world:
            self.flush(force=True)
            self.tracker.tracks.clear()
            self.tracker.last = None
            self.latest = []
        self.worlds[dev] = world
        self._refresh_reason()

    def remove(self, dev):
        """设备断开时移除；剩余设备重新评估能否继续融合。"""
        if dev not in self.worlds:
            return
        self.flush(force=True)
        self.worlds.pop(dev, None)
        self.tracker.tracks.clear()
        self.tracker.last = None
        self.latest = []
        self._refresh_reason()

    def push(self, msg):
        if self.reason or msg['dev'] not in self.worlds:
            self.counts['blocked_frames'] += 1
            return
        self.pending.append((self.clock(), msg))
        self.pending.sort(key=lambda item: item[1]['t'])
        self.flush()

    def flush(self, force=False):
        while self.pending and (force or self.clock()-self.pending[0][0] >= config.PAIR_WAIT):
            _, a = self.pending.pop(0)
            t = a['t']
            if self.tracker.last is not None and t < self.tracker.last:
                self.counts['late_frames'] += 1
                continue
            b = None
            for j, (_, candidate) in enumerate(self.pending):
                if candidate['t'] - t > config.PAIR_SKEW + 1e-7:
                    break
                if candidate['dev'] != a['dev']:
                    # 同一设备如有更近的帧，留给下一轮，避免高帧率一侧抢配。
                    if not any(m['dev'] == a['dev'] and
                               abs(m['t'] - candidate['t']) < candidate['t']-t
                               for _, m in self.pending):
                        _, b = self.pending.pop(j)
                    break
            self._emit(a, b)

    def _emit(self, a, b):
        t = a['t']
        rows = combine(a, b)
        predictions = self.tracker.update(t, rows)
        for pred in predictions:
            rows.append(dict(pred, kind='predicted', sources=[]))
        skew = round((b['t'] - t) * 1000, 2) if b else ''
        self.counts['paired_frames' if b else 'unpaired_frames'] += 1
        world = protocol.world_hash(self.worlds[a['dev']])
        for r in rows:
            self.counts[r['kind']] += 1
            tr = self.tracker.tracks.get(r.get('track_id'))
            r['color'] = tr.color if tr is not None else 0
            self.writer.writerow([t, r['track_id'], r['kind'], r['x'], r['y'], r.get('conf',''),
                                  skew, r.get('gap',''), json.dumps(r['sources'], ensure_ascii=False), world])
        self.latest = rows
        self.updated = self.clock()
        self.file.flush()

    def snapshot(self):
        self.flush()
        live = self.updated is not None and self.clock()-self.updated < 1.
        return dict(reason=self.reason, counts=dict(self.counts),
                    targets=self.latest if live else [], pending=len(self.pending))

    def close(self):
        self.flush(force=True)
        self.file.close()
