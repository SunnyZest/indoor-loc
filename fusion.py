"""按采集时间缓冲，支持多路相机的地面多视角融合。调用者负责持锁。

两路且节点未上报 H 时沿用旧的“置信度标量加权”逻辑（兼容旧节点与仿真测试）；
节点上报 H 后使用 multiview.py 的协方差加权信息滤波，并把结果类型记为：
  single   单路观测
  dual     两路融合
  multi    三路及以上融合
  predicted 轨迹短时预测（无观测）
"""
import csv
import json
import math
import time
from collections import Counter

import numpy as np

import config
import protocol
from multiview import GroundModel, fuse_frames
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
    """旧版两路融合：按置信度标量加权；没有匹配的观测单独保留。"""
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
        self.models = {}
        self.reason = '等待标定信息'
        self.file = path.open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['t', 'global_id', 'kind', 'x', 'y', 'conf', 'skew_ms',
                              'gap_m', 'sigma_m', 'n_views', 'sources', 'world_hash'])
        self.file.flush()

    def _max_views(self):
        return int(getattr(config, 'MAX_VIEWS', 4))

    def _refresh_reason(self):
        if len(self.worlds) > self._max_views():
            self.reason = '超过%d路，仅保留原始记录' % self._max_views()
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
        model = GroundModel.from_hello(hello)
        if dev in self.worlds and self.worlds[dev] != world:
            self.flush(force=True)
            self.tracker.tracks.clear()
            self.tracker.last = None
            self.latest = []
        self.worlds[dev] = world
        self.models[dev] = model
        self._refresh_reason()

    def remove(self, dev):
        """设备断开时移除；剩余设备重新评估能否继续融合。"""
        if dev not in self.worlds:
            return
        self.flush(force=True)
        self.worlds.pop(dev, None)
        self.models.pop(dev, None)
        self.tracker.tracks.clear()
        self.tracker.last = None
        self.latest = []
        self._refresh_reason()

    def push(self, msg):
        if self.reason or msg['dev'] not in self.worlds:
            self.counts['blocked_frames'] += 1
            return
        self.pending.append((self.clock(), msg))
        self.pending.sort(key=lambda item: float(item[1]['t']))
        self.flush()

    def flush(self, force=False):
        while self.pending and (force or self.clock()-self.pending[0][0] >= config.PAIR_WAIT):
            _, a = self.pending.pop(0)
            t = float(a['t'])
            if self.tracker.last is not None and t < self.tracker.last:
                self.counts['late_frames'] += 1
                continue
            # 以最早帧为时间基准，在 PAIR_SKEW 内为每个其他设备各取最早一帧（每设备最多一帧）
            group = [a]
            used_devs = {a['dev']}
            i = 0
            while i < len(self.pending):
                _, cand = self.pending[i]
                ct = float(cand['t'])
                if ct - t > config.PAIR_SKEW + 1e-7:
                    break
                if cand['dev'] in used_devs:
                    i += 1
                    continue
                group.append(cand)
                used_devs.add(cand['dev'])
                self.pending.pop(i)
            self._emit(group, t)

    def _has_model(self, group):
        return any(self.models.get(f['dev']) is not None for f in group)

    def _emit(self, group, t):
        group = sorted(group, key=lambda f: float(f['t']))
        if len(group) == 1:
            rows = aligned(group[0], t)
        elif len(group) == 2 and not self._has_model(group):
            rows = combine(group[0], group[1])
        else:
            models = self.models if self._has_model(group) else None
            rows = fuse_frames(group, models, t=t)
        predictions = self.tracker.update(t, rows)
        for pred in predictions:
            rows.append(dict(pred, kind='predicted', sources=[], n_views=0))
        skew = round((float(group[-1]['t']) - t) * 1000, 2) if len(group) > 1 else ''
        self.counts['paired_frames' if len(group) > 1 else 'unpaired_frames'] += 1
        world = protocol.world_hash(self.worlds[group[0]['dev']])
        for r in rows:
            self.counts[r['kind']] += 1
            tr = self.tracker.tracks.get(r.get('track_id'))
            r['color'] = tr.color if tr is not None else 0
            cov = r.get('cov')
            sigma = ''
            if cov is not None:
                try:
                    sigma = round(float(np.sqrt(max(
                        0.0, float(np.max(np.linalg.eigvalsh(np.asarray(cov, dtype=float))))))), 3)
                    r['sigma_m'] = sigma
                except Exception:
                    sigma = ''
            n_views = r.get('n_views', 0 if r['kind'] == 'predicted' else len(r.get('sources', [])))
            self.writer.writerow([t, r['track_id'], r['kind'], r['x'], r['y'], r.get('conf', ''),
                                  skew, r.get('gap', ''), sigma, n_views,
                                  json.dumps(r['sources'], ensure_ascii=False), world])
        self.latest = rows
        self.updated = self.clock()
        self.file.flush()

    def snapshot(self):
        self.flush()
        live = self.updated is not None and self.clock()-self.updated < 1.
        targets = []
        if live:
            for r in self.latest:
                item = {k: v for k, v in r.items() if k != 'cov'}
                targets.append(item)
        return dict(reason=self.reason, counts=dict(self.counts),
                    targets=targets, pending=len(self.pending))

    def close(self):
        self.flush(force=True)
        self.file.close()
