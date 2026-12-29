"""本机九点实验。锁保护采集线程和网页命令，浏览器只读取进度。"""
import json
import math
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from metrics import ERROR_LIMIT, MIN_SAMPLES, point_metrics


def evaluate(run):
    points = []
    for pid, xy in enumerate(run['truth'], 1):
        frames = run['samples'].get(str(pid), [])
        valid = [(r['x'], r['y']) for r in frames if r['status'] == 'ok']
        point = dict(id=pid, truth=xy, total=len(frames), valid=len(valid),
                     ready=len(valid) >= MIN_SAMPLES, attempted=str(pid) in run['samples'])
        if valid:
            point.update(point_metrics(valid, xy))
            smooth = [(r['fx'], r['fy']) for r in frames
                      if r['status'] == 'ok' and 'fx' in r and 'fy' in r]
            if len(smooth) == len(valid):
                point['filtered'] = point_metrics(smooth, xy)
        points.append(point)
    complete = sum(p['ready'] for p in points)
    mean = sum(p['mean'] for p in points) / 9 if complete == 9 else None
    verdict = '数据不足' if mean is None else ('通过' if mean <= ERROR_LIMIT + 1e-12 else '未通过')
    filtered = None
    if complete == 9 and all('filtered' in p for p in points):
        filtered = sum(p['filtered']['mean'] for p in points) / 9
    return dict(filtered_mean=filtered, id=run['id'], device=run['device'], seconds=run['seconds'], points=points,
                complete=complete, mean=mean, verdict=verdict, minimum=MIN_SAMPLES,
                threshold=ERROR_LIMIT, revision=run['revision'])


class Experiment:
    def __init__(self, directory, device, clock=time.monotonic):
        self.directory = Path(directory)
        self.device = device
        self.clock = clock
        self.lock = threading.Lock()
        self.run = self.active = self.camera = None
        self.message = ''
        self.last = None
        self.summary = None

    def history(self):
        return sorted((f.stem for f in self.directory.glob('*.json')
                       if re.fullmatch(r'\d{8}-\d{6}-\d{6}', f.stem)), reverse=True)

    def load(self, key):
        if not re.fullmatch(r'\d{8}-\d{6}-\d{6}', key):
            raise ValueError('无效的实验编号')
        return json.loads((self.directory / (key + '.json')).read_text(encoding='utf-8'))

    def _save(self, run):
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / (run['id'] + '.json')
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(run, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        tmp.replace(target)
        self.run, self.summary = run, evaluate(run)

    def connect(self, camera):
        with self.lock:
            self.camera = camera
            self.last = None

    def disconnect(self):
        with self.lock:
            self._finish_due()
            self.camera = self.last = None
            if self.active:
                self.active = None
                self.message = '设备已断开，本次采样已取消，原有数据保留。'

    def _online(self):
        return self.last is not None and self.clock() - self.last < 3

    def start(self, truth, seconds):
        with self.lock:
            if self.active:
                raise ValueError('请先结束当前采样')
            if not self._online():
                raise ValueError('请启动本机设备并等待视频帧')
            if not 3 <= seconds <= 30:
                raise ValueError('采样时长须为 3 至 30 秒')
            pts = np.asarray(truth, dtype=float)
            if pts.shape != (9, 2) or not np.isfinite(pts).all() or len(set(map(tuple, pts))) != 9:
                raise ValueError('请填写九个不同的有效坐标')
            polygon = np.array(self.camera['world'], np.float32)
            if polygon.shape != (4, 2):
                raise ValueError('标定缺少世界坐标，请重新标定')
            for i, xy in enumerate(pts, 1):
                if cv2.pointPolygonTest(polygon, tuple(xy.tolist()), False) < 0:
                    raise ValueError('P%d 超出当前标定区域' % i)
            self._save(dict(id=datetime.now().strftime('%Y%m%d-%H%M%S-%f'),
                            device=self.device, camera=self.camera, seconds=seconds,
                            truth=pts.tolist(), samples={}, revision=0))
            self.message = '实验已创建，请站稳后开始采样。'

    def sample(self, key, pid):
        with self.lock:
            if not self.run or key != self.run['id'] or not 1 <= pid <= 9:
                raise ValueError('实验或点号无效，请刷新页面')
            if self.active:
                raise ValueError('当前点正在采样')
            if not self._online() or self.camera != self.run['camera']:
                raise ValueError('设备离线或标定参数已变，请检查设备或新建实验')
            self.active = dict(pid=pid, start=self.clock(), rows=[], valid=0)
            self.message = ''

    def cancel(self, key):
        with self.lock:
            if not self.active or self.run['id'] != key:
                raise ValueError('没有可取消的采样')
            self.active = None
            self.message = '本次采样已取消，原有数据保留。'

    def _finish_due(self):
        a = self.active
        if not a or self.clock() < a['start'] + self.run['seconds']:
            return
        self.active = None
        pid = a['pid']
        samples = self.run['samples'].copy()
        if a['valid'] < MIN_SAMPLES and self.summary['points'][pid - 1]['ready']:
            self.message = 'P%d 重采不足 %d 帧，已保留上次有效结果。' % (pid, MIN_SAMPLES)
            return
        samples[str(pid)] = a['rows']
        try:
            self._save(dict(self.run, samples=samples, revision=self.run['revision'] + 1))
        except OSError:
            self.message = '写入实验目录失败，请检查权限和磁盘空间后重采。'
            return
        self.message = 'P%d 已采集 %d 个有效帧。' % (pid, a['valid'])
        if a['valid'] < MIN_SAMPLES:
            self.message += '样本不足，请检查画面后重采。'

    def feed(self, seq, captured, records, stats, timestamp=None):
        with self.lock:
            self.last = captured
            a = self.active
            if not a or captured < a['start']:
                return
            if captured >= a['start'] + self.run['seconds']:
                self._finish_due()
                return
            row = dict(stats)
            row.update(seq=seq, t=time.time() if timestamp is None else timestamp)
            if not records:
                row['status'] = 'empty'
            elif len(records) != 1:
                row['status'] = 'multiple'
            elif not all(math.isfinite(v) for v in records[0].values()):
                row['status'] = 'invalid'
            else:
                row.update(records[0], status='ok')
                a['valid'] += 1
            a['rows'].append(row)

    def state(self):
        with self.lock:
            self._finish_due()
            a = self.active
            progress = None
            if a:
                progress = dict(pid=a['pid'], valid=a['valid'], total=len(a['rows']),
                                elapsed=round(self.clock() - a['start'], 2))
            return dict(run=self.summary, progress=progress, online=self._online(),
                        message=self.message, compatible=not self.run or self.camera == self.run['camera'],
                        world=self.camera['world'] if self.camera else None)
