"""图形化控制台（本地网页界面）：统一管理 hub 与本机设备。

A 机（hub 机）：
    python ui.py --role hub --calib calib_cam-A.json
    页面按钮：启动 hub / 停止 hub；启动 cam-A / 停止

B 机（设备机）：
    python ui.py --dev cam-B --hub 192.168.1.10:9000 --calib calib_cam-B.json
    页面按钮：启动 cam-B / 停止（hub 地址可在页面上改）

界面用 FastAPI + 原生 HTML/CSS/JS，不依赖外网；画面用 MJPEG 流，
复用现有的采集、检测、解算、输出模块，以及 node.py 的 HubLink。
"""
import argparse
import asyncio
import json
import os
import socket
import threading
import time
import webbrowser
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import calib as calib_mod
import config
from experiment import Experiment, evaluate
from experiment_export import archive, chart, compare_dual, comparison_table
import hub as hub_mod
import protocol
from capture import FrameSource
from detector import PersonDetector
from locate import Locator
from tracking import Tracker
from node import HubLink, parse_endpoint, run_loop
from output import draw_overlay

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, 'web')
STREAM_MAX_W = 960        # 网页预览流最大宽度；避免每帧对 1080P 原图做高成本 JPEG 编码
STREAM_JPEG_QUALITY = 70
RAW_JPEG_QUALITY = 90     # 标定抓帧按需编码，只在打开标定/抓帧时消耗 CPU


class LocalLink:
    """本机模式占位连接：不连中心站，只保留本机画面、CSV 与九点评测。"""

    def send(self, msg):
        return True

    def close(self):
        pass


def probe(host, port, timeout=1.0):
    """探测端口是否可连。"""
    try:
        s = socket.create_connection((host, port), timeout=timeout)
        s.close()
        return True
    except OSError:
        return False


class Console:
    def __init__(self, args):
        self.args = args
        self.role = args.role
        self.dev = args.dev or ('cam-A' if self.role == 'hub' else 'cam-B')
        self.calib_path = args.calib or ('calib_%s.json' % self.dev)
        self.hub_addr = args.hub or ('127.0.0.1:%d' % args.hub_port)

        self.experiment = Experiment(os.path.join(ROOT, 'experiments'), self.dev)
        self.lock = threading.Lock()
        self.dev_stop = threading.Event()
        self.dev_thread = None
        self.latest_jpeg = None
        self.latest_raw_frame = None
        self.latest_raw_size = None
        self.raw_seq = 0
        self.hub = None
        self.no_region = False
        self._probe_t = 0.0
        self._probe_ok = False
        self.status = {
            'persons': 0,
            'objs': [],
            'fps': 0.0,
            'stats': {'raw': 0, 'drop_height': 0, 'kept': 0},
            'foot_mode': '',
            'infer_device': '',
            'frame_size': None,
            'roi_source': 'calib',
            'error': '',
        }

    # ---------- 中心站（仅 A 机；进程内嵌 Hub 对象，页面可直接取汇总数据） ----------
    def hub_running(self):
        return self.hub is not None and not self.hub.stop.is_set()

    def hub_online(self):
        if self.role != 'hub':
            return False
        if self.hub_running():
            return True
        now = time.time()
        with self.lock:
            if now - self._probe_t < 2.0:
                return self._probe_ok
        ok = probe('127.0.0.1', self.args.hub_port, timeout=0.3)
        with self.lock:
            self._probe_t = now
            self._probe_ok = ok
        return ok

    def start_hub(self):
        if self.role != 'hub':
            return False, '只有 hub 机可以启动中心站'
        if self.hub_running():
            return True, 'hub 已在运行'
        if self.hub_online():
            return True, '端口 %d 已有 hub 在运行' % self.args.hub_port
        h = hub_mod.Hub(os.path.join(ROOT, 'hub_results.csv'),
                        view=False, port=self.args.hub_port, trail=20,
                        summary=os.path.join(ROOT, 'hub_summary.json'))
        threading.Thread(target=hub_mod.server_thread, args=(h, self.args.hub_port),
                         daemon=True).start()
        for _ in range(30):
            time.sleep(0.1)
            if probe('127.0.0.1', self.args.hub_port, timeout=0.2):
                break
        if h.stop.is_set() or not probe('127.0.0.1', self.args.hub_port, timeout=0.2):
            h.stop.set()
            h.close()
            return False, 'hub 启动失败（端口 %d 可能被占用）' % self.args.hub_port
        self.hub = h
        return True, 'hub 已启动'

    def stop_hub(self):
        if self.hub is None:
            return True, 'hub 未运行'
        h = self.hub
        self.hub = None
        h.stop.set()
        time.sleep(0.6)
        h.close()
        s = h.stats()
        with open(os.path.join(ROOT, 'hub_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(s, f, ensure_ascii=False, indent=2)
        return True, 'hub 已停止'

    # ---------- 本机设备 ----------
    def device_running(self):
        return self.dev_thread is not None and self.dev_thread.is_alive()

    def start_device(self, hub_addr=None):
        if self.device_running():
            return True, '设备已在运行'
        if getattr(self.args, 'local', False):
            hub_addr = 'local'
        elif self.role == 'hub':
            if not self.hub_running() and not self.hub_online():
                return False, '请先启动 hub'
            hub_addr = '127.0.0.1:%d' % self.args.hub_port
        else:
            hub_addr = str(hub_addr or self.hub_addr).strip()
            if ':' not in hub_addr:
                return False, 'hub 地址格式应为 IP:端口，例如 192.168.1.10:9000'
            try:
                host, port = parse_endpoint(hub_addr)
            except ValueError:
                return False, 'hub 地址格式应为 IP:端口，例如 192.168.1.10:9000'
            if not probe(host, port, timeout=1.0):
                return False, '连不上 hub %s，请确认 hub 已启动、地址正确、在同一局域网' % hub_addr
            self.hub_addr = hub_addr
        if not os.path.exists(self.calib_path):
            return False, '找不到标定文件 %s' % self.calib_path

        with self.lock:
            self.status['error'] = ''
            self.status['persons'] = 0
            self.status['objs'] = []
            self.status['fps'] = 0.0
        self.dev_stop.clear()
        self.dev_thread = threading.Thread(target=self._device_loop, args=(hub_addr,), daemon=True)
        self.dev_thread.start()
        return True, '设备启动中'

    def stop_device(self):
        if not self.device_running():
            return True, '设备未运行'
        self.dev_stop.set()
        self.dev_thread.join(timeout=5)
        with self.lock:
            self.latest_jpeg = None
            self.latest_raw_frame = None
            self.latest_raw_size = None
            self.status['persons'] = 0
            self.status['objs'] = []
            self.status['fps'] = 0.0
            self.status['stats'] = {'raw': 0, 'drop_height': 0, 'kept': 0}
        return True, '设备已停止'

    # ---------- 场地标定 ----------
    def shared_world(self):
        path = os.path.join(ROOT, 'common_ground.json')
        with open(path, 'r', encoding='utf-8') as f:
            return [(float(x), float(y)) for x, y in json.load(f)['points']]

    def calib_info(self):
        info = {
            'calib': self.calib_path,
            'exists': os.path.exists(self.calib_path),
            'shared_file': 'common_ground.json',
            'shared': [],
            'world_hash': None,
            'mean_error': None,
            'corners_pixel': [],
            'image_size': None,
            'roi_source': 'calib',
        }
        try:
            info['shared'] = [list(p) for p in self.shared_world()]
        except Exception:
            pass
        if info['exists']:
            try:
                with open(self.calib_path, 'r', encoding='utf-8') as f:
                    c = json.load(f)
                info['world_hash'] = c.get('world_hash')
                info['mean_error'] = c.get('check_mean_error_m')
                info['corners_pixel'] = c.get('corners_pixel') or []
                info['image_size'] = c.get('image_size')
                info['roi_source'] = c.get('roi_source', 'calib')
            except Exception:
                pass
        return info

    def save_shared_world(self, width_m, height_m):
        w = float(width_m)
        h = float(height_m)
        if not (np.isfinite(w) and np.isfinite(h) and 0.2 <= w <= 200.0 and 0.2 <= h <= 200.0):
            return False, '场地长宽需在 0.2 ~ 200 米之间', None
        pts = [[0.0, 0.0], [round(w, 3), 0.0], [round(w, 3), round(h, 3)], [0.0, round(h, 3)]]
        path = os.path.join(ROOT, 'common_ground.json')
        payload = {
            'points': pts,
            'unit': 'm',
            'note': '地面矩形四角真实世界坐标 (P1 原点 -> P2 X轴 -> P3 对角 -> P4 Y轴)，多设备共用此文件重新标定以保持 world_hash 一致',
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return True, '已更新公共场地尺寸 %.2fm × %.2fm，请对所有相机重新保存标定' % (w, h), {
            'shared': pts,
            'world_hash': protocol.world_hash(pts),
        }

    @staticmethod
    def _encode_jpeg(frame, quality):
        if frame is None:
            return None
        ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None

    def calib_frame(self):
        with self.lock:
            frame = None if self.latest_raw_frame is None else self.latest_raw_frame.copy()
            seq = self.raw_seq
        if self.device_running():
            # 等设备线程缓存下一帧，保证拿到的是点击之后的最新画面；编码只在请求时做
            deadline = time.time() + 2.0
            while time.time() < deadline:
                time.sleep(0.05)
                with self.lock:
                    if self.raw_seq != seq and self.latest_raw_frame is not None:
                        frame = self.latest_raw_frame.copy()
                        break
            if frame is not None:
                return self._encode_jpeg(frame, RAW_JPEG_QUALITY)
        if frame is not None:
            return self._encode_jpeg(frame, RAW_JPEG_QUALITY)
        src = FrameSource(self.args.source, self.args.width, self.args.height,
                          fps=self.args.source_fps, camera_file=self.args.camera)
        frame = None
        try:
            for _ in range(5):
                ok, f = src.read()
                if ok:
                    frame = f
        finally:
            src.release()
        return self._encode_jpeg(frame, 85)

    def calib_save(self, points, roi_full=False):
        if not isinstance(points, list) or len(points) != 4:
            return False, '需要正好 4 个点', None
        try:
            pixel_pts = [(float(u), float(v)) for u, v in points]
        except Exception:
            return False, '点坐标格式不对', None
        try:
            world_pts = self.shared_world()
        except Exception as e:
            return False, '读取 common_ground.json 失败: %s' % e, None
        if len(world_pts) != 4:
            return False, 'common_ground.json 需要 4 个世界坐标点', None

        size = None
        with self.lock:
            size = self.latest_raw_size
        if size is None:
            jpg = self.calib_frame()
            if jpg is not None:
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    size = (img.shape[1], img.shape[0])
        if size is None:
            size = (self.args.width, self.args.height)

        area = 0.0
        for i in range(4):
            x1, y1 = pixel_pts[i]
            x2, y2 = pixel_pts[(i + 1) % 4]
            area += x1 * y2 - x2 * y1
        area = abs(area) / 2.0
        if area < 0.01 * size[0] * size[1]:
            return False, '四个点围成的区域太小或共线，请重新点选（按左上→右上→右下→左下）', None

        roi_poly, roi_source = None, 'calib'
        if roi_full:
            roi_poly = [[0.0, 0.0], [float(size[0]), 0.0],
                        [float(size[0]), float(size[1])], [0.0, float(size[1])]]
            roi_source = 'full'
        try:
            c = calib_mod.solve(pixel_pts, world_pts, roi_polygon=roi_poly, roi_source=roi_source)
        except ValueError as e:
            return False, str(e), None
        try:
            calib_mod.save(c, self.calib_path, size)
        except Exception as e:
            return False, '保存标定失败: %s' % e, None

        was_running = self.device_running()
        if was_running:
            self.stop_device()
        return True, '标定已保存，请重新启动设备', {
            'mean_error': c['check_mean_error_m'],
            'check_error': c['check_error_m'],
            'world_hash': c['world_hash'],
            'calib': self.calib_path,
            'image_size': list(size),
            'roi_source': c.get('roi_source', roi_source),
            'device_stopped': was_running,
        }

    def _set_error(self, msg):
        with self.lock:
            self.status['error'] = msg

    def _device_loop(self, hub_addr):
        src = None
        link = None
        try:
            loc = Locator(self.calib_path)
            det = PersonDetector(weights=self.args.weights, imgsz=self.args.imgsz,
                                 conf=self.args.conf, min_box_h=self.args.min_box_h,
                                 device=self.args.device, foot_mode=self.args.foot_mode,
                                 pose_weights=self.args.pose_weights)
            src = FrameSource(self.args.source, self.args.width, self.args.height,
                              fps=self.args.source_fps, camera_file=self.args.camera)
            if getattr(self.args, 'local', False):
                link = LocalLink()
            else:
                link = HubLink(hub_addr, retry_seconds=3)

            wpts = loc.corners_world if len(loc.corners_world) else []
            with self.lock:
                self.status['foot_mode'] = getattr(det, 'foot_mode', 'box')
                self.status['infer_device'] = 'GPU' if str(det.device) != 'cpu' else 'CPU'
                self.status['roi_source'] = getattr(loc, 'roi_source', 'calib')
            link.send({
                'type': 'hello', 'dev': self.dev,
                'world_hash': protocol.world_hash(wpts) if len(wpts) == 4 else None,
                'corners_world': wpts.tolist() if len(wpts) else [],
                'corners_pixel': loc.corners_pixel.tolist() if len(loc.corners_pixel) else [],
                'H': loc.H.tolist(),
                'image_size': list(loc.image_size),
                'foot_mode': getattr(det, 'foot_mode', 'box'),
                'foot_pixel_sigma': getattr(det, 'foot_pixel_sigma', config.FOOT_PIXEL_SIGMA_PX),
                'calib': self.calib_path, 'thumb': True,
            })
            det.warmup(3)

            tracker = Tracker()

            def on_frame(frame, loc_, records, boxes, fps, n_frame, stats):
                self._on_frame(frame, loc_, records, boxes, fps, n_frame, stats, tracker)

            self.experiment.connect(dict(world=loc.corners_world.tolist(), H=loc.H.tolist(),
                                         image_size=list(loc.image_size), conf=det.conf,
                                         min_box_h=det.min_box_h, imgsz=det.imgsz,
                                         weights=os.path.basename(self.args.weights),
                                         foot_mode=getattr(det, 'foot_mode', 'box')))
            run_loop(self.dev, src, det, loc, link, stop_event=self.dev_stop,
                     max_fps=self.args.max_fps, thumb=True, thumb_every=3,
                     no_region=lambda: self.no_region,
                     on_frame=on_frame, on_observation=self.experiment.feed, tracker=tracker)
        except Exception as e:
            self._set_error('%s: %s' % (type(e).__name__, e))
        finally:
            self.experiment.disconnect()
            if link is not None:
                link.close()
            if src is not None:
                src.release()

    def _on_frame(self, frame, loc, records, boxes, fps, n_frame, stats, tracker):
        """run_loop 的每帧回调：缓存原始帧供标定抓帧，叠加后缩小再编码供页面显示。"""
        h, w = frame.shape[:2]
        if n_frame % 3 == 1:
            with self.lock:
                self.latest_raw_frame = frame.copy()
                self.latest_raw_size = (w, h)
                self.raw_seq = n_frame
        draw_overlay(frame, loc, records, boxes, fps, -1, tracker, no_region=self.no_region)
        if w > STREAM_MAX_W:
            scale = STREAM_MAX_W / float(w)
            disp = cv2.resize(frame, (STREAM_MAX_W, max(1, int(round(h * scale)))),
                              interpolation=cv2.INTER_AREA)
        else:
            disp = frame
        ok_jpg, buf = cv2.imencode('.jpg', disp, [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_JPEG_QUALITY])
        if ok_jpg:
            with self.lock:
                self.latest_jpeg = buf.tobytes()
                self.status['persons'] = len(records)
                self.status['frame_size'] = [w, h]
                self.status['objs'] = [
                    {'track_id': r['track_id'],
                     'color': tracker.tracks[r['track_id']].color if r['track_id'] in tracker.tracks else 0,
                     'fx': round(r['fx'], 3), 'fy': round(r['fy'], 3),
                     'x': round(r['x'], 2), 'y': round(r['y'], 2),
                     'conf': round(r['conf'], 3),
                     'u': int(round(r['u'])), 'v': int(round(r['v']))}
                    for r in records
                ]
                self.status['fps'] = round(fps, 1)
                self.status['stats'] = dict(stats)

    def status_json(self):
        with self.lock:
            st = dict(self.status)
            st['objs'] = list(self.status['objs'])
            st['stats'] = dict(self.status['stats'])
        st.update({
            'role': self.role,
            'dev': self.dev,
            'hub_port': self.args.hub_port,
            'hub_running': self.hub_running(),
            'hub_online': self.hub_online(),
            'hub_addr': self.hub_addr,
            'device_running': self.device_running(),
            'has_calib': os.path.exists(self.calib_path),
            'calib': self.calib_path,
            'no_region': bool(self.no_region),
        })
        return st


class ExperimentBody(BaseModel):
    truth: list[list[float]] = Field(default_factory=list)
    seconds: int = 3
    key: str = ''
    pid: int = 0


class DeviceStartBody(BaseModel):
    hub: Optional[str] = None


class RoiToggleBody(BaseModel):
    no_region: bool = False


class CalibSaveBody(BaseModel):
    points: list
    roi_full: bool = False


class WorldSaveBody(BaseModel):
    width_m: float
    height_m: float


def create_app(console):
    app = FastAPI(title='indoor-loc 控制台')
    app.mount('/static', StaticFiles(directory=WEB_DIR), name='static')

    @app.get('/')
    def index():
        return FileResponse(os.path.join(WEB_DIR, 'index.html'))

    @app.get('/stream')
    async def stream(request: Request):
        async def gen():
            while True:
                if await request.is_disconnected():
                    break
                with console.lock:
                    jpg = console.latest_jpeg
                if jpg:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n'
                           b'Content-Length: ' + str(len(jpg)).encode() + b'\r\n\r\n' +
                           jpg + b'\r\n')
                await asyncio.sleep(0.05)
        return StreamingResponse(gen(), media_type='multipart/x-mixed-replace; boundary=frame')

    @app.get('/api/experiment')
    def experiment_state():
        return console.experiment.state()

    @app.get('/api/experiment/history')
    def history():
        return {'ids': console.experiment.history()}

    @app.post('/api/experiment/{action}')
    def experiment_action(action: str, body: ExperimentBody):
        exp = console.experiment
        try:
            if action == 'start':
                exp.start(body.truth, body.seconds)
            elif action == 'sample':
                exp.sample(body.key, body.pid)
            elif action == 'cancel':
                exp.cancel(body.key)
            else:
                raise ValueError('未知操作')
        except (ValueError, OSError) as exc:
            return {'ok': False, 'msg': str(exc)}
        return {'ok': True, **exp.state()}

    @app.get('/api/experiment/{key}/{kind}')
    def experiment_file(key: str, kind: str):
        try:
            run = console.experiment.load(key)
        except (ValueError, OSError):
            return Response(status_code=404)
        headers = {'Cache-Control': 'no-store'}
        if kind in ('comparison', 'comparison.csv') and console.role == 'hub':
            path = os.path.join(ROOT, 'hub_results.fused.csv')
            if not os.path.isfile(path):
                return Response(status_code=404)
            with open(path, encoding='utf-8') as f:
                data = compare_dual(run, f)
            if kind == 'comparison':
                return data
            headers['Content-Disposition'] = 'attachment; filename="comparison-%s.csv"' % key
            return Response(comparison_table(data), media_type='text/csv', headers=headers)
        if kind == 'zip':
            headers['Content-Disposition'] = 'attachment; filename="indoor-loc-%s.zip"' % key
            return Response(archive(run), media_type='application/zip', headers=headers)
        if kind in ('errors', 'positions'):
            return Response(chart(evaluate(run), kind), media_type='image/svg+xml', headers=headers)
        return Response(status_code=404)

    @app.get('/api/status')
    def api_status():
        return console.status_json()

    @app.get('/api/calib/info')
    def api_calib_info():
        return console.calib_info()

    @app.get('/api/calib/frame')
    def api_calib_frame():
        jpg = console.calib_frame()
        if jpg is None:
            return Response(status_code=404)
        return Response(content=jpg, media_type='image/jpeg',
                        headers={'Cache-Control': 'no-store'})

    @app.post('/api/calib/save')
    def api_calib_save(body: CalibSaveBody):
        ok, msg, data = console.calib_save(body.points, body.roi_full)
        out = {'ok': ok, 'msg': msg}
        if data:
            out.update(data)
        return out

    @app.post('/api/calib/world')
    def api_calib_world(body: WorldSaveBody):
        ok, msg, data = console.save_shared_world(body.width_m, body.height_m)
        out = {'ok': ok, 'msg': msg}
        if data:
            out.update(data)
        return out

    @app.post('/api/device/roi')
    def api_device_roi(body: RoiToggleBody):
        console.no_region = bool(body.no_region)
        msg = '已切换为全画面定位（忽略标定框裁剪）' if console.no_region else '已切换为仅标定有效区域内定位'
        return {'ok': True, 'no_region': console.no_region, 'msg': msg}

    @app.post('/api/hub/start')
    def api_hub_start():
        ok, msg = console.start_hub()
        return {'ok': ok, 'msg': msg}

    @app.post('/api/hub/stop')
    def api_hub_stop():
        ok, msg = console.stop_hub()
        return {'ok': ok, 'msg': msg}

    @app.get('/api/hub/state')
    def api_hub_state():
        h = console.hub
        has_fused = os.path.isfile(os.path.join(ROOT, 'hub_results.fused.csv'))
        if h is None or h.stop.is_set():
            return {'has_fused': has_fused, 'running': False, 'external': console.hub_online(),
                    'devices': [], 'objects': 0, 'windows': 0,
                    'recent': {}, 'thumbs': []}
        s = h.stats()
        with h.lock:
            recent = {k: [[round(t, 2), x, y, c] for (t, x, y, c) in v]
                      for k, v in h.recent.items()}
            thumbs = list(h.thumbs.keys())
        return {
            'running': True,
            'fusion': s['fusion'], 'has_fused': has_fused,
            'devices': s['devices'],
            'device_frames': s['device_frames'],
            'device_fps': s.get('device_fps', {}),
            'clock_offsets_ms': s.get('clock_offsets_ms', {}),
            'clock_synced': s.get('clock_synced', {}),
            'messages': s['messages'],
            'objects': s['objects'],
            'windows': s['windows'],
            'windows_multi_device': s['windows_multi_device'],
            'world_hashes': s['world_hashes'],
            'recent': recent,
            'thumbs': thumbs,
        }

    @app.get('/api/hub/fused.csv')
    def download_fused():
        path = os.path.join(ROOT, 'hub_results.fused.csv')
        if not os.path.isfile(path):
            return Response(status_code=404)
        h = console.hub
        if h is not None:
            with h.lock:
                with open(path, 'rb') as f:
                    data = f.read()
            return Response(data, media_type='text/csv',
                            headers={'Content-Disposition': 'attachment; filename="hub_results.fused.csv"'})
        return FileResponse(path, filename='hub_results.fused.csv')

    @app.get('/stream/hub')
    async def stream_hub(request: Request):
        async def gen():
            while True:
                if await request.is_disconnected():
                    break
                h = console.hub
                if h is None or h.stop.is_set():
                    await asyncio.sleep(0.2)
                    continue

                def render():
                    if h.stop.is_set():
                        return None
                    ok, buf = cv2.imencode('.jpg', h.draw(include_thumbs=False),
                                           [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    return buf.tobytes() if ok else None

                # 绘图与 JPEG 编码放到工作线程，避免阻塞 FastAPI 事件循环和状态接口
                jpg = await asyncio.to_thread(render)
                if jpg:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n'
                           b'Content-Length: ' + str(len(jpg)).encode() + b'\r\n\r\n' +
                           jpg + b'\r\n')
                await asyncio.sleep(0.12)
        return StreamingResponse(gen(), media_type='multipart/x-mixed-replace; boundary=frame')

    @app.get('/stream/device/{dev}')
    async def stream_device(dev: str, request: Request):
        async def gen():
            last_img = None
            last = None
            while True:
                if await request.is_disconnected():
                    break
                h = console.hub
                if h is None or h.stop.is_set():
                    await asyncio.sleep(0.2)
                    continue
                with h.lock:
                    img = h.thumbs.get(dev)
                # 缩略图对象没变就不重复编码，避免浏览器多路画面抢占 CPU
                if img is not None and img is not last_img:
                    last_img = img
                    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    if ok:
                        jpg = buf.tobytes()
                        if jpg != last:
                            last = jpg
                            yield (b'--frame\r\nContent-Type: image/jpeg\r\n'
                                   b'Content-Length: ' + str(len(jpg)).encode() + b'\r\n\r\n' +
                                   jpg + b'\r\n')
                await asyncio.sleep(0.12)
        return StreamingResponse(gen(), media_type='multipart/x-mixed-replace; boundary=frame')

    @app.post('/api/device/start')
    def api_device_start(body: Optional[DeviceStartBody] = None):
        ok, msg = console.start_device(body.hub if body else None)
        return {'ok': ok, 'msg': msg}

    @app.post('/api/device/stop')
    def api_device_stop():
        ok, msg = console.stop_device()
        return {'ok': ok, 'msg': msg}

    return app


def pick_port(host, port, tries=20):
    """从 port 开始找第一个能绑定的端口，被占用就顺延到下一个。"""
    for p in range(port, port + tries):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, p))
            return p
        except OSError:
            continue
        finally:
            s.close()
    raise SystemExit('端口 %d~%d 都不可用，请用 --port 指定其他端口' % (port, port + tries - 1))


def main():
    p = argparse.ArgumentParser(description='图形化控制台（本地网页）')
    p.add_argument('--role', choices=['hub', 'device'], default='device',
                   help='hub 表示本机同时是中心站（多一个启动 hub 按钮）')
    p.add_argument('--dev', default=None, help='本机设备名，默认 hub 机 cam-A、设备机 cam-B')
    p.add_argument('--hub', default=None, help='hub 地址 IP:端口，默认 127.0.0.1:9000')
    p.add_argument('--source', default=str(config.CAM_INDEX),
                   help='摄像头序号 / 视频文件 / 图像序列目录')
    p.add_argument('--calib', default=None, help='默认 calib_<dev>.json')
    p.add_argument('--weights', default=config.WEIGHTS)
    p.add_argument('--foot-mode', choices=['box', 'pose', 'auto'], default=config.FOOT_MODE,
                   help='落脚点来源：box 框底中点；pose 强制姿态关键点；auto 有姿态权重则用姿态')
    p.add_argument('--pose-weights', default=config.POSE_WEIGHTS,
                   help='YOLOv8-pose 权重路径（如 yolov8n-pose.pt）')
    p.add_argument('--width', type=int, default=config.CAM_WIDTH)
    p.add_argument('--height', type=int, default=config.CAM_HEIGHT)
    p.add_argument('--imgsz', type=int, default=config.IMGSZ)
    p.add_argument('--conf', type=float, default=config.CONF_THRES)
    p.add_argument('--min-box-h', type=float, default=config.MIN_BOX_H)
    p.add_argument('--device', default=None, help='推理设备，0 表示第一块 GPU')
    p.add_argument('--camera', default=config.CAMERA_FILE,
                   help='相机内参/畸变文件（默认 camera.json；none 表示不启用去畸变）')
    p.add_argument('--source-fps', type=float, default=30.0,
                   help='图像序列回放帧率（仅 --source 为图片目录时生效）')
    p.add_argument('--local', action='store_true',
                   help='单机模式：不连接中心站，只做本机监控与九点评测')
    p.add_argument('--max-fps', type=float, default=0, help='限速，0 表示不限')
    p.add_argument('--port', type=int, default=8080, help='网页端口（被占用时自动顺延到下一个）')
    p.add_argument('--host', default='127.0.0.1', help='监听地址，0.0.0.0 允许局域网访问')
    p.add_argument('--hub-port', type=int, default=protocol.DEFAULT_PORT)
    p.add_argument('--no-browser', action='store_true', help='不自动打开浏览器')
    args = p.parse_args()

    console = Console(args)
    app = create_app(console)
    port = pick_port(args.host, args.port)
    if port != args.port:
        print('[ui] 端口 %d 被占用，顺延到 %d' % (args.port, port))
    url = 'http://127.0.0.1:%d' % port
    print('[ui] role=%s dev=%s calib=%s' % (args.role, console.dev, console.calib_path))
    print('[ui] 浏览器打开 %s' % url)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(app, host=args.host, port=port, log_level='info')
    finally:
        console.stop_device()
        console.stop_hub()


if __name__ == '__main__':
    main()
