"""中心站：接收多台设备的结果，做时间窗对齐与数据合成，落 CSV，可选俯视图回显。

    python hub.py --port 9000 --csv hub_results.csv --view

原始逐设备结果保留，另存跨设备跟踪结果到同名 .fused.csv。
"""
import argparse
import base64
import csv
import json
import socket
import threading
import time
from collections import defaultdict, deque

import numpy as np

from pathlib import Path
import config
from fusion import Fusion
from tracking import PALETTE
import protocol
from diagnostics import FrameLog

CSV_HEADER = ['window_id', 't', 'dev', 'obj_idx', 'u', 'v', 'x', 'y', 'conf', 'track_id', 'fx', 'fy', 'seq']


class Hub:
    def __init__(self, csv_path, view=False, port=protocol.DEFAULT_PORT, trail=20, summary=None):
        self.lock = threading.Lock()
        self.csv_path = csv_path
        self.view = view

        self.fused_path = Path(csv_path).with_suffix('.fused.csv')
        self.log = FrameLog(csv_path, summary, [self.fused_path])
        self.fusion = Fusion(self.fused_path, trail)
        self._csv = open(csv_path, 'w', newline='', encoding='utf-8')
        self._writer = csv.writer(self._csv)
        self._writer.writerow(CSV_HEADER)
        self._csv.flush()   # 表头立即落盘，否则文件是 0 字节，排查时看不出到底有没有在工作

        self.devices = {}                      # dev -> 元信息
        # 兼容旧版监控接口，俯视图另按全局 ID 绘制。
        self.trail = max(1, int(trail))
        self.recent = defaultdict(lambda: deque(maxlen=self.trail))
        self.thumbs = {}                       # dev -> 最新缩略图
        self.window_devs = defaultdict(set)    # window_id -> 出现过的设备（只要发过帧就算）
        self.window_devs_obj = defaultdict(set)  # window_id -> 真正有目标的设备
        self.dev_frames = defaultdict(int)     # dev -> 收到的帧数，用来区分"没连上"和"没检出"
        self.dev_arrivals = defaultdict(lambda: deque(maxlen=25))
        self.dev_deltas = defaultdict(lambda: deque(maxlen=25))
        self.dev_clock_offset = {}             # dev -> 估计的 (hub_epoch - dev_epoch) 秒
        self.dev_clock_synced = {}             # dev -> 是否已启用跨机时钟偏差补偿
        self._last_fusion_t = {}               # dev -> 最近一次送入融合器的单调时间戳
        self.n_msg = 0
        self.n_obj = 0
        self.t_start = time.time()
        self.world_hashes = {}
        self.dev_conn = {}                     # dev -> 当前连接的线程 ident
        self.stop = threading.Event()
        self.port = port

    # ---------- 收包 ----------
    def on_message(self, msg):
        kind = msg.get('type')
        if kind == 'hello':
            self._on_hello(msg)
        elif kind == 'frame':
            self._on_frame(msg)
        elif kind == 'thumb':
            self._on_thumb(msg)

    def _on_hello(self, msg):
        dev = msg['dev']
        with self.lock:
            if self._csv.closed:
                return
            self.fusion.register(msg)
            self.devices[dev] = {
                'world_hash': msg.get('world_hash'),
                'corners_world': msg.get('corners_world') or [],
                'image_size': msg.get('image_size'),
                'calib': msg.get('calib'),
                'since': time.time(),
            }
            self.world_hashes[dev] = msg.get('world_hash')
            self.dev_conn[dev] = threading.current_thread().ident
        print('[hello] dev=%s calib=%s image_size=%s world_hash=%s (devices=%d)'
              % (dev, msg.get('calib'), msg.get('image_size'), msg.get('world_hash'),
                 len(self.devices)))
        self._check_world_consistency()

    def on_disconnect(self, dev, ident):
        """连接断开：仅当断的是该设备当前连接时才注销，避免重连瞬间误删新连接。"""
        with self.lock:
            if self._csv.closed or self.dev_conn.get(dev) != ident:
                return
            self.dev_conn.pop(dev, None)
            self.fusion.remove(dev)
            self.devices.pop(dev, None)
            self.world_hashes.pop(dev, None)
            self.dev_arrivals.pop(dev, None)
            self.dev_deltas.pop(dev, None)
            self.dev_clock_offset.pop(dev, None)
            self.dev_clock_synced.pop(dev, None)
            self._last_fusion_t.pop(dev, None)
        print('[conn] dev=%s disconnected (devices=%d)' % (dev, len(self.devices)))

    def _check_world_consistency(self):
        """所有设备的坐标系指纹必须一致，否则融合出来的坐标没有可比性。"""
        with self.lock:
            hashes = {d: h for d, h in self.world_hashes.items() if h}
        if len(set(hashes.values())) > 1:
            print('[ERROR] 坐标系不一致，各设备的 world_hash 如下，请用同一组公共控制点重标：')
            for d, h in hashes.items():
                print('        %-8s %s' % (d, h))

    def _align_fusion_time(self, dev, t):
        """对真实 epoch 实时流估计跨机时钟/管线固定偏差，持续超过门限时自动对齐到中心站时钟。"""
        now_mono = time.monotonic()
        self.dev_arrivals[dev].append(now_mono)
        t_fusion = t
        # 仅针对真实摄像头 epoch 秒（> 1e9）；离线回放或单元测试合成秒数严格保持原值
        if t > 1e9:
            now_epoch = time.time()
            self.dev_deltas[dev].append(now_epoch - t)
            med = float(np.median(self.dev_deltas[dev]))
            self.dev_clock_offset[dev] = med
            min_skew = float(getattr(config, 'CLOCK_SYNC_MIN_SKEW', 0.12))
            if getattr(config, 'HUB_CLOCK_SYNC', True) and abs(med) >= min_skew:
                t_fusion = t + (med - 0.025)
                self.dev_clock_synced[dev] = True
            else:
                self.dev_clock_synced[dev] = False
        prev = self._last_fusion_t.get(dev)
        if prev is not None and t_fusion <= prev and self.dev_clock_synced.get(dev):
            t_fusion = prev + 1e-4
        self._last_fusion_t[dev] = t_fusion
        return t_fusion

    def _on_frame(self, msg):
        dev = msg['dev']
        t = float(msg['t'])
        objs = msg.get('objs') or []
        wid = int(t / protocol.WINDOW_SEC)
        with self.lock:
            if self._csv.closed:
                return
            for i, o in enumerate(objs, 1):
                self._writer.writerow([wid, '%.3f' % t, dev, i,
                                       int(round(o['u'])), int(round(o['v'])),
                                       '%.2f' % o['x'], '%.2f' % o['y'],
                                       '%.3f' % o['conf'], o.get('track_id',''),
                                       o.get('fx',''), o.get('fy',''), msg.get('seq','')])
                self.recent[dev].append((t, o['x'], o['y'], o['conf']))
                self.n_obj += 1
            self.window_devs[wid].add(dev)
            self.dev_frames[dev] += 1
            if objs:
                self.window_devs_obj[wid].add(dev)
            self.n_msg += 1
            # 每帧刷一次：中心站要能边跑边看，不能等进程退出才落盘
            self._csv.flush()
            self.log.write(dev, msg.get('seq', ''), t, msg.get('stats'), len(objs))
            t_fusion = self._align_fusion_time(dev, t)
            self.fusion.push(dict(msg, t=t_fusion, objs=objs))

    def _on_thumb(self, msg):
        import cv2
        try:
            raw = base64.b64decode(msg['jpg'])
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                with self.lock:
                    self.thumbs[msg['dev']] = img
        except Exception:
            pass

    # ---------- 统计 ----------
    def stats(self):
        with self.lock:
            fusion = self.fusion.snapshot()
            diagnostics = dict(self.log.totals)
            devs = list(self.devices)
            windows = len(self.window_devs)
            multi = sum(1 for s in self.window_devs.values() if len(s) >= 2)
            multi_obj = sum(1 for s in self.window_devs_obj.values() if len(s) >= 2)
            frames = dict(self.dev_frames)
            n_msg, n_obj = self.n_msg, self.n_obj
            dev_fps = {}
            for d in devs:
                arr = self.dev_arrivals.get(d)
                if arr and len(arr) >= 2 and arr[-1] > arr[0]:
                    dev_fps[d] = round((len(arr) - 1) / (arr[-1] - arr[0]), 1)
            clock_offsets_ms = {d: int(round(v * 1000.0)) for d, v in self.dev_clock_offset.items() if d in devs}
            clock_synced = {d: bool(self.dev_clock_synced.get(d)) for d in devs}
        el = max(time.time() - self.t_start, 1e-6)
        return {
            'devices': devs,
            'diagnostics': diagnostics,
            'fusion': fusion,
            'device_frames': frames,
            'device_fps': dev_fps,
            'clock_offsets_ms': clock_offsets_ms,
            'clock_synced': clock_synced,
            'messages': n_msg,
            'objects': n_obj,
            'msg_per_sec': round(n_msg / el, 2),
            'windows': windows,
            'windows_multi_device': multi,
            'windows_multi_device_with_obj': multi_obj,
            'window_sec': protocol.WINDOW_SEC,
            'world_hashes': self.world_hashes,
        }

    def close(self):
        with self.lock:
            if not self._csv.closed:
                self._csv.close()
                self.log.close()
                self.fusion.close()

    # ---------- 绘图 ----------
    def draw(self, include_thumbs=True):
        import cv2
        with self.lock:
            dev_polys = [d['corners_world'] for d in self.devices.values() if len(d.get('corners_world') or ()) >= 3]
            corners = [c for poly in dev_polys for c in poly]
            fused = self.fusion.snapshot()
            targets = fused['targets']
            blocked = fused['reason']
            paths = {r['track_id']: list(self.fusion.tracker.tracks[r['track_id']].path)
                     for r in targets if r['track_id'] in self.fusion.tracker.tracks}
            colors = {r['track_id']: self.fusion.tracker.tracks[r['track_id']].color
                      for r in targets if r['track_id'] in self.fusion.tracker.tracks}
            thumbs = dict(self.thumbs)
            devs = list(self.devices)

        if corners:
            xs = [c[0] for c in corners]
            ys = [c[1] for c in corners]
        else:
            xs, ys = [0.0, 6.0], [0.0, 4.0]
        x0, x1 = min(xs) - 0.6, max(xs) + 0.6
        y0, y1 = min(ys) - 0.6, max(ys) + 0.6
        x1 = max(x1, x0 + 1e-3)
        y1 = max(y1, y0 + 1e-3)

        pw, ph = 900, 600
        show_strip = bool(include_thumbs and thumbs)
        strip = 150 if show_strip else 0
        canvas = np.full((ph + strip, pw, 3), 26, dtype=np.uint8)

        def to_px(X, Y):
            px = 64 + (X - x0) / (x1 - x0) * (pw - 128)
            py = ph - 52 - (Y - y0) / (y1 - y0) * (ph - 104)
            return int(round(px)), int(round(py))

        px_per_m = 0.5 * ((pw - 128) / (x1 - x0) + (ph - 104) / (y1 - y0))

        # 1 米网格
        gx = np.arange(np.ceil(x0), np.floor(x1) + 1, 1.0)
        gy = np.arange(np.ceil(y0), np.floor(y1) + 1, 1.0)
        for g in gx:
            cv2.line(canvas, to_px(g, y0), to_px(g, y1), (48, 52, 60), 1)
            cv2.putText(canvas, '%dm' % int(round(g)), (to_px(g, y0)[0] - 10, ph - 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 148, 160), 1, cv2.LINE_AA)
        for g in gy:
            cv2.line(canvas, to_px(x0, g), to_px(x1, g), (48, 52, 60), 1)
            cv2.putText(canvas, '%dm' % int(round(g)), (16, to_px(x0, g)[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 148, 160), 1, cv2.LINE_AA)
        cv2.putText(canvas, 'Ground Plane (m)   X ->   Y ^', (64, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (215, 222, 232), 1, cv2.LINE_AA)

        # 绘制标定地面多边形边界及角点编号 P1..P4
        ref_poly = dev_polys[0] if dev_polys else [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]
        poly_px = np.asarray([to_px(c[0], c[1]) for c in ref_poly], dtype=np.int32)
        cv2.polylines(canvas, [poly_px], True, (40, 165, 225), 2, cv2.LINE_AA)
        for idx, (wx, wy) in enumerate(ref_poly, 1):
            cx, cy = to_px(wx, wy)
            cv2.circle(canvas, (cx, cy), 4, (0, 205, 255), -1, cv2.LINE_AA)
            cv2.putText(canvas, 'P%d' % idx, (cx + 6, cy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 215, 245), 1, cv2.LINE_AA)

        # 一台设备都没连上时给出明确提示，避免误判成"检测不到人"
        if not devs:
            cv2.putText(canvas, 'waiting for devices ...', (pw // 2 - 128, ph // 2 - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (150, 150, 150), 2, cv2.LINE_AA)
            cv2.putText(canvas, 'no node connected to port %d yet' % self.port,
                        (pw // 2 - 150, ph // 2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (110, 110, 110), 1, cv2.LINE_AA)
            cv2.putText(canvas, 'start node.py on each camera, or check firewall / hub ip',
                        (pw // 2 - 196, ph // 2 + 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1, cv2.LINE_AA)

        # 每条轨迹单独绘制。预测使用空心圆，实测使用实心圆，含融合不确定度圈。
        for r in targets:
            tid = r['track_id']
            color = PALETTE[colors.get(tid, 0) % len(PALETTE)]
            pts = [to_px(*p) for p in paths.get(tid, ())]
            if len(pts) > 1:
                cv2.polylines(canvas, [np.asarray(pts, np.int32)], False, color, 2, cv2.LINE_AA)
            px, py = to_px(r['x'], r['y'])
            sigma = r.get('sigma_m')
            if isinstance(sigma, (int, float)) and sigma > 0:
                rad = max(10, min(120, int(round(sigma * px_per_m))))
                cv2.circle(canvas, (px, py), rad, tuple(int(c * 0.45) for c in color), 1, cv2.LINE_AA)
            if r['kind'] == 'predicted':
                cv2.circle(canvas, (px, py), 8, color, 2, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (px, py), 9, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 7, color, -1, cv2.LINE_AA)
            cv2.putText(canvas, 'G%d %s (%.2f, %.2f)' % (tid, r['kind'], r['x'], r['y']),
                        (px + 11, py - 8), cv2.FONT_HERSHEY_SIMPLEX, .50, color, 1, cv2.LINE_AA)
        if blocked and devs:
            cv2.putText(canvas, 'Fusion paused: check calibration and device count', (64, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (100, 160, 255), 1, cv2.LINE_AA)

        s = self.stats()
        cv2.putText(canvas, 'devices=%d  msgs=%d  objs=%d  windows=%d (both-frame %d / both-det %d)'
                    % (len(s['devices']), s['messages'], s['objects'],
                       s['windows'], s['windows_multi_device'],
                       s['windows_multi_device_with_obj']),
                    (64, ph - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 216, 224), 1, cv2.LINE_AA)

        # 缩略图分屏（独立 --view 窗口使用；网页端已有独立卡片可传 include_thumbs=False）
        if show_strip:
            x = 8
            for dev in devs:
                img = thumbs.get(dev)
                if img is None:
                    continue
                h = strip - 24
                w = int(img.shape[1] * h / float(img.shape[0]))
                small = cv2.resize(img, (w, h))
                if x + w > pw - 8:
                    break
                canvas[ph + 16:ph + 16 + h, x:x + w] = small
                cv2.putText(canvas, dev, (x + 4, ph + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
                x += w + 8
        return canvas


def client_thread(conn, addr, hub):
    print('[conn] %s:%d' % addr)
    buf = b''
    dev = None
    try:
        while not hub.stop.is_set():
            chunk = conn.recv(65536)
            if not chunk:
                break
            buf += chunk
            if len(buf) > protocol.MAX_LINE_BYTES and b'\n' not in buf:
                print('[warn] message from %s exceeds %d bytes, connection closed'
                      % (addr[0], protocol.MAX_LINE_BYTES))
                break
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                if not line.strip():
                    continue
                if len(line) > protocol.MAX_LINE_BYTES:
                    print('[warn] oversized message from %s ignored' % addr[0])
                    continue
                try:
                    msg = protocol.decode(line)
                    hub.on_message(msg)
                    if msg.get('type') == 'hello' and msg.get('dev'):
                        dev = msg['dev']
                except Exception as e:
                    print('[warn] bad message from %s: %s' % (addr[0], e))
    except OSError:
        pass
    finally:
        conn.close()
        if dev:
            hub.on_disconnect(dev, threading.current_thread().ident)
        print('[conn] closed %s:%d' % addr)


def server_thread(hub, port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # Windows 上 SO_REUSEADDR 允许两个进程绑同一端口（第二个也能"成功"），
    # 结果是 node 连到了另一个看不见的 hub，画面永远是空的。
    # 用 SO_EXCLUSIVEADDRUSE 独占端口，重复启动会直接报错。
    if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind(('0.0.0.0', port))
    except OSError as e:
        print('[ERROR] 端口 %d 绑不上: %s' % (port, e))
        print('        多半已经有一个 hub 在跑了，先关掉它；或换端口 --port 9001')
        hub.stop.set()
        return
    srv.listen(8)
    srv.settimeout(0.5)
    print('[hub] listening on 0.0.0.0:%d' % port)
    while not hub.stop.is_set():
        try:
            conn, addr = srv.accept()
        except socket.timeout:
            continue
        except OSError:
            break
        threading.Thread(target=client_thread, args=(conn, addr, hub), daemon=True).start()
    srv.close()


def main():
    p = argparse.ArgumentParser(description='多设备架构：中心站')
    p.add_argument('--port', type=int, default=protocol.DEFAULT_PORT)
    p.add_argument('--csv', default='hub_results.csv')
    p.add_argument('--summary', default='hub_summary.json')
    p.add_argument('--view', action='store_true', help='弹出地面俯视图窗口')
    p.add_argument('--duration', type=float, default=0, help='运行秒数，0 表示一直跑')
    p.add_argument('--trail', type=int, default=20,
                   help='每条全局轨迹画多少个历史点，0 表示只画当前点不画拖尾')
    args = p.parse_args()

    hub = Hub(args.csv, args.view, args.port, args.trail, args.summary)
    threading.Thread(target=server_thread, args=(hub, args.port), daemon=True).start()

    t_end = time.time() + args.duration if args.duration > 0 else None
    try:
        if args.view:
            import cv2
            cv2.namedWindow('hub', cv2.WINDOW_AUTOSIZE)
            while not hub.stop.is_set():
                cv2.imshow('hub', hub.draw())
                if (cv2.waitKey(40) & 0xFF) == ord('q'):
                    break
                if t_end and time.time() > t_end:
                    break
            cv2.destroyAllWindows()
        else:
            while not hub.stop.is_set():
                time.sleep(0.2)
                if t_end and time.time() > t_end:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        hub.stop.set()
        time.sleep(0.3)
        hub.close()
        s = hub.stats()
        with open(args.summary, 'w', encoding='utf-8') as f:
            json.dump(s, f, ensure_ascii=False, indent=2)
        print('[done] devices=%s messages=%d objects=%d windows=%d multi_device_windows=%d'
              % (s['devices'], s['messages'], s['objects'],
                 s['windows'], s['windows_multi_device']))
        print('[done] csv=%s summary=%s' % (args.csv, args.summary))


if __name__ == '__main__':
    main()
