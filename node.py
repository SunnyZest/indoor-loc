"""设备端：采集 -> 检测 -> 解算 -> 把结果发到中心站。

和 main.py 的区别：main.py 是单机闭环（自己显示自己存 CSV），
node.py 只做感知，结果交给中心站统一处理。这是"多设备"架构里的设备侧。

    python node.py --dev cam-A --hub 127.0.0.1:9000 --source 0 --calib calib_A.json

设备端默认只发定位与轨迹数据，--thumb 可另发缩略图。
"""
import argparse
import base64
import socket
import sys
import time

import cv2

import config
import protocol
from capture import FrameSource
from detector import PersonDetector
from locate import Locator
from tracking import Tracker, track_frame


def parse_endpoint(text):
    host, _, port = text.partition(':')
    return host or '127.0.0.1', int(port or protocol.DEFAULT_PORT)


class HubLink:
    """到中心站的 TCP 长连接，断了自动重连。"""

    def __init__(self, endpoint, retry_seconds=0):
        self.host, self.port = parse_endpoint(endpoint)
        self.retry_seconds = retry_seconds
        self.hello = None
        self.sock = None
        self._connect()

    def _connect(self):
        deadline = time.time() + self.retry_seconds if self.retry_seconds else None
        while True:
            try:
                s = socket.create_connection((self.host, self.port), timeout=5)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.sock = s
                print('[link] connected %s:%d' % (self.host, self.port))
                return
            except OSError as e:
                if deadline and time.time() > deadline:
                    raise RuntimeError('连不上中心站 %s:%d (%s)' % (self.host, self.port, e))
                print('[link] waiting for hub %s:%d ...' % (self.host, self.port))
                time.sleep(1.0)

    def send(self, msg):
        if msg.get("type") == "hello":
            self.hello = msg
        if self.sock is None:
            self._connect()
        try:
            self.sock.sendall(protocol.encode(msg))
            return True
        except OSError:
            # 中心站挂了或者网络抖了，重连一次再发
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
            self._connect()
            if self.hello and msg is not self.hello:
                self.sock.sendall(protocol.encode(self.hello))
            self.sock.sendall(protocol.encode(msg))
            return True

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


def make_thumbnail(frame, width=320, quality=60):
    h, w = frame.shape[:2]
    thumb = cv2.resize(frame, (width, int(h * width / float(w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', thumb, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode('ascii')


def run_loop(dev, src, det, loc, link, stop_event=None, max_frames=0, max_fps=0.0,
             thumb=False, thumb_every=3, no_region=False, on_frame=None, heartbeat=0.0,
             on_observation=None, tracker=None):
    """设备端主循环：读帧 -> 检测 -> 投影 -> 发送结果。node.py 和 ui.py 共用。

    stop_event: threading.Event，置位后退出；None 表示跑到输入结束或达到 max_frames
    on_frame(frame, loc, records, boxes, fps, n_frame, stats): 每帧回调，
               用于界面叠加、状态更新等；node.py 命令行模式不传
    返回 {'frames': 帧数, 'objs': 目标数}
    """
    tracker = tracker or Tracker()
    det.collect_weak = True
    n_frame = 0
    n_obj = 0
    t0 = time.perf_counter()
    min_dt = 1.0 / max_fps if max_fps > 0 else 0.0
    last_stat = t0
    last_size = None

    while True:
        if stop_event is not None and stop_event.is_set():
            break
        tick = time.perf_counter()
        ok, frame = src.read()
        if not ok:
            break
        n_frame += 1

        observed_at = time.monotonic()
        captured = time.time()
        w, h = src.size_of(frame)
        if n_frame == 1 or (w, h) != last_size:
            last_size = (w, h)
            print('[frame] frame size, %dx%d' % (w, h))
            sx, sy = loc.match_frame_size(w, h)
            if (sx, sy) != (1.0, 1.0):
                print('[warn] frame %dx%d != calib %s, scaled %.3f/%.3f'
                      % (w, h, loc.image_size, sx, sy))

        boxes = det.detect(frame)
        records, drops = loc.project_boxes(boxes, no_region)
        track_frame(tracker, observed_at, det, loc, records, no_region)
        stats = {**det.last_stats, **drops}

        if on_observation is not None:
            on_observation(n_frame, observed_at, records, stats, timestamp=captured)

        objs = [{'u': round(r['u'], 1), 'v': round(r['v'], 1),
                 'x': round(r['x'], 2), 'y': round(r['y'], 2),
                 'conf': round(r['conf'], 3), 'track_id': r['track_id'],
                 **{k: round(r[k], 5) for k in ('fx', 'fy', 'vx', 'vy')}} for r in records]
        # t 用 epoch 秒：跨机器可比，中心站按它做时间窗对齐
        link.send({'type': 'frame', 'dev': dev, 'seq': n_frame,
                   't': round(captured, 4), 'objs': objs, 'stats': stats})
        n_obj += len(objs)

        now = time.perf_counter()
        fps = n_frame / max(now - t0, 1e-6)
        if on_frame is not None:
            on_frame(frame, loc, records, boxes, fps, n_frame, stats)

        # 心跳：每 5 秒打一行，用来确认"还在采、还在发"，
        # raw / drop_h / drop_region 三个数能定位目标卡在哪一步
        if heartbeat and now - last_stat >= heartbeat:
            print('[stat] frames=%d objs=%d fps=%.1f last=%s' % (n_frame, n_obj, fps, stats))
            last_stat = now

        if thumb and n_frame % max(1, thumb_every) == 0:
            b64 = make_thumbnail(frame)
            if b64:
                link.send({'type': 'thumb', 'dev': dev, 'seq': n_frame, 'jpg': b64})

        if max_frames and n_frame >= max_frames:
            break

        if min_dt:
            rest = min_dt - (time.perf_counter() - tick)
            if rest > 0:
                time.sleep(rest)

    return {'frames': n_frame, 'objs': n_obj}


def main():
    p = argparse.ArgumentParser(description='多设备架构：设备端')
    p.add_argument('--dev', required=True, help='设备名，例如 cam-A')
    p.add_argument('--hub', default='127.0.0.1:%d' % protocol.DEFAULT_PORT)
    p.add_argument('--source', default=str(config.CAM_INDEX))
    p.add_argument('--calib', default=config.CALIB_FILE)
    p.add_argument('--weights', default=config.WEIGHTS)
    p.add_argument('--width', type=int, default=config.CAM_WIDTH)
    p.add_argument('--height', type=int, default=config.CAM_HEIGHT)
    p.add_argument('--imgsz', type=int, default=config.IMGSZ)
    p.add_argument('--conf', type=float, default=config.CONF_THRES)
    p.add_argument('--min-box-h', type=float, default=config.MIN_BOX_H)
    p.add_argument('--device', default=None, help='推理设备，0 表示第一块 GPU')
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--max-fps', type=float, default=0, help='限速，回放视频时模拟实时')
    p.add_argument('--thumb', action='store_true', help='同时发缩略图供前端分屏')
    p.add_argument('--thumb-every', type=int, default=3, help='每 N 帧发一张缩略图')
    p.add_argument('--retry', type=float, default=0, help='等待中心站的秒数，0 表示一直等')
    p.add_argument('--no-region', action='store_true',
                   help='临时关闭有效区域过滤，用来确认目标是不是被区域判掉了（调试用）')
    args = p.parse_args()

    # 标定文件读不到就直接说清楚怎么修，不要抛一长串 traceback
    try:
        loc = Locator(args.calib)
    except FileNotFoundError:
        print('[ERROR] 找不到标定文件: %s' % args.calib)
        print('        先标定，再启动本程序：')
        print('        python calib.py --source %s --shared common_ground.json --out %s'
              % (args.source, args.calib))
        return 2
    except Exception as e:
        print('[ERROR] 标定文件读不出来: %s (%s)' % (args.calib, e))
        print('        删掉它重新标定一次')
        return 2

    det = PersonDetector(weights=args.weights, imgsz=args.imgsz, conf=args.conf,
                         min_box_h=args.min_box_h, device=args.device)
    try:
        src = FrameSource(args.source, args.width, args.height)
    except Exception as e:
        print('[ERROR] 打不开视频源 %s: %s' % (args.source, e))
        print('        摄像头被占用就关掉微信/腾讯会议；序号不对就试 --source 1')
        return 2

    print('[link] connecting to hub %s ...' % args.hub)
    link = HubLink(args.hub, args.retry)

    # 坐标系指纹：中心站靠它判断各设备是否映射到同一个地面坐标系
    wpts = loc.corners_world if len(loc.corners_world) else []
    link.send({
        'type': 'hello',
        'dev': args.dev,
        'world_hash': protocol.world_hash(wpts) if len(wpts) == 4 else None,
        'corners_world': wpts.tolist() if len(wpts) else [],
        'image_size': list(loc.image_size),
        'calib': args.calib,
        'thumb': bool(args.thumb),
    })

    print('[init] dev=%s source=%s device=%s  (标定=%s)'
          % (args.dev, args.source, det.device, args.calib))
    det.warmup(3)

    t0 = time.perf_counter()
    try:
        res = run_loop(args.dev, src, det, loc, link,
                       max_frames=args.max_frames, max_fps=args.max_fps,
                       thumb=args.thumb, thumb_every=args.thumb_every,
                       no_region=args.no_region, heartbeat=5.0)
    except (ValueError, RuntimeError) as exc:
        print('[ERROR]', exc)
        return 2
    finally:
        link.close()
        src.release()
    n_frame, n_obj = res['frames'], res['objs']
    if not n_obj:
        print('[warn] 未输出有效坐标，请检查中心站逐帧日志')
    el = time.perf_counter() - t0
    print('[done] dev=%s frames=%d objs=%d avg_fps=%.2f'
          % (args.dev, n_frame, n_obj, n_frame / el if el > 0 else 0.0))


if __name__ == '__main__':
    sys.exit(main())
