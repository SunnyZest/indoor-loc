"""M1 视频采集：把摄像头、视频文件、图像序列统一成同一种"逐帧读取"接口。

这样切换实时采集和数据集回放只需要改命令行参数，主循环一行都不用动，
"换机后可复现"这项验收也靠它。

若 --camera 指向的相机内参文件（默认 camera.json）存在且分辨率匹配，
所有帧在返回前会先做去畸变，后续检测、标定和单应映射都在去畸变后的像素坐标下工作。
"""
import glob
import json
import os
import threading
import time

import cv2
import numpy as np

import config


class FrameSource:
    """统一的帧输入源。

    source 支持三种写法：
      '0' / '1'        摄像头序号
      'xxx.mp4'        视频文件
      'some_dir'       图像序列目录（按文件名排序，MOT17 的 img1/ 就是这种）

    时间语义：
      timestamp(): 写入 CSV / 发送给中心站的采集时间。摄像头为 epoch 秒；
                   视频/图像序列为从 0 开始的媒体时间（帧号 / fps），可复现。
      clock():     跟踪与卡尔曼滤波使用的单调时间轴。摄像头为 monotonic 秒；
                   视频/图像序列为媒体时间秒。
    """

    def __init__(self, source, width=config.CAM_WIDTH, height=config.CAM_HEIGHT,
                 use_mjpg=config.CAM_MJPEG, fps=30.0, camera_file=config.CAMERA_FILE,
                 async_read=None):
        self.source = str(source)
        self.frame_id = 0
        self.kind = None
        self._cap = None
        self._files = None
        self._t0 = time.perf_counter()
        self.actual_size = None
        self.requested_size = (width, height)
        self._media_fps = float(fps) if fps and fps > 0.1 else 30.0

        self._async_enabled = False
        self._reader_thread = None
        self._reader_stop = False
        self._reader_done = False
        self._cond = threading.Condition()
        self._latest_frame = None
        self._latest_ok = False
        self._latest_seq = 0
        self._consumed_seq = 0
        self._latest_epoch = None
        self._latest_mono = None
        self._last_epoch = None
        self._last_mono = None

        cf = camera_file
        if isinstance(cf, str) and cf.strip().lower() in ('', 'none', 'off'):
            cf = None
        self.camera_file = cf
        self.camera_loaded = False
        self.camera_roi = None
        self._camera_checked = False
        self._map1 = None
        self._map2 = None

        if os.path.isdir(self.source):
            self._files = sorted(
                glob.glob(os.path.join(self.source, '*.jpg')) +
                glob.glob(os.path.join(self.source, '*.png')) +
                glob.glob(os.path.join(self.source, '*.jpeg'))
            )
            if not self._files:
                raise FileNotFoundError('目录里没有图片: %s' % self.source)
            self.kind = 'images'
            self.actual_size = self._peek_image_size()
        elif self.source.isdigit():
            self.kind = 'camera'
            self._cap = self._open_camera(int(self.source), width, height, use_mjpg)
            use_async = getattr(config, 'CAM_ASYNC', True) if async_read is None else bool(async_read)
            if use_async:
                self._start_async_reader()
        else:
            if not os.path.exists(self.source):
                raise FileNotFoundError('输入不存在: %s' % self.source)
            self.kind = 'video'
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                raise RuntimeError('视频打不开: %s' % self.source)
            self.actual_size = (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap_fps = self._cap.get(cv2.CAP_PROP_FPS)
            if cap_fps and cap_fps > 0.1:
                self._media_fps = float(cap_fps)

    # ---------- 打开摄像头 ----------
    @staticmethod
    def _configure_camera(cap, width, height, use_mjpg, target_fps):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if use_mjpg:
            # Windows MSMF/DSHOW 设置宽高后常把格式重置回 YUY2(5fps)，必须再次锁定 MJPG 与帧率
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        if target_fps and target_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(target_fps))

    @classmethod
    def _open_camera(cls, index, width, height, use_mjpg):
        target_fps = float(getattr(config, 'CAM_FPS', 30) or 30)
        backend = cv2.CAP_MSMF if os.name == 'nt' else cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            raise RuntimeError('摄像头 %d 打不开（被别的程序占用？）' % index)
        cls._configure_camera(cap, width, height, use_mjpg, target_fps)
        # 预读几帧让驱动完成分辨率切换，并实测是否被锁在 5fps YUY2 模式
        t0 = time.perf_counter()
        ok_cnt = 0
        last_shape = None
        for _ in range(3):
            ok, f = cap.read()
            if ok and f is not None:
                ok_cnt += 1
                last_shape = f.shape[:2]
        dt = time.perf_counter() - t0
        rep_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        # Windows 下部分 UVC 摄像头在 MSMF 后端下忽略 MJPG 固定跑 4~5fps，尝试 DSHOW 择优
        if os.name == 'nt' and use_mjpg and hasattr(cv2, 'CAP_DSHOW') and (
                (0 < rep_fps <= 10.0) or (ok_cnt >= 2 and dt > 0.45)):
            cap.release()
            alt = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if alt.isOpened():
                cls._configure_camera(alt, width, height, use_mjpg, target_fps)
                t1 = time.perf_counter()
                alt_ok, alt_shape = 0, None
                for _ in range(3):
                    ok, f = alt.read()
                    if ok and f is not None:
                        alt_ok += 1
                        alt_shape = f.shape[:2]
                alt_dt = time.perf_counter() - t1
                alt_fps = alt.get(cv2.CAP_PROP_FPS) or 0.0
                if alt_ok > 0 and (last_shape is None or alt_shape == last_shape) and (
                        alt_fps > max(rep_fps, 10.0) or alt_dt < dt * 0.75):
                    return alt
                alt.release()
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap = cv2.VideoCapture(index)
            cls._configure_camera(cap, width, height, use_mjpg, target_fps)
            for _ in range(2):
                cap.read()
        return cap

    def _start_async_reader(self):
        """后台持续排空摄像头缓冲队列，仅保留最新一帧与真实抓取时刻。"""
        self._async_enabled = True
        self._reader_stop = False
        self._reader_done = False
        self._reader_thread = threading.Thread(
            target=self._reader_loop, name='cam-reader-%s' % self.source, daemon=True)
        self._reader_thread.start()

    def _reader_loop(self):
        consecutive_fail = 0
        while not self._reader_stop:
            cap = self._cap
            if cap is None:
                break
            ok, frame = cap.read()
            t_epoch = time.time()
            t_mono = time.monotonic()
            if not ok or frame is None:
                consecutive_fail += 1
                if consecutive_fail >= 8:
                    with self._cond:
                        self._latest_ok = False
                        self._reader_done = True
                        self._cond.notify_all()
                    break
                time.sleep(0.01)
                continue
            consecutive_fail = 0
            with self._cond:
                self._latest_frame = frame
                self._latest_ok = True
                self._latest_epoch = t_epoch
                self._latest_mono = t_mono
                self._latest_seq += 1
                self._cond.notify_all()
        with self._cond:
            self._reader_done = True
            self._cond.notify_all()

    def _peek_image_size(self):
        img = cv2.imread(self._files[0])
        return (img.shape[1], img.shape[0]) if img is not None else None

    # ---------- 去畸变 ----------
    def _apply_camera(self, frame):
        """首次读取时加载 camera.json 并建立去畸变映射；配置不匹配则跳过。"""
        if not self._camera_checked:
            self._camera_checked = True
            if self.camera_file and os.path.exists(self.camera_file):
                try:
                    with open(self.camera_file, 'r', encoding='utf-8') as f:
                        cam = json.load(f)
                    K = np.array(cam['camera_matrix'], dtype=np.float64)
                    dist = np.array(cam['dist_coeffs'], dtype=np.float64).reshape(1, -1)
                    size = (int(cam['image_size'][0]), int(cam['image_size'][1]))
                except Exception as exc:
                    print('[warn] 相机内参文件读取失败，跳过去畸变: %s (%s)' % (self.camera_file, exc))
                    return frame
                h, w = frame.shape[:2]
                if (w, h) != size:
                    print('[warn] 相机内参分辨率为 %dx%d，当前帧为 %dx%d，已跳过去畸变；'
                          '请用相同分辨率重新运行 tools/camera_calib.py' % (size[0], size[1], w, h))
                    return frame
                new_K, roi = cv2.getOptimalNewCameraMatrix(
                    K, dist, (w, h), config.CAMERA_ALPHA, (w, h))
                self._map1, self._map2 = cv2.initUndistortRectifyMap(
                    K, dist, None, new_K, (w, h), cv2.CV_16SC2)
                self.camera_roi = tuple(int(v) for v in roi)
                self.camera_loaded = True
                print('[camera] 已启去畸变: %s (%dx%d)' % (self.camera_file, w, h))
        if self._map1 is not None:
            return cv2.remap(frame, self._map1, self._map2, cv2.INTER_LINEAR)
        return frame

    # ---------- 读取 ----------
    def read(self):
        """返回 (ok, frame)。frame 为 BGR。"""
        if self.kind == 'images':
            if self.frame_id >= len(self._files):
                return False, None
            frame = cv2.imread(self._files[self.frame_id])
            ok = frame is not None
        elif self._async_enabled:
            with self._cond:
                if self._latest_seq == self._consumed_seq and not self._reader_done:
                    self._cond.wait(timeout=2.0)
                if self._latest_seq == self._consumed_seq or not self._latest_ok or self._latest_frame is None:
                    return False, None
                frame = self._latest_frame.copy()
                self._consumed_seq = self._latest_seq
                self._last_epoch = self._latest_epoch
                self._last_mono = self._latest_mono
                ok = True
        else:
            ok, frame = self._cap.read()
            if not ok:
                # 摄像头偶发丢帧，重试一次；文件读到尾就直接结束
                ok, frame = self._cap.read()
            if ok and self.kind == 'camera':
                self._last_epoch = time.time()
                self._last_mono = time.monotonic()
        if ok:
            frame = self._apply_camera(frame)
            self.frame_id += 1
        return ok, frame

    def timestamp(self):
        """采集时间戳：摄像头为真实抓帧 epoch 秒；离线源为从 0 起的确定性媒体秒。"""
        if self.kind == 'camera':
            return self._last_epoch if self._last_epoch is not None else time.time()
        return max(0, self.frame_id - 1) / self._media_fps

    def clock(self):
        """跟踪使用的单调时间轴：摄像头为真实抓帧 monotonic 秒；离线源为媒体秒。"""
        if self.kind == 'camera':
            return self._last_mono if self._last_mono is not None else time.monotonic()
        return max(0, self.frame_id - 1) / self._media_fps

    def size_of(self, frame):
        if frame is None:
            return None
        return (frame.shape[1], frame.shape[0])

    @property
    def total(self):
        if self.kind == 'images':
            return len(self._files)
        if self.kind == 'video':
            return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        return 0

    def release(self):
        self._reader_stop = True
        if self._async_enabled:
            with self._cond:
                self._cond.notify_all()
            if self._reader_thread is not None and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=1.0)
            self._reader_thread = None
            self._async_enabled = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
