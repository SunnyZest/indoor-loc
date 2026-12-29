"""M1 视频采集：把摄像头、视频文件、图像序列统一成同一种"逐帧读取"接口。

这样切换实时采集和数据集回放只需要改命令行参数，主循环一行都不用动，
"换机后可复现"这项验收也靠它。
"""
import glob
import os
import time

import cv2

import config


class FrameSource:
    """统一的帧输入源。

    source 支持三种写法：
      '0' / '1'        摄像头序号
      'xxx.mp4'        视频文件
      'some_dir'       图像序列目录（按文件名排序，MOT17 的 img1/ 就是这种）
    """

    def __init__(self, source, width=config.CAM_WIDTH, height=config.CAM_HEIGHT,
                 use_mjpg=config.CAM_MJPEG):
        self.source = str(source)
        self.frame_id = 0
        self.kind = None
        self._cap = None
        self._files = None
        self._t0 = time.perf_counter()
        self.actual_size = None
        self.requested_size = (width, height)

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
        else:
            if not os.path.exists(self.source):
                raise FileNotFoundError('输入不存在: %s' % self.source)
            self.kind = 'video'
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                raise RuntimeError('视频打不开: %s' % self.source)
            self.actual_size = (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    # ---------- 打开摄像头 ----------
    @staticmethod
    def _open_camera(index, width, height, use_mjpg):
        # Windows 下 MSMF 对 1080P 支持最好；DSHOW 兼容性好但高分辨率常被限帧
        backend = cv2.CAP_MSMF if os.name == 'nt' else cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            raise RuntimeError('摄像头 %d 打不开（被别的程序占用？）' % index)
        if use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # 有些驱动要先读几帧才真正切到目标分辨率
        for _ in range(3):
            cap.read()
        return cap

    def _peek_image_size(self):
        img = cv2.imread(self._files[0])
        return (img.shape[1], img.shape[0]) if img is not None else None

    # ---------- 读取 ----------
    def read(self):
        """返回 (ok, frame)。frame 为 BGR。"""
        if self.kind == 'images':
            if self.frame_id >= len(self._files):
                return False, None
            frame = cv2.imread(self._files[self.frame_id])
            ok = frame is not None
        else:
            ok, frame = self._cap.read()
            if not ok:
                # 摄像头偶发丢帧，重试一次；文件读到尾就直接结束
                ok, frame = self._cap.read()
        if ok:
            self.frame_id += 1
        return ok, frame

    def timestamp(self):
        """该帧被取到的时刻（秒，相对启动）。CSV 里记这个，别记墙上时间。"""
        return time.perf_counter() - self._t0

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
        if self._cap is not None:
            self._cap.release()
            self._cap = None
