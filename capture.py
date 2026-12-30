"""M1 视频采集：把摄像头、视频文件、图像序列统一成同一种"逐帧读取"接口。

这样切换实时采集和数据集回放只需要改命令行参数，主循环一行都不用动，
"换机后可复现"这项验收也靠它。

若 --camera 指向的相机内参文件（默认 camera.json）存在且分辨率匹配，
所有帧在返回前会先做去畸变，后续检测、标定和单应映射都在去畸变后的像素坐标下工作。
"""
import glob
import json
import os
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
                 use_mjpg=config.CAM_MJPEG, fps=30.0, camera_file=config.CAMERA_FILE):
        self.source = str(source)
        self.frame_id = 0
        self.kind = None
        self._cap = None
        self._files = None
        self._t0 = time.perf_counter()
        self.actual_size = None
        self.requested_size = (width, height)
        self._media_fps = float(fps) if fps and fps > 0.1 else 30.0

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
        else:
            ok, frame = self._cap.read()
            if not ok:
                # 摄像头偶发丢帧，重试一次；文件读到尾就直接结束
                ok, frame = self._cap.read()
        if ok:
            frame = self._apply_camera(frame)
            self.frame_id += 1
        return ok, frame

    def timestamp(self):
        """采集时间戳：摄像头为 epoch 秒；离线源为从 0 起的确定性媒体秒。"""
        if self.kind == 'camera':
            return time.time()
        return max(0, self.frame_id - 1) / self._media_fps

    def clock(self):
        """跟踪使用的单调时间轴：摄像头为 monotonic 秒；离线源为媒体秒。"""
        if self.kind == 'camera':
            return time.monotonic()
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
        if self._cap is not None:
            self._cap.release()
            self._cap = None
