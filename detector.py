"""M2 目标检测：YOLOv8n COCO 预训练权重，只取 person 类，不做重新训练。

三条过滤规则都在这里落地：置信度、框高、NMS。
落脚点是否落在有效区域内属于几何问题，放在 M3（locate.py）里判。
"""
from collections import namedtuple

import config

# 检测框，坐标为原图像素；foot_u/foot_v 为可选脚部关键点（由 pose.py 填入）
Box = namedtuple('Box', 'x1 y1 x2 y2 conf foot_u foot_v', defaults=(None, None))


class PersonDetector:
    def __init__(self, weights=config.WEIGHTS, imgsz=config.IMGSZ, conf=config.CONF_THRES,
                 iou=config.NMS_IOU, min_box_h=config.MIN_BOX_H, device=None, half=None,
                 ref_height=config.MIN_BOX_H_REF_H, foot_mode=config.FOOT_MODE,
                 pose_weights=config.POSE_WEIGHTS, pose_kp_conf=config.POSE_KP_CONF):
        from ultralytics import YOLO  # 延迟导入：不跑检测时不拖慢启动

        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.collect_weak = False
        self.weak_boxes = []
        self.iou = iou
        self.min_box_h = min_box_h
        self.ref_height = float(ref_height) if ref_height and ref_height > 0 else float(config.MIN_BOX_H_REF_H)

        if device is None:
            import torch
            device = 0 if torch.cuda.is_available() else 'cpu'
        self.device = device
        # 半精度只在 GPU 上开，CPU 上 ultralytics 会报错
        self.half = (str(device) != 'cpu') if half is None else bool(half)

        # 可选脚部关键点：权重不存在时 auto 回退框底中点，box 模式完全不加载
        self.foot_estimator = None
        if foot_mode and str(foot_mode) != 'box':
            from pose import FootKeypointEstimator
            self.foot_estimator = FootKeypointEstimator(
                weights=pose_weights, mode=foot_mode, device=self.device, imgsz=imgsz,
                kp_conf=pose_kp_conf, half=self.half)
            if not self.foot_estimator.enabled and self.foot_estimator.reason:
                print('[foot] %s' % self.foot_estimator.reason)
        self.foot_mode = ('pose' if (self.foot_estimator is not None and
                                     self.foot_estimator.enabled) else 'box')
        self.foot_pixel_sigma = (config.POSE_PIXEL_SIGMA_PX if self.foot_mode == 'pose'
                                 else config.FOOT_PIXEL_SIGMA_PX)

    def min_height_for(self, frame):
        """把 1080P 基准最小框高按当前帧高自动缩放，720P 无需手工改阈值。"""
        if frame is None or not hasattr(frame, 'shape') or len(frame.shape) < 2:
            return float(self.min_box_h)
        ref = getattr(self, 'ref_height', config.MIN_BOX_H_REF_H)
        if not ref or ref <= 0:
            return float(self.min_box_h)
        return float(self.min_box_h) * float(frame.shape[0]) / float(ref)

    @staticmethod
    def _box_area(b):
        return max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)

    def _suppress_contained(self, boxes):
        """补足常规 IoU-NMS 对嵌套/包含框的漏杀：小框大部分落在高置信大框内则丢弃。"""
        if len(boxes) < 2:
            return boxes
        thresh = float(getattr(config, 'NMS_CONTAIN_IOU', 0.80))
        kept, dropped = [], 0
        for b in boxes:  # 已按置信度降序
            area_b = self._box_area(b)
            duplicate = False
            for k in kept:
                ix1, iy1 = max(b.x1, k.x1), max(b.y1, k.y1)
                ix2, iy2 = min(b.x2, k.x2), min(b.y2, k.y2)
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                inter = iw * ih
                small = min(area_b, self._box_area(k))
                if small > 1e-6 and inter / small >= thresh:
                    duplicate = True
                    break
            if duplicate:
                dropped += 1
            else:
                kept.append(b)
        if dropped:
            self.last_stats['drop_duplicate'] = dropped
        return kept

    def detect(self, frame):
        """返回按置信度降序排列的 Box 列表。"""
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=min(config.TRACK_LOW, self.conf) if self.collect_weak else self.conf,
            iou=self.iou,
            classes=[config.CLASS_PERSON],
            device=self.device,
            half=self.half,
            verbose=False,
        )[0]

        self.weak_boxes = []
        boxes = []
        # 每帧的过滤统计，node.py 的心跳会打出来，
        # 用来区分"没检出人"和"检出了但被规则丢掉"
        self.last_stats = {'raw': 0, 'drop_height': 0, 'kept': 0}
        if result.boxes is None or len(result.boxes) == 0:
            return boxes

        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        min_h = self.min_height_for(frame)
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            if float(c) < self.conf:
                if y2 - y1 >= min_h:
                    self.weak_boxes.append(Box(float(x1), float(y1), float(x2), float(y2), float(c)))
                continue
            self.last_stats['raw'] += 1
            if (y2 - y1) < min_h:
                self.last_stats['drop_height'] += 1
                continue  # 太远的目标，落脚点像素误差会被单应矩阵放大
            boxes.append(Box(float(x1), float(y1), float(x2), float(y2), float(c)))

        boxes.sort(key=lambda b: -b.conf)  # 单帧内按置信度降序编号
        boxes = self._suppress_contained(boxes)
        est = getattr(self, 'foot_estimator', None)
        if est is not None and getattr(est, 'enabled', False) and boxes:
            boxes = est.annotate_boxes(frame, boxes)
            self.last_stats['foot_pose'] = int(getattr(est, 'last_foot_count', 0))
            # 级联确认：高置信框直接保留；中低置信框必须被姿态关键点确认，
            # 用来压掉室内杂物/反光造成的假阳性（类似开源里 detector + pose/ReID 二次确认的做法）
            verify_conf = float(getattr(config, 'POSE_VERIFY_CONF', 0.65))
            kept, drop_pose = [], 0
            for b in boxes:
                has_foot = (getattr(b, 'foot_u', None) is not None and
                            getattr(b, 'foot_v', None) is not None)
                if b.conf >= verify_conf or has_foot:
                    kept.append(b)
                else:
                    drop_pose += 1
            if drop_pose:
                self.last_stats['drop_pose'] = drop_pose
            boxes = kept
        self.last_stats['kept'] = len(boxes)
        return boxes

    def warmup(self, n=3):
        """前几帧含 CUDA/cuDNN 初始化，不计入帧率统计。"""
        import numpy as np
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        for _ in range(n):
            self.detect(dummy)
        est = getattr(self, 'foot_estimator', None)
        if est is not None and getattr(est, 'enabled', False):
            est.warmup(dummy)
