"""M2 目标检测：YOLOv8n COCO 预训练权重，只取 person 类，不做重新训练。

三条过滤规则都在这里落地：置信度、框高、NMS。
落脚点是否落在有效区域内属于几何问题，放在 M3（locate.py）里判。
"""
from collections import namedtuple

import config

# 检测框，坐标为原图像素
Box = namedtuple('Box', 'x1 y1 x2 y2 conf')


class PersonDetector:
    def __init__(self, weights=config.WEIGHTS, imgsz=config.IMGSZ, conf=config.CONF_THRES,
                 iou=config.NMS_IOU, min_box_h=config.MIN_BOX_H, device=None, half=None):
        from ultralytics import YOLO  # 延迟导入：不跑检测时不拖慢启动

        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.collect_weak = False
        self.weak_boxes = []
        self.iou = iou
        self.min_box_h = min_box_h

        if device is None:
            import torch
            device = 0 if torch.cuda.is_available() else 'cpu'
        self.device = device
        # 半精度只在 GPU 上开，CPU 上 ultralytics 会报错
        self.half = (str(device) != 'cpu') if half is None else bool(half)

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

        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            if float(c) < self.conf:
                if y2 - y1 >= self.min_box_h:
                    self.weak_boxes.append(Box(float(x1), float(y1), float(x2), float(y2), float(c)))
                continue
            self.last_stats['raw'] += 1
            if (y2 - y1) < self.min_box_h:
                self.last_stats['drop_height'] += 1
                continue  # 太远的目标，落脚点像素误差会被单应矩阵放大
            boxes.append(Box(float(x1), float(y1), float(x2), float(y2), float(c)))

        boxes.sort(key=lambda b: -b.conf)  # 单帧内按置信度降序编号
        self.last_stats['kept'] = len(boxes)
        return boxes

    def warmup(self, n=3):
        """前几帧含 CUDA/cuDNN 初始化，不计入帧率统计。"""
        import numpy as np
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        for _ in range(n):
            self.detect(dummy)
