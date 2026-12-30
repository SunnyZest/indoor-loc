"""可选脚部关键点定位：用 YOLOv8-pose 的左右脚踝关键点替代检测框底边中点。

默认 --foot-mode auto：
  - 本地存在 yolov8n-pose.pt 时启用姿态模型；
  - 不存在时自动回退到框底边中点，不改变原有行为。
强制 --foot-mode pose 且权重缺失会直接报错；--foot-mode box 可彻底关闭。

实现要点：
  1. 检测框仍由 PersonDetector 的 YOLOv8n 检测模型给出；
  2. 姿态模型在同一帧上输出人体框与 17 个 COCO 关键点（脚踝为 15/16）；
  3. 两个检测结果按 IoU 做匈牙利一对一匹配；
  4. 取置信度达标的左右脚踝加权中点作为落脚点，匹配失败或关键点不可见时
     由 Locator.foot_point 回退到检测框底边中点。
"""
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

import config

ANKLE_LEFT = 15
ANKLE_RIGHT = 16


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, 'cpu'):
        x = x.cpu().numpy()
    return np.asarray(x)


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter)


def ankle_foot_point(keypoints_xy, keypoints_conf=None, kp_conf=config.POSE_KP_CONF,
                     img_w=0, img_h=0):
    """从单个人的关键点里取脚部落脚点 (u, v)；不可见时返回 None。

    keypoints_xy: (17, 2) 像素坐标；keypoints_conf: (17,) 置信度或 None。
    左右脚踝均有效时取置信度加权中点；只有一个有效时取该脚踝。
    """
    try:
        pts = np.asarray(keypoints_xy, dtype=np.float64).reshape(-1, 2)
    except Exception:
        return None
    if pts.shape[0] <= max(ANKLE_LEFT, ANKLE_RIGHT):
        return None
    if keypoints_conf is None:
        conf = np.ones(pts.shape[0], dtype=np.float64)
    else:
        try:
            conf = np.asarray(keypoints_conf, dtype=np.float64).reshape(-1)
        except Exception:
            conf = np.ones(pts.shape[0], dtype=np.float64)
        if conf.shape[0] < pts.shape[0]:
            conf = np.concatenate([conf, np.ones(pts.shape[0] - conf.shape[0])])
    valid = []
    for idx in (ANKLE_LEFT, ANKLE_RIGHT):
        x, y = pts[idx]
        c = float(conf[idx])
        if not np.isfinite([x, y, c]).all() or c < kp_conf:
            continue
        if x == 0.0 and y == 0.0:
            continue
        if img_w and img_h and not (0.0 <= x <= img_w and 0.0 <= y <= img_h):
            continue
        valid.append((float(x), float(y), c))
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0][0], valid[0][1]
    (x1, y1, c1), (x2, y2, c2) = valid
    w = c1 + c2
    if w <= 0:
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return (x1 * c1 + x2 * c2) / w, (y1 * c1 + y2 * c2) / w


def refine_box_foot_point(box, keypoints_xy, keypoints_conf=None,
                          kp_conf=config.POSE_KP_CONF, img_w=0, img_h=0):
    """结合检测框几何修正姿态落脚点，解决斜视角迈步悬空脚上漂与脚踝-鞋底高度差。

    1. 剔除落在检测框上半部（< POSE_MIN_Y_RATIO）的异常脚踝点（半身截断时常见膝/髋误配）；
    2. 迈步时双脚纵向距离拉开，取图像下方（v 更大）的触地支撑脚，避免与悬空摆动脚取平均导致点漂在小腿上；
    3. COCO 脚踝关键点位于外踝关节，距鞋底触地平面存在高度差，按全身/上沿截断框做鞋底下移补偿。
    """
    try:
        pts = np.asarray(keypoints_xy, dtype=np.float64).reshape(-1, 2)
    except Exception:
        return None
    if pts.shape[0] <= max(ANKLE_LEFT, ANKLE_RIGHT):
        return None
    if keypoints_conf is None:
        conf = np.ones(pts.shape[0], dtype=np.float64)
    else:
        try:
            conf = np.asarray(keypoints_conf, dtype=np.float64).reshape(-1)
        except Exception:
            conf = np.ones(pts.shape[0], dtype=np.float64)
        if conf.shape[0] < pts.shape[0]:
            conf = np.concatenate([conf, np.ones(pts.shape[0] - conf.shape[0])])

    bx1, by1, bx2, by2 = float(box.x1), float(box.y1), float(box.x2), float(box.y2)
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    min_y = by1 + float(getattr(config, 'POSE_MIN_Y_RATIO', 0.45)) * bh
    max_y = by2 + 0.12 * bh
    min_x = bx1 - 0.18 * bw
    max_x = bx2 + 0.18 * bw

    valid = []
    for idx in (ANKLE_LEFT, ANKLE_RIGHT):
        x, y = pts[idx]
        c = float(conf[idx])
        if not np.isfinite([x, y, c]).all() or c < kp_conf:
            continue
        if x == 0.0 and y == 0.0:
            continue
        if img_w and img_h and not (0.0 <= x <= img_w and 0.0 <= y <= img_h):
            continue
        if not (min_x <= x <= max_x and min_y <= y <= max_y):
            continue
        valid.append((float(x), float(y), c))

    if not valid:
        return None
    if len(valid) == 1:
        u, v = valid[0][0], valid[0][1]
    else:
        # 按图像纵向排序：y 更大的一侧更靠近地面（迈步时的支撑脚）
        hi, lo = (valid[0], valid[1]) if valid[0][1] <= valid[1][1] else (valid[1], valid[0])
        stride_px = max(12.0, float(getattr(config, 'POSE_STRIDE_RATIO', 0.08)) * bh)
        if lo[1] - hi[1] > stride_px:
            w_lo, w_hi = lo[2] * 0.85, hi[2] * 0.15
            u = (lo[0] * w_lo + hi[0] * w_hi) / max(w_lo + w_hi, 1e-6)
            v = lo[1]
        else:
            w = hi[2] + lo[2]
            u = (hi[0] * hi[2] + lo[0] * lo[2]) / w if w > 0 else (hi[0] + lo[0]) / 2.0
            v = (hi[1] * hi[2] + lo[1] * lo[2]) / w if w > 0 else (hi[1] + lo[1]) / 2.0

    # 脚踝关节 -> 鞋底触地面下移补偿（不超过检测框底边 by2）
    if v < by2:
        if by1 <= 12.0:
            # 画面上沿截断（俯拍仅见腿部）：框底紧贴鞋底，补偿比例更大
            shift = float(getattr(config, 'POSE_TOP_CLIP_SOLE_OFFSET', 0.08)) * bh
            v = min(by2, max(v + shift, by2 - 0.05 * bh))
        else:
            shift = float(getattr(config, 'POSE_SOLE_OFFSET', 0.045)) * bh
            v = min(by2, v + shift)
    return float(u), float(v)


def match_feet(boxes, pose_dets, iou_thres=config.POSE_MATCH_IOU):
    """把姿态结果里的脚部点按 IoU 一对一匹配到检测框。

    返回 {box_index: (u, v)}；没有有效脚部点或 IoU 不达标的框不返回。
    """
    if not boxes or not pose_dets:
        return {}
    mat = np.zeros((len(boxes), len(pose_dets)), dtype=np.float64)
    for i, box in enumerate(boxes):
        b = (box.x1, box.y1, box.x2, box.y2)
        for j, pd in enumerate(pose_dets):
            if pd.get('foot') is None:
                continue
            mat[i, j] = _iou(b, pd['box'])
    cost = np.where(mat >= iou_thres, -mat, 1e6)
    rows, cols = linear_sum_assignment(cost)
    out = {}
    for i, j in zip(rows, cols):
        if mat[i, j] >= iou_thres and pose_dets[j].get('foot') is not None:
            foot = pose_dets[j]['foot']
            out[int(i)] = (float(foot[0]), float(foot[1]))
    return out


class FootKeypointEstimator:
    """YOLOv8-pose 脚部关键点估计器；权重缺失时按模式回退或报错。"""

    def __init__(self, weights=config.POSE_WEIGHTS, mode=config.FOOT_MODE,
                 device=None, imgsz=config.IMGSZ, conf=0.25,
                 kp_conf=config.POSE_KP_CONF, iou_thres=config.POSE_MATCH_IOU,
                 half=None):
        self.mode = mode
        self.enabled = False
        self.reason = ''
        self.model = None
        self.last_foot_count = 0
        if mode == 'box':
            self.reason = 'disabled by --foot-mode box'
            return
        if mode not in ('auto', 'pose'):
            raise ValueError('foot_mode 只能是 box / pose / auto: %r' % (mode,))
        path = weights or config.POSE_WEIGHTS
        if not os.path.exists(path):
            if mode == 'pose':
                raise FileNotFoundError(
                    '找不到姿态权重 %s；请把 yolov8n-pose.pt 放到项目根目录，'
                    '或改用 --foot-mode box/auto' % path)
            self.reason = 'pose weights not found: %s (fallback to box)' % path
            return
        from ultralytics import YOLO  # 延迟导入：未启用姿态时不加载
        self.model = YOLO(path)
        self.weights = path
        self.imgsz = imgsz
        self.conf = conf
        self.kp_conf = kp_conf
        self.iou_thres = iou_thres
        if device is None:
            import torch
            device = 0 if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.half = (str(device) != 'cpu') if half is None else bool(half)
        self.pixel_sigma = config.POSE_PIXEL_SIGMA_PX
        self.enabled = True

    def warmup(self, frame):
        if self.enabled:
            self.estimate(frame)

    def estimate(self, frame):
        """返回 [{'box': (x1,y1,x2,y2), 'conf': float, 'foot': (u,v)|None}, ...]。"""
        if not self.enabled or self.model is None:
            return []
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=[config.CLASS_PERSON],
            device=self.device,
            half=self.half,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        xyxy = _to_numpy(result.boxes.xyxy).reshape(-1, 4)
        confs = _to_numpy(result.boxes.conf).reshape(-1)
        kxy = None
        kconf = None
        if getattr(result, 'keypoints', None) is not None:
            kxy = _to_numpy(getattr(result.keypoints, 'xy', None))
            kconf = _to_numpy(getattr(result.keypoints, 'conf', None))
        h, w = frame.shape[:2] if hasattr(frame, 'shape') else (0, 0)
        dets = []
        for idx, (box, c) in enumerate(zip(xyxy, confs)):
            foot = None
            kp_xy, kp_c = None, None
            if kxy is not None and idx < len(kxy):
                kp_xy = kxy[idx]
                if kconf is not None and idx < len(kconf):
                    kp_c = kconf[idx]
                foot = ankle_foot_point(kp_xy, kp_c, self.kp_conf, w, h)
            dets.append({'box': tuple(float(v) for v in box),
                         'conf': float(c), 'foot': foot,
                         'kxy': kp_xy, 'kconf': kp_c})
        return dets

    def annotate_boxes(self, frame, boxes):
        """把可用的脚部点写入检测框；未匹配的框保持 foot_u/foot_v=None。"""
        self.last_foot_count = 0
        if not self.enabled or not boxes:
            return boxes
        pose_dets = self.estimate(frame)
        if not pose_dets:
            return boxes
        h, w = frame.shape[:2] if hasattr(frame, 'shape') else (0, 0)
        # 先按 IoU 一对一匹配检测框与姿态框（若携带原始关键点则结合检测框做触地修正）
        mat = np.zeros((len(boxes), len(pose_dets)), dtype=np.float64)
        cand_feet = {}
        for i, box in enumerate(boxes):
            b = (box.x1, box.y1, box.x2, box.y2)
            for j, pd in enumerate(pose_dets):
                if pd.get('kxy') is not None:
                    foot = refine_box_foot_point(
                        box, pd['kxy'], pd.get('kconf'),
                        getattr(self, 'kp_conf', config.POSE_KP_CONF), w, h)
                else:
                    foot = pd.get('foot')
                if foot is None:
                    continue
                cand_feet[(i, j)] = foot
                mat[i, j] = _iou(b, pd['box'])
        if not cand_feet:
            return boxes
        cost = np.where(mat >= self.iou_thres, -mat, 1e6)
        rows, cols = linear_sum_assignment(cost)
        feet = {}
        for i, j in zip(rows, cols):
            if mat[i, j] >= self.iou_thres and (int(i), int(j)) in cand_feet:
                fpt = cand_feet[(int(i), int(j))]
                feet[int(i)] = (float(fpt[0]), float(fpt[1]))
        self.last_foot_count = len(feet)
        if not feet:
            return boxes
        return [b._replace(foot_u=feet[i][0], foot_v=feet[i][1]) if i in feet else b
                for i, b in enumerate(boxes)]
