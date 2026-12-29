"""全局参数。改这一个文件就能调整全部行为，其余模块不要写死数值。"""

# ---------- M2 检测 ----------
WEIGHTS = 'yolov8n.pt'      # 本地权重路径；找不到时 ultralytics 会尝试联网下载
IMGSZ = 640                 # 送进模型的输入边长，1080P 原图缩到 640 再推理
CONF_THRES = 0.4            # 置信度下限，低于此值丢弃
NMS_IOU = 0.45              # NMS 的 IoU 阈值，用推理库内置实现，不单独调参
MIN_BOX_H = 40              # 检测框最小高度（像素）；过远的框落脚点误差会被放大
CLASS_PERSON = 0            # COCO 里 person 的类别号

# ---------- M1 采集 ----------
CAM_INDEX = 0
CAM_WIDTH = 1920
CAM_HEIGHT = 1080
CAM_MJPEG = True            # 摄像头走 MJPG 四字符码，否则很多机器 1080P 只能跑 5fps

# ---------- 输出 ----------
CALIB_FILE = 'calibration.json'
RESULT_CSV = 'results.csv'
SUMMARY_JSON = 'run_summary.json'

# ---------- 地面跟踪与双机融合，距离单位米，时间单位秒 ----------
TRACK_LOW = 0.10       # 弱框只更新已有轨迹，不参与新建或评测
TRACK_GATE = 0.55
TRACK_KEEP = 0.85
PREDICT_FOR = 0.35
TRACK_NOISE = 0.10     # 单轴观测标准差初值
ACCEL_NOISE = 2.0
FUSION_GATE = 0.50
PAIR_SKEW = 0.080
PAIR_WAIT = 0.16       # 本机等待乱序包的时长
