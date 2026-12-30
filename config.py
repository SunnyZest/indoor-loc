"""全局参数。改这一个文件就能调整全部行为，其余模块不要写死数值。"""

# ---------- M2 检测 ----------
WEIGHTS = 'yolov8n.pt'      # 本地权重路径；找不到时 ultralytics 会尝试联网下载
IMGSZ = 640                 # 送进模型的输入边长，1080P 原图缩到 640 再推理
CONF_THRES = 0.4            # 置信度下限，低于此值丢弃
NMS_IOU = 0.45              # NMS 的 IoU 阈值，用推理库内置实现，不单独调参
MIN_BOX_H = 40              # 检测框最小高度（像素，按 1080P 标定）；运行时会按帧高自动缩放
MIN_BOX_H_REF_H = 1080      # MIN_BOX_H 对应的参考帧高
CLASS_PERSON = 0            # COCO 里 person 的类别号

# ---------- 脚部关键点（可选） ----------
FOOT_MODE = 'auto'          # box=框底中点；pose=强制姿态模型；auto=有模型用姿态、无模型回退框底
POSE_WEIGHTS = 'yolov8n-pose.pt'  # 本地姿态权重；auto 模式下文件不存在会自动回退框底中点
POSE_KP_CONF = 0.25         # 脚踝关键点置信度下限
POSE_MATCH_IOU = 0.50       # 姿态检测框与普通检测框按 IoU 一对一匹配的门限
POSE_VERIFY_CONF = 0.65     # 低于此置信度的检测框必须获得姿态关键点确认，否则丢弃（仅姿态启用时）
NMS_CONTAIN_IOU = 0.80      # 额外去重：小框与大框交集/小框面积 >= 此值视为重复框（补足常规 IoU-NMS 对嵌套框的漏杀）
POSE_MIN_Y_RATIO = 0.45     # 脚踝关键点必须落在检测框 45% 高度以下，剔除半身截断画面里的膝/髋误配
POSE_STRIDE_RATIO = 0.08    # 双脚纵向差超过框高此比例视为迈步，优先取触地支撑脚而非悬空脚均值
POSE_SOLE_OFFSET = 0.045    # 全身框脚踝关节到鞋底触地平面的框高比例下移补偿
POSE_TOP_CLIP_SOLE_OFFSET = 0.08  # 画面上沿截断（仅拍到腿部）时的脚踝到鞋底框高比例下移补偿

# ---------- M1 采集 ----------
CAM_INDEX = 0
CAM_WIDTH = 1920
CAM_HEIGHT = 1080
CAM_FPS = 30                # 显式请求高帧率，配合 MJPG 避免高分辨率退回 5fps
CAM_MJPEG = True            # 摄像头走 MJPG 四字符码，否则很多机器 1080P 只能跑 5fps
CAM_ASYNC = True            # 实时摄像头后台最新帧抓取，消除驱动队列积压延迟并重叠采集与推理
CAMERA_FILE = 'camera.json' # 可选：tools/camera_calib.py 生成的内参/畸变文件；不存在则不做去畸变
CAMERA_ALPHA = 0.0          # 去畸变时保留画面的比例，0 表示裁掉黑边、保留有效像素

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
MAX_VIEWS = 4          # 支持同时融合的最大相机路数（默认 4，原来固定 2）
HUB_CLOCK_SYNC = True       # 中心站对跨机实时时间戳自动估计并补偿系统时钟/缓冲固定偏差
CLOCK_SYNC_MIN_SKEW = 0.12  # 触发跨机时钟补偿的最小持续偏差（秒）；同机或已校时节点不触发
# ---------- 多视角几何融合：像素误差经单应雅可比传播为地面协方差 ----------
FOOT_PIXEL_SIGMA_PX = 4.0   # 落脚点像素测量标准差（像素）；姿态关键点可单独覆盖
POSE_PIXEL_SIGMA_PX = 3.0   # 使用脚部关键点时的像素标准差
CALIB_SIGMA_M = 0.08        # 单应标定系统误差标准差（米）
FUSION_MIN_SIGMA_M = 0.03   # 融合协方差特征值下限，防止数值退化
FUSION_MAX_SIGMA_M = 1.5    # 融合协方差特征值上限，防止远处/异常几何权重爆炸
MAHALANOBIS_GATE = 13.8     # 2 自由度卡方 99.9% 门限（约 3.7 sigma）
FUSION_FALLBACK_SIGMA_M = 0.15  # 无单应/无像素坐标时的各向同性观测标准差（米）
