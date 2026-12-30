# 基于视觉传感的室内目标检测与定位系统（单机跟踪与多机融合）

单台摄像头 → YOLOv8n 检出人员 → 取检测框底边中点（落脚点）→ 地面四点标定求单应矩阵 → 映射为场地平面坐标 → 实时叠加显示 + CSV 记录。

## 0. 环境

要求 Python 3.9+，依赖版本见 `requirements.txt`。推荐用 conda 或 venv 建一个独立环境：

```bash
conda create -n indoor-loc python=3.9 -y
conda activate indoor-loc
pip install -r requirements.txt
```

验证依赖是否齐全：

```bash
python -c "from scipy.optimize import linear_sum_assignment; import fastapi, uvicorn; print('ok')"
```

验证过的版本组合：Python 3.9 / opencv 4.9.0 / ultralytics 8.3.221 / torch 2.5.1。需要 GPU 加速时，请安装与本机显卡匹配的 CUDA 版 PyTorch。

权重默认读取项目根目录的 `yolov8n.pt`。如果缺失，把 YOLOv8n 权重放到项目根目录，或修改 `config.py` 里的 `WEIGHTS`。**不要**让它自动联网下载。

### 0.1 需要自行下载或本地生成的文件（不在仓库内）

仓库只包含代码和配置，以下大文件/本机产物需要自己准备：

| 文件 | 必需性 | 获取方式 |
|---|---|---|
| `yolov8n.pt` | **必需**（人员检测） | 手动下载后放到项目根目录；约 6.5 MB，`.gitignore` 已忽略 `*.pt`，不会进 Git |
| `yolov8n-pose.pt` | **可选**（脚部关键点） | 手动下载后放到项目根目录；约 6.6 MB。缺失时 `--foot-mode auto` 自动回退框底中点；`--foot-mode pose` 强制需要 |
| `camera.json` | **可选**（镜头去畸变） | 本地运行 `python tools/camera_calib.py --source 0 --pattern 9x6 --square 0.025` 实拍棋盘格生成；不存在则不做去畸变；生成后需重做地面标定 |
| `calib_cam-*.json` / `calibration.json` | 本地标定产物 | 用 `calib.py` 或网页「场地标定」生成；仓库自带旧示例仅用于演示，多机须用 `--shared common_ground.json` 重标并保证 `world_hash` 一致 |
| `common_ground.json` | 仓库已含 | 多机共享地面坐标系；场地尺寸/角点不同时自行修改后重新标定 |
| 带标注数据集（CAVIAR / PETS2009 / MOT17 / CrowdHuman） | 仅验证召回率时需要 | 从 OpenDataLab 或各数据集官网自行下载，运行系统本身不需要 |

两个 `.pt` 权重可直接用浏览器下载，或在项目根目录执行（GitHub 直连慢时可走代理）：

```bash
curl -L -o yolov8n.pt      https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
curl -L -o yolov8n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt
```

下载后确认文件在项目根目录（与 `main.py`、`config.py` 同级）；也可通过 `--weights` / `--pose-weights` 指定其他路径。

## 1. 五分钟跑通

```bash
cd indoor-loc

# 第一步：标定（只需要做一次，相机之后不许移动）
python calib.py --source 0 --world "0,0;6,0;6,4;0,4"

# 第二步：跑主程序
python main.py --source 0

# 第三步：测帧率（必须关显示，否则 waitKey 会吃掉帧率）
python main.py --source 0 --no-show --max-frames 300

# 第四步：出指标
python metrics.py fps --summary run_summary.json
```

## 2. 标定怎么落地

标定是整个方案唯一的物理环节，也是误差的主要来源，做法要讲究：

1. 相机固定好，**之后不许再动**（笔记本合盖、碰桌子都会失效，建议用书垫高或换外接摄像头）。
2. 在地面用胶带贴出一个矩形，四角清晰可见，卷尺量出长宽。
3. 以矩形左下角为原点 (0,0)，得到四个角的真实坐标，例如 `0,0 / 6,0 / 6,4 / 0,4`。
4. 运行 `calib.py`，在画面上按 **左上 → 右上 → 右下 → 左下** 的顺序点四个角，顺序必须和 `--world` 一致。
5. 四角内样本残差只能检查求解方向，数学上恒近零，**不能代表定位精度**。用 `--points` 追加 1~2 个未参与拟合的实测点做留出验证，例如 `"...;960,600,3,2"`（前 4 组拟合、第 5 组为留出点）；网页标定和九点实验也可验证。
6. 标定四角本身构成凸四边形，顺序错误（自交/凹）会被程序直接拒绝。有效区域默认等于标定四角；若需要覆盖画面边缘，可显式解耦：`--roi full` 使用整幅画面，或 `--roi "x,y;x,y;..."` 指定自定义 ROI。网页标定弹窗中也有“有效区域使用整幅画面”复选框。
7. 镜头畸变明显（广角、边缘目标偏移大）时，先做相机内参标定再标地面：

```bash
python tools/camera_calib.py --source 0 --pattern 9x6 --square 0.025
python calib.py --source 0 --world "0,0;6,0;6,4;0,4"   # 基于去畸变后的画面重新点角点
```

`camera_calib.py` 生成 `camera.json` 后，`main.py` / `node.py` / `ui.py` / `calib.py` 会自动加载并去畸变（`--camera none` 可关闭）。相机内参分辨率必须与运行分辨率一致，否则自动跳过去畸变并打印警告。

> 交互窗口里：左键加点、右键撤销、Enter 计算、r 重来、q 放弃。
> 窗口过宽会自动缩放到 1280 宽显示，点击坐标会自动换算回原图，不用管。

`calibration.json` 里的 `H` 是**像素 → 世界**方向，代码里直接正乘，不需要求逆。这是最容易搞反的地方，`locate.py` 顶部有注释锁死语义。

## 3. 关于用笔记本摄像头实时采集

可以，已实测可跑通 1920×1080@30fps（MSMF 后端 + MJPG）。三个注意点：

- **广角畸变**：内置摄像头是广角镜头，画面边缘的目标落脚点会被拉偏，尽量让人在画面中间 2/3 区域活动。
- **必须固定**：这是硬约束，不是建议。相机一动，标定就废。
- **分辨率要显式请求**：不设置的话很多机器默认只给 640×480，`MIN_BOX_H = 40` 以 1080P 为基准，运行时会按实际帧高自动缩放（720P 约 27，480P 约 18），无需手工改阈值。
- **镜头畸变**：内置摄像头/广角镜头边缘的落脚点会被拉偏。可运行 `tools/camera_calib.py` 生成 `camera.json`，采集端自动去畸变；标定完成后需要重新做地面四点标定。

如果室内光线不好导致召回偏低，优先加一盏灯，而不是去调阈值。

## 4. 数据集

**先说清楚用途边界**：检测部分有现成数据集，**定位精度（米级）没有开源真值**，9 个控制点必须自己拿卷尺测、自己站上去测。数据集能帮的是三件事：替代摄像头做可复现测试、自动算召回率、压测遮挡场景。

| 数据集 | 机位 | 标注 | 用途 |
|---|---|---|---|
| **MOT17**（静态机位序列 02/04/05/09/10/11/13） | 固定相机，1080P | 逐帧 person 框 | **首选**。符合"相机固定"前提，带标注能自动算召回率，替代"人工数 200 帧" |
| **CrowdHuman** | 混合 | 全身框 + 头框 + 可见区 | 压测遮挡与粘连 |
| **PETS2009**（S2.L1 / S3） | 固定相机、俯视 | person 框 | 视角最接近"地面平面"假设 |
| **CAVIAR** | 固定相机（室内商场/走廊） | person 框 | 纯室内，光照接近方案假设 |
| **Oxford Town Centre** | 固定相机 | 2500 帧头部标注 | 带相机标定信息，适合验证平面映射几何正确性 |
| **WiderPerson / CityPersons** | 混合 | 密集 person 框 | 仅在想重训时当训练集 |
| **COCO2017 val 的 person 子集** | 混合 | person 框 | 与预训练同分布，冒烟测试快，但召回虚高，别当验收依据 |

获取：国内走 [OpenDataLab](https://opendatalab.com) 镜像（CrowdHuman、MOT 系列都有，比官网快很多）；MOT 官方 [motchallenge.net](https://motchallenge.net)，CrowdHuman 官方 [crowdhuman.org](https://www.crowdhuman.org)。

> DukeMTMC 因隐私问题已下架，网上流传的压缩包别用。

### MOT17 用法

只下 `MOT17-04` 这类单序列（约 1~2 GB），解压后结构应为：

```
MOT17-04/
├── img1/000001.jpg ...
└── gt/gt.txt
```

然后：

```bash
python tools/check_dataset.py --seq path/to/MOT17-04
python metrics.py recall --seq path/to/MOT17-04
python main.py --source path/to/MOT17-04/img1 --no-show
```

**注意**：换视频 = 换机位 = H 失效，回放数据集前要先在数据集画面上重新标定一次（用 `calib.py --source path/to/MOT17-04/img1`，真实米制距离可以假设，比如按 10 m × 8 m 算，出来的就是场地相对坐标）。

## 5. 验收对照

| 指标 | 要求 | 怎么测 | 命令 |
|---|---|---|---|
| 检测召回率 | ≥ 0.90 | 数据集序列自动算，并同时输出精确率/F1（匈牙利一对一匹配） | `metrics.py recall --seq ...` |
| 定位精度 | 平均误差 ≤ 0.30 m | 9 个控制点，每点站 3 s 按数字键打标签 | `metrics.py locate` |
| 实时性 | 1080P ≥ 10 FPS | 纯处理耗时 | `metrics.py fps` |
| 输出完整 | 每帧每人一行 | 检查 results.csv | — |
| 可复现 | 换机可跑通 | 按 README 复跑 | — |

控制点测量流程：

1. 在有效区域内部按 3×3 布 9 个独立点，避开标定四角，卷尺量坐标填进 `groundtruth.csv`。示例只作格式参考。
2. 运行 `python main.py --source 0`。单人站稳后按点号键，保持至少 3 秒并确保有 20 个有效帧。每次移动前先按 `0`，下一个点站稳后再按对应数字。
3. 按 `0` 取消标签，按 `q` 退出。
4. `python metrics.py locate --csv results.csv --gt groundtruth.csv`

`results.csv` 前 8 列依次是帧号、时间戳、帧内序号、像素坐标 (u, v)、世界坐标 (x, y) 和置信度；第 9 列 `point_id` 是评测辅助列（未打标签为 -1），第 10~12 列 `track_id`、`fx`、`fy` 是跟踪辅助列，不需要时可整列删掉。实时摄像头的 `timestamp` 是 epoch 秒（与中心站一致）；视频/图像序列回放时是从 0 开始的媒体秒（帧号/媒体 fps，可复现），图像序列可用 `--source-fps` 指定回放帧率。

### 如何判断结果

- 每个点先对逐帧欧氏距离取平均，再对九点等权平均，阈值为 0.30 米。均值偏差和 P95 同时输出。缺点、无帧号或样本不足返回 2，误差超限返回 1，通过返回 0。默认每点至少 20 帧，`--min-samples` 可调整。多人帧不参与定位评测。
- `results.frames.csv` 和 `hub_results.frames.csv` 包含空帧。同名目标 CSV 仍只记录有效坐标。正式评测请将同一轮单机的两份 CSV 一起保留，以便统计各点有效帧比例。再次运行会先将旧输出和摘要复制到输出目录的 `runs/` 子目录。
- 单机看 `run_summary.json`，中心站正常停止后看 `hub_summary.json` 中的 `diagnostics`。raw 是模型经过类别、置信度和 NMS 筛选后的框数。drop 系列累计框数，status 各值累计帧数。单帧多个原因并存时以各列计数为准。

| 逐帧 status | 下一步 |
|---|---|
| no_detection | 确认画面中有人、光照正常、模型类别和置信度合适 |
| too_short | 核对实际分辨率和 min-box-h，检查远处目标框高度 |
| outside_region | 对照画面多边形和脚底位置，检查机位、裁剪及标定文件 |
| projection_failed | 检查单应矩阵，重选非共线控制点 |
| ok | 至少一条有效记录，核对目标 CSV |
| unknown | 旧节点未上报统计，更新节点后复测 |

运行 `python -m unittest discover -s tests -v` 做离线回归。模拟检测框只验证数据处理，现场召回率需单独测量。

## 6. 常见坑

1. **单应矩阵方向搞反**：`calib.py` 用 `getPerspectiveTransform(像素, 世界)`，所以 `H` 直接正乘就是米。文档写的 `H⁻¹` 是反方向的等价写法，两种都对，混用必错。
2. **帧率别开着显示测**：`cv2.waitKey(1)` 每帧阻塞，1080P 下显示本身就是瓶颈。`--no-show` 出来的数才是真实处理帧率，`run_summary.json` 里两个数都记了。
3. **`MIN_BOX_H = 40` 是 1080P 基准值**：程序按当前帧高自动缩放（720P 约 27、480P 约 18），无需手工改。经验做法：站到最远有效距离，看框高多少，取那个值的 80%，再按 `基准值 = 框高 × 1080 / 实际帧高` 反推。
4. **首次推理含 CUDA 初始化**：`main.py` 有 `--warmup 3`，默认把前 3 帧排除在帧率统计外，别手动删。
5. **标定分辨率和运行分辨率不一致**：`Locator.match_frame_size()` 会自动等比缩放像素坐标并打 `[warn]`；但如果长宽比不同（比如 16:9 标定、4:3 运行），程序会直接报错退出，必须恢复原分辨率或重新标定。

## 7. 单机跟踪与多机融合

`main.py` 是单机闭环；多设备走 `node.py` + `hub.py` 这一套，两者互不干扰，单机版照样能交。

```
设备端 node.py ──┐
设备端 node.py ──┼─ TCP(JSON Lines) ─→ 中心站 hub.py ─→ CSV + 俯视图
设备端 node.py ──┘
```

- `protocol.py`：传输层的接口定义（消息格式、时间窗、坐标系指纹）
- `node.py`：设备端，只做感知，把 `(dev, seq, t, objs[])` 发出去
- `hub.py`：中心站，收包 → 按时间窗归组 → 落 CSV → 可选俯视图回显
- `common_ground.json`：公共地面控制点，**多设备必须用同一份**

### 两个前提，不解决整套系统就是废的

**① 所有相机必须映射到同一个世界坐标系。** 每台相机点的是**同一组**公共控制点：

```bash
# 两台设备各自点自己画面里的四个角，但世界坐标都取自 common_ground.json
python calib.py --source 0 --shared common_ground.json --out calib_A.json
python calib.py --source 1 --shared common_ground.json --out calib_B.json
```

标定文件里会写入 `world_hash`（按角点输入顺序对四个世界点取的指纹，不排序；角点顺序不同或对应反了，指纹都会不同）。设备上线时把指纹报给中心站，
**指纹不一致中心站直接报 `[ERROR] 坐标系不一致`**——这比事后看融合误差靠谱得多。

**② 时间同步。** 每帧带 epoch 时间戳（`time.time()`），跨机用 NTP 校时（Windows 的 w32time 即可），
原始 CSV 仍按 100 ms 归组，融合单独使用采集时间，默认要求帧间差不超过 80 ms。

### 运行

```bash
# 终端 1：中心站
python hub.py --port 9000 --view

# 终端 2：设备 A（--thumb 让前端能分屏看画面）
python node.py --dev cam-A --hub 192.168.1.10:9000 --source 0 --calib calib_A.json --thumb

# 终端 3：设备 B
python node.py --dev cam-B --hub 192.168.1.10:9000 --source 1 --calib calib_B.json --thumb
```

没有两台设备时用假设备验证中心站链路：

```bash
python tools/fake_node.py --dev cam-A --x0 1.0 --y0 1.0 --vx 0.06
python tools/fake_node.py --dev cam-B --x0 1.15 --y0 1.05 --vx 0.06
```

### 本机跟踪与多机融合

- 检测与定位。原始测量始终写在 x、y 列。track_id 是独立设备内的持续编号，fx、fy 是卡尔曼滤波值。obj_idx 仍只代表本帧排序。图像中显示轨迹线和滤波坐标，原始落脚点用红点标记；框、轨迹线、落脚点与网页色点统一按轨迹配色，8 种颜色只分给当前活跃轨迹，轨迹过期后释放，避免多人撞色。
- 跟踪。tracking.py 在地面坐标上实现 ByteTrack 式两阶段匹配，先按预测距离一对一分配高分框，再用低分框更新未匹配轨迹。低分框不创建新轨迹，不写入实测表。速度模型采用平面匀速假设，默认保留失联轨迹 0.85 秒。
- 多机。每路用不同设备名，分别标定同一组物理角点，并校准系统时钟。中心站最多融合 `config.MAX_VIEWS` 路（默认 4，原实现固定 2 路）。缺少标定、指纹不符、世界点顺序不同或注册路数超限时，暂停融合，原始记录继续保存。设备断开后中心站自动注销该设备，节点重连会自动重新注册；如需清理现场状态可重启中心站。节点 hello 消息现在携带单应矩阵 `H`、标定图像尺寸与脚部像素噪声参数，供多视角融合使用；旧节点不带 `H` 时两路仍按旧的置信度标量加权工作。
- 时间与空间。fusion.py 默认等待 160 ms 以容纳乱序，在 80 ms 内为每路设备各取最早一帧（每设备最多一帧）并按速度回推至最早帧时刻。单应矩阵 `H` 可用时，multiview.py 把像素落脚点误差经雅可比传播为地面 2×2 协方差，按欧氏门限 0.50 m + 马氏距离门限（卡方 99.9%）做匈牙利一对一关联，再用信息滤波（逆协方差加权最小二乘）融合三路及以上观测，并输出 `sigma_m` 估计。未配对的单路观测直接保留。已处理时刻之前的迟到帧只进入原始表。
- 结果。hub_results.csv 保存原始观测和本地轨迹，hub_results.fused.csv 保存全局轨迹，新增 `sigma_m`（融合位置 1σ 主轴，米）与 `n_views`（参与融合的视角数）。dual 表示两路融合，multi 表示三路及以上融合，single 表示单路观测，predicted 表示各路均未观测到该目标且仍有后续帧时的短时预测（最多 0.35 秒）。sources 依次记录设备名、帧号、局部轨迹号、帧内序号和采集时间。不同运行之间 ID 不可比较。
- 参数与验证。距离、时长、噪声参数、`MAX_VIEWS`、像素/标定噪声与马氏门限在 config.py。用 `python tools/benchmark_tracking.py --seed 2026` 复现独立噪声与遮挡模拟。模拟结果不代表现场精度。若拥挤交叉、脚部截断、系统时钟偏移或标定有偏差，可能换号、重计或误合并。

### 脚部关键点定位（可选）

默认 `--foot-mode auto`：项目根目录存在 `yolov8n-pose.pt` 时启用 YOLOv8-pose 脚部关键点，否则自动回退到检测框底边中点，不改变原有行为；`--foot-mode pose` 强制姿态模型（权重缺失直接报错），`--foot-mode box` 彻底关闭。`main.py` / `node.py` / `ui.py` 均支持 `--foot-mode` 与 `--pose-weights`。

```bash
# 把 yolov8n-pose.pt 放到项目根目录后
python main.py --source 0 --foot-mode auto
python node.py --dev cam-A --hub 192.168.1.10:9000 --source 0 --calib calib_cam-A.json --foot-mode auto
```

姿态模型输出 17 个 COCO 关键点，取左右脚踝（索引 15/16，置信度下限 `POSE_KP_CONF=0.25`）并结合检测框几何修正：剔除框上半部的异常伪关键点，迈步双脚纵向拉开时优先取下方触地支撑脚（避免与悬空脚取平均导致点漂在小腿上），并做脚踝到鞋底触地面的下移补偿；姿态人体框与检测框按 IoU 一对一匹配（`POSE_MATCH_IOU=0.50`），匹配失败或关键点不可见时回退框底中点。姿态模型可选，不提供权重时所有功能仍可运行。

为压低室内杂物/反光的假阳性，检测端还做了两项后处理：常规 IoU-NMS 之后按“小框与大框交集 / 小框面积 ≥ `NMS_CONTAIN_IOU=0.80`”再清一次嵌套重复框；开启姿态模型时，置信度低于 `POSE_VERIFY_CONF=0.65` 的检测框必须有姿态脚部关键点确认才保留（高置信框直接保留）。丢弃数量分别计入在线统计的 `drop_duplicate` 与 `drop_pose`，网页状态栏会显示。

### 三路及以上运行示例

```bash
python hub.py --port 9000 --view
python node.py --dev cam-A --hub 192.168.1.10:9000 --source 0 --calib calib_A.json --thumb
python node.py --dev cam-B --hub 192.168.1.10:9000 --source 1 --calib calib_B.json --thumb
python node.py --dev cam-C --hub 192.168.1.10:9000 --source 2 --calib calib_C.json --thumb
```

三路需满足：每台相机用同一组 `common_ground.json` 标定、`world_hash` 一致、系统时钟用 NTP 对齐；注册第 5 路（默认上限 4）时会进入“超过 4 路，仅保留原始记录”的暂停状态。

### 早期原始收包测试（不代表融合结果）

两台假设备各 60 帧，轨迹相距 0.15 m：

| 项 | 结果 |
|---|---|
| CSV 行数 | 120（A/B 各 60） |
| 时间窗 | 65 个，其中双设备窗 55 个、单设备窗 10 个（B 晚启动造成） |
| 同窗坐标差 | dx 0.09~0.15、dy 0.05，与设定的 0.15 一致 |
| 坐标系指纹不一致 | 正确触发 `[ERROR]` 并列出各设备 hash |
| 真实设备端 | 30 帧发往中心站，50.6 FPS |

### 图形化控制台（ui.py）

本地网页界面，用 FastAPI 起一个服务，浏览器打开 `http://127.0.0.1:8080`（端口被占用时自动顺延到下一个，以命令行打印的地址为准），在页面上点按钮启停进程、看本机画面和落脚点。A、B 两台机器各跑一份，B 机不需要装额外的界面程序。

```bash
# A 机（hub 机）：页面有「启动 hub」「启动 cam-A」按钮
python ui.py --role hub --calib calib_cam-A.json

# B 机（设备机）：页面有 hub 地址输入框 +「启动 cam-B」按钮
# B 机连的是 A 机局域网 IP:9000，不是 127.0.0.1
python ui.py --dev cam-B --hub 192.168.1.10:9000 --calib calib_cam-B.json
```

- 页面布局：顶部状态徽章、按钮区、本机摄像头画面（叠加检测框与落脚点）、右侧人数 / 帧率 / 位置点列表 / 错误提示
- A 机页面下方另有「中心站汇总」：俯视图（`/stream/hub`，复用 `Hub.draw()`）+ 各路设备画面（`/stream/device/<dev>`，来自 hub 收到的缩略图），状态从 `/api/hub/state` 取
- 画面通过 MJPEG 流（`/stream`）推给浏览器；状态每 600ms 轮询 `/api/status`
- A 机「启动 hub」在 ui.py 进程内创建 Hub 对象并起 `server_thread`（不弹 `--view` 窗口），停止时写 `hub_summary.json`，关闭 ui.py 时一并停掉
- B 机先探测 hub 端口再启动，连不上会直接提示，不会干等
- 页面有「场地标定」与「全画面定位」按钮：「全画面定位」可在运行中免重启实时切换是否仅保留标定框内目标；「场地标定」会青色虚线回显当前已存 `P1~P4` 角点，支持在线更新 `common_ground.json` 场地真实长宽，并引导各相机按地面**同一物理角点顺序 `P1 → P2 → P3 → P4`** 点选，保存后生成/覆盖 `calib_<dev>.json`；重新标定后需重启设备生效
- 中心站汇总卡片头显示各设备 world_hash 是否一致（一致为绿色「坐标系一致」，不一致标红「坐标系不一致」）
- 依赖 `fastapi==0.115.14`、`uvicorn==0.34.3`，两台机器都要装（已写入 requirements.txt）
- `--host 0.0.0.0` 可让局域网其他机器打开页面（默认只监听 127.0.0.1）；`--no-browser` 不自动弹浏览器
- 单机演示可不连中心站：`python ui.py --role device --dev cam-A --calib calib_cam-A.json --local`，本机画面与九点评测照常工作

### 网页九点评测

1. 启动中心站和本机设备，确认画面与标定区域正确。点击「九点评测」。每台机器采集自己的原始定位结果，不使用中心站转发或合并的坐标。
2. 按场地生成九个参考位置，或导入 UTF-8 CSV（表头 `point_id,X,Y`，点号 1–9，单位米）。按地面标记实测并校对，九点应互异，位于标定区域内。请避开四个标定角点。每点时长为 3–30 秒，默认 3 秒。低帧率时可在建实验前适当延长。
3. 勾选确认并创建实验。让一人站稳在高亮点位，点击「开始采样」。倒计时结束后系统停止记录并选中第一个未完成点。走动时不用点击。点选任意点可重采，取消或重采不足 20 个有效帧会保留先前合格样本。每点保留最近一次成功采样，多轮对照请新建实验。
4. 只有区域内恰有一条有效坐标的帧计入误差。空帧、多人帧也计入总帧数。每点至少 20 个有效帧，九点等权平均误差不超过 0.30 米为通过。完成前可查看单点统计与图表，缺点时不判通过。有效帧比例反映采样可用性，不能代替检测召回率。
5. 点击「导出实验包」。解压后 `points.csv` 是各点摘要，`summary.json` 包含配置和判定，`errors.svg`、`positions.svg` 为矢量图。其余三份 CSV 保存在一起可用以下命令复算。帧号在导出时按点号重新编号，逐帧日志中的 seq 为设备原始帧号，时间为采集时刻的 Unix 秒。

```bash
python metrics.py locate --csv 解压目录/results.csv --gt 解压目录/groundtruth.csv
```

双机对照请在 A 机网页内启动中心站，确认 A、B 两路都在上报，保持单人站点。九点采完后等待约 1 秒，点击「对比同帧双机结果」和「下载对比表」。使用设备名、原始帧号、时间和世界点指纹连接当前融合日志。每点至少 20 个共同帧才汇总三种方案，单路与预测行不参与。请同时报告各点匹配数量与有效率。对比 CSV 与实时监控中的「下载融合 CSV」需要在重启中心站前另存，实验 ZIP 只含本机数据。为保留末尾缓冲帧，可先停止节点和中心站，再下载本轮融合 CSV。

每点采样结束自动保存到项目的 `experiments/` 目录，仅保存数值记录和配置。刷新网页可继续当前实验。重启控制台后可通过「历史实验」下载旧记录，继续采集需要新建实验。更改标定后也需新建实验。

## 8. 应用场景与定位边界

先澄清一个容易误解的点：**6 m × 4 m 不是系统的应用边界，而是标定工装。**

`common_ground.json` 里那四个点只是给地面定义了一个局部坐标系，尺寸可以随便改
（10 m × 3 m 的走廊、20 m × 15 m 的大厅都行，四点也不必构成矩形）。它的作用只有两个：

1. 给每台相机提供 4 组「像素 ↔ 真实坐标」对应关系，解出单应矩阵；
2. 让多台相机填**同一组**世界坐标，输出才能直接比较和融合。

标定完成后胶带就可以撕掉，系统在整个视场覆盖的地面范围内都能输出坐标，
不是只有矩形里面才有效。这和投影仪调梯形校正、监控画警戒区是同一类操作：
**装一次、调一次，之后不再动。** 相机一移动就必须重标，这是硬约束。

### 8.1 这个系统到底解决什么问题

一句话：**把「画面里的人」变成「地面上的米制坐标」，交给上层业务使用。**

单相机时，米制坐标常常只是锦上添花（画个多边形判区域就够了）；只有多相机时，
共享坐标系才是必需品——两台相机要把同一个人认成同一个目标，唯一能对齐的公共语言就是地面坐标。
这也是本项目从单机扩展到双机的根本理由。

### 8.2 典型场景

| 场景 | 需要什么 | 为什么选视觉 |
|---|---|---|
| 养老院 / 病房 / 认知症照护 | 离床距离、卫生间滞留时长、跌倒后长时间不动 | 老人会摘掉手环、拒绝佩戴标签，UWB/蓝牙在这里失效；相机无需目标配合 |
| 仓储 / 工厂人车混行 | 人离叉车多远、是否进入危险区、区域滞留 | 距离和速度必须用米制，多边形判断不够；相机是现成的 |
| 商场 / 展馆 / 食堂客流 | 停留时长、动线、热力图、排队长度 | 覆盖大、成本低，对绝对精度要求不苛刻 |
| 教室 / 会议室 / 机房 | 占用率、人员分布、无人时关灯关空调 | 只需判区域，不需要米制坐标——这是「坐标非必需」的反例 |

本项目取的是其中**「区域安全 + 多机协同」**这一支：固定机位、单类别（person）、
地面平面假设、只传结果不传视频。最后一点在照护类场景里是实打实的优势——
设备端只发几十字节坐标，原始画面不出机器，隐私风险远低于传视频流的方案。

### 8.3 场景对参数的影响

- **视场**：单台笔记本相机在 3~5 m 距离上，1080P 下有效地面宽度约 4~6 m；覆盖更大场地要靠多机拼接。
- **精度**：标定点附近最好，远离标定点误差放大，这是单应的固有特性（见第 6 节第 5 条）。
- **遮挡**：单机固有，多机从不同角度覆盖正是价值所在。
- **时间同步**：多机场景下两台机器必须 NTP 对时，时钟差超过 100 ms 时间窗归组就会失效。

## 9. 文件清单

```
indoor-loc/
├── config.py            全局参数（阈值、分辨率、文件名都在这）
├── capture.py           M1 采集：摄像头 / 视频 / 图像序列统一入口
├── detector.py          M2 检测：YOLOv8n + 三条过滤
├── locate.py            M3 解算：落脚点 + 单应映射 + 有效区判定
├── output.py            M4 输出：画面叠加 + CSV
├── main.py              单机主循环，串起四个模块
├── calib.py             离线标定，生成 calibration.json（支持 --shared / --roi / 留出点验证）
├── metrics.py           离线评测（locate / recall / fps 三个子命令）
├── protocol.py          多设备：消息格式、时间窗、坐标系指纹
├── tracking.py          平面两阶段关联与卡尔曼滤波
├── pose.py              可选脚部关键点（YOLOv8-pose 脚踝）与框底回退
├── multiview.py         单应协方差传播、马氏门控与多视角信息滤波融合
├── fusion.py            多机配帧、融合和全局轨迹
├── diagnostics.py       逐帧日志和历史结果归档
├── node.py              多设备：设备端（只做感知，结果发中心站）
├── hub.py               多设备：中心站（时间窗归组 + CSV + 俯视图）
├── experiment.py        九点采样、进度与本机实验存档
├── experiment_export.py 误差图、位置图和压缩包导出
├── ui.py                图形化控制台（FastAPI 本地网页，A/B 机通用）
├── web/                 控制台前端（index.html / style.css / app.js / experiment.js）
├── common_ground.json   公共地面控制点（多设备必用）
├── groundtruth.example.csv   9 个控制点真值模板
├── yolov8n.pt           YOLOv8n 检测权重（需自行下载，仓库不含）
├── yolov8n-pose.pt      可选：YOLOv8-pose 脚部关键点权重（需自行下载，仓库不含）
├── requirements.txt     依赖版本清单
├── DEPLOY_TWO_LAPTOPS.md         最新双机部署步骤（以此文件为准）
├── tests/               离线回归测试（unittest，不依赖摄像头）
└── tools/
    ├── camera_calib.py       棋盘格相机内参/畸变标定，生成 camera.json（可选去畸变）
    ├── make_demo_video.py    合成测试视频，无摄像头时验证管道
    ├── check_dataset.py      数据集自检
    ├── benchmark_tracking.py  固定种子的单机、多机和遮挡模拟
    ├── fake_node.py          假设备端，验证中心站链路
    ├── doctor.py             上机前自检（依赖/显卡/摄像头/标定/网络）
    ├── analyze_multi.py      多设备数据体检（时间对齐/坐标一致性/标定几何）
    ├── check_known_point.py  已知点校验（标定精度 + 跨设备一致性）
    └── md_to_manual_docx.py  README / 部署文档转 Word 手册
```

无摄像头 / 无数据集时先验证管道能不能跑通：

```bash
python tools/make_demo_video.py --out demo.mp4 --frames 120
python calib.py --source demo.mp4 --points "230,662,0,0;1050,662,6,0;819,374,6,4;461,374,0,4"
python main.py --source demo.mp4 --no-show
```

合成视频里是几何方块不是真人，检测结果会是 0 人，这是正常的——它只验证采集、循环、CSV、统计这条管道。
