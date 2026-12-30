"""地面四点标定，离线跑一次，生成 calibration.json。

用法一（交互，推荐）：先抓一帧，在画面上依次点击四个地面角点，再输入它们的真实坐标
    python calib.py --source 0 --world "0,0;6,0;6,4;0,4"
    点击顺序必须和 --world 里的坐标顺序一致，建议按 左上 -> 右上 -> 右下 -> 左下 的顺时针走。

用法二（完全无交互，适合脚本和复现）
    python calib.py --points "320,980,0,0;1600,960,6,0;1750,420,6,4;180,430,0,4"

    支持超过 4 个点：前 4 个求单应矩阵，其余点作为留出点（不参与拟合）验证真实定位误差：
    python calib.py --points "320,980,0,0;1600,960,6,0;1750,420,6,4;180,430,0,4;960,600,3,2"

    有效区域默认等于标定四角，可单独指定：
    python calib.py --points "..." --roi full                 # 整幅画面
    python calib.py --points "..." --roi "300,400;1700,400;1800,1000;200,1000"

用法三（只校验已有标定文件）
    python calib.py --check

注意：四点解单应时训练角点残差恒近零，不能代表实际定位精度；请用留出点或九点实验评估。
交互操作：鼠标左键点一个点；点了 4 个后按 Enter 计算；按 r 重来；按 q 放弃。
"""
import argparse
import json

import cv2
import numpy as np

import config
import protocol

MAX_DISPLAY_W = 1280  # 1080P 原图直接显示会超出屏幕，点击坐标要按比例换算回去
IN_SAMPLE_NOTE = '四点内样本残差由求解方程决定、恒近零，仅用于校验方向，不代表定位精度；请用留出点或九点实验评估'


def _polygon_area(pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _check_convex_quad(pts, label):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError('%s需要 4 个有限坐标点' % label)
    area = _polygon_area(pts)
    if area < 1e-6:
        raise ValueError('%s四点退化（面积约为 0），请重新选点' % label)
    crosses = []
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        crosses.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    crosses = np.asarray(crosses, dtype=np.float64)
    eps = 1e-9 * max(1.0, area)
    if not (np.all(crosses > eps) or np.all(crosses < -eps)):
        raise ValueError('%s四点顺序错误、共线或构成凹/自交四边形，请按顺时针或逆时针依次点选' % label)


def _project(H, u, v):
    p = H.dot(np.array([u, v, 1.0], dtype=np.float64))
    if not np.isfinite(p).all() or abs(p[2]) < 1e-12:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])


def solve(pixel_pts, world_pts, holdout=None, roi_polygon=None, roi_source=None):
    """求像素 -> 世界的单应矩阵。

    pixel_pts / world_pts 必须各 4 个点并构成凸四边形。
    holdout: 可选的留出点 [(u, v, X, Y), ...]，不参与拟合，仅用于统计真实映射误差。
    roi_polygon: 可选的有效区域多边形（像素坐标）；缺省时沿用标定四角（兼容旧行为）。
    """
    src = np.asarray(pixel_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(world_pts, dtype=np.float64).reshape(-1, 2)
    _check_convex_quad(src, '像素')
    _check_convex_quad(dst, '世界')

    H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    if not np.isfinite(H).all():
        raise ValueError('单应矩阵求解失败，请检查点位')
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        raise ValueError('单应矩阵不可逆，请检查点位')

    # 校验：把点击的像素点映射回世界，和输入的真值比（四点内样本残差恒近零）
    errs = []
    for (u, v), (X, Y) in zip(src, dst):
        pred = _project(H, u, v)
        if pred is None:
            raise ValueError('标定角点投影失败: (%.1f, %.1f)' % (u, v))
        errs.append(float(np.hypot(pred[0] - X, pred[1] - Y)))

    holdout_rows, holdout_errors = [], []
    for item in holdout or []:
        if len(item) != 4:
            raise ValueError('留出点需要 4 个数值: u,v,X,Y')
        u, v, X, Y = [float(t) for t in item]
        pred = _project(H, u, v)
        if pred is None:
            raise ValueError('留出点投影失败: (%.1f, %.1f)' % (u, v))
        err = float(np.hypot(pred[0] - X, pred[1] - Y))
        holdout_errors.append(err)
        holdout_rows.append(dict(u=u, v=v, x=X, y=Y,
                                 pred_x=pred[0], pred_y=pred[1], error_m=err))

    if roi_polygon is None:
        roi = src.copy()
        roi_source = roi_source or 'calib'
    else:
        roi = np.asarray(roi_polygon, dtype=np.float64).reshape(-1, 2)
        if roi.shape[0] < 3 or not np.isfinite(roi).all():
            raise ValueError('有效区域至少需要 3 个有限点')
        if _polygon_area(roi) < 1e-6:
            raise ValueError('有效区域面积过小')
        roi_source = roi_source or 'custom'

    return {
        'H': H.tolist(),
        'H_inv': H_inv.tolist(),
        'corners_pixel': src.tolist(),
        'corners_world': dst.tolist(),
        'valid_polygon': roi.tolist(),
        'roi_source': roi_source,
        # 坐标系指纹：多设备时中心站靠它判断各相机是否映射到同一个地面坐标系
        'world_hash': protocol.world_hash(dst.tolist()),
        'check_error_m': errs,
        'check_mean_error_m': float(np.mean(errs)),
        'check_note': IN_SAMPLE_NOTE,
        'holdout_points': holdout_rows,
        'holdout_error_m': holdout_errors,
        'holdout_mean_error_m': float(np.mean(holdout_errors)) if holdout_errors else None,
        'holdout_max_error_m': float(np.max(holdout_errors)) if holdout_errors else None,
    }


def save(calib, path, image_size):
    calib['image_size'] = list(image_size)
    calib['note'] = 'H maps pixel -> world (meters); world = H @ [u, v, 1], then divide by 3rd component'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)
    print('[save] %s' % path)
    print('[check] 四点内样本残差 mean = %.4f m（%s）'
          % (calib['check_mean_error_m'], IN_SAMPLE_NOTE))
    if calib.get('holdout_error_m'):
        print('[check] 留出点 mean = %.4f m, max = %.4f m (n=%d)'
              % (calib['holdout_mean_error_m'], calib['holdout_max_error_m'],
                 len(calib['holdout_error_m'])))
    else:
        print('[check] 未提供留出点：建议用 --points 追加 1~2 个未参与拟合的点，或用九点实验评估精度')
    print('[check] 有效区域来源 = %s' % calib.get('roi_source', 'calib'))


def parse_observations(text):
    """'u,v,X,Y;...' -> [(u, v, X, Y), ...]，至少 4 组。"""
    obs = []
    for item in text.split(';'):
        item = item.strip()
        if not item:
            continue
        vals = [float(x) for x in item.replace(' ', '').split(',')]
        if len(vals) != 4:
            raise ValueError('每个点需要 4 个数值 u,v,X,Y: %s' % item)
        obs.append(tuple(vals))
    if len(obs) < 4:
        raise ValueError('至少需要 4 个点，实际 %d 个' % len(obs))
    return obs


def parse_points(text):
    """兼容旧接口：只取前 4 个点返回 (pixel_pts, world_pts)。"""
    obs = parse_observations(text)
    return [(o[0], o[1]) for o in obs[:4]], [(o[2], o[3]) for o in obs[:4]]


def build_roi(text, width, height):
    """解析 --roi：None / 'full' / 'x,y;x,y;...'。返回 (polygon | None, source | None)。"""
    if not text:
        return None, None
    text = text.strip()
    if text.lower() in ('full', 'frame', 'all'):
        return [[0.0, 0.0], [float(width), 0.0],
                [float(width), float(height)], [0.0, float(height)]], 'full'
    pts = []
    for item in text.split(';'):
        item = item.strip()
        if not item:
            continue
        xy = [float(v) for v in item.replace(' ', '').split(',')]
        if len(xy) != 2:
            raise ValueError('有效区域每个点需要 x,y: %s' % item)
        pts.append(xy)
    if len(pts) < 3:
        raise ValueError('有效区域至少需要 3 个点')
    if _polygon_area(pts) < 1e-6:
        raise ValueError('有效区域面积过小')
    return pts, 'custom'


def grab_frame(source, width, height, camera_file=None):
    from capture import FrameSource
    src = FrameSource(source, width, height,
                      camera_file=config.CAMERA_FILE if camera_file is None else camera_file)
    frame = None
    for _ in range(5):  # 摄像头前几帧常偏暗，多读几次
        ok, f = src.read()
        if ok:
            frame = f
    src.release()
    if frame is None:
        raise RuntimeError('取不到画面')
    return frame


def click_points(frame):
    """在画面上点四个点，返回原图坐标系下的像素点。"""
    h, w = frame.shape[:2]
    scale = min(1.0, MAX_DISPLAY_W / float(w))
    disp = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame.copy()
    pts_disp = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts_disp) < 4:
            pts_disp.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and pts_disp:
            pts_disp.pop()

    win = 'calib: click 4 ground points (L=add R=undo, Enter=solve, r=reset, q=quit)'
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        canvas = disp.copy()
        for i, (x, y) in enumerate(pts_disp):
            cv2.circle(canvas, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(canvas, str(i + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2, cv2.LINE_AA)
        if len(pts_disp) > 1:
            cv2.polylines(canvas, [np.array(pts_disp, dtype=np.int32)], False, (0, 255, 255), 1)
        cv2.putText(canvas, 'clicked %d/4' % len(pts_disp), (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            cv2.destroyWindow(win)
            raise SystemExit('已取消')
        if key == ord('r'):
            pts_disp = []
        if key in (13, 10) and len(pts_disp) == 4:
            break

    cv2.destroyWindow(win)
    inv = 1.0 / scale
    return [(x * inv, y * inv) for (x, y) in pts_disp]


def check(calib_path):
    with open(calib_path, 'r', encoding='utf-8') as f:
        c = json.load(f)
    H = np.array(c['H'], dtype=np.float64)
    print('[check] image_size = %s' % c.get('image_size'))
    for i, ((u, v), (X, Y)) in enumerate(zip(c['corners_pixel'], c['corners_world']), 1):
        pred = _project(H, u, v)
        if pred is None:
            print('  P%d 投影失败' % i)
            continue
        ex, ey = pred[0] - X, pred[1] - Y
        print('  P%d pixel(%7.1f,%7.1f) -> world(%6.2f,%6.2f)  err=%.4f m'
              % (i, u, v, pred[0], pred[1], float(np.hypot(ex, ey))))
    print('[check] 四点内样本残差 mean = %.4f m（%s）'
          % (c.get('check_mean_error_m', float('nan')), IN_SAMPLE_NOTE))
    if c.get('holdout_error_m'):
        print('[check] 留出点 mean = %.4f m, max = %.4f m (n=%d)'
              % (c['holdout_mean_error_m'], c['holdout_max_error_m'], len(c['holdout_error_m'])))
        for i, row in enumerate(c['holdout_points'], 1):
            print('  H%d pixel(%7.1f,%7.1f) -> world(%6.2f,%6.2f) pred(%6.2f,%6.2f) err=%.4f m'
                  % (i, row['u'], row['v'], row['x'], row['y'],
                     row['pred_x'], row['pred_y'], row['error_m']))
    else:
        print('[check] 无留出点验证数据')
    print('[check] valid_polygon (roi=%s) = %s' % (c.get('roi_source', 'calib'), c['valid_polygon']))
    print('[check] world_hash = %s' % (c.get('world_hash', 'MISSING（多设备时请重标）')))


def parse_world(text):
    pts = []
    for item in text.split(';'):
        item = item.strip()
        if item:
            X, Y = [float(x) for x in item.replace(' ', '').split(',')]
            pts.append((X, Y))
    if len(pts) != 4:
        raise ValueError('--world 需要 4 组坐标')
    return pts


def main():
    p = argparse.ArgumentParser(description='地面四点标定')
    p.add_argument('--source', default=str(config.CAM_INDEX), help='摄像头序号 / 图片 / 视频')
    p.add_argument('--width', type=int, default=config.CAM_WIDTH)
    p.add_argument('--height', type=int, default=config.CAM_HEIGHT)
    p.add_argument('--camera', default=config.CAMERA_FILE,
                   help='相机内参/畸变文件（默认 camera.json；none 表示不启用去畸变）')
    p.add_argument('--out', default=config.CALIB_FILE)
    p.add_argument('--world', default=None, help='交互模式下四个点的真实坐标: "0,0;6,0;6,4;0,4"')
    p.add_argument('--shared', default=None,
                   help='公共控制点文件（多设备必用），例如 common_ground.json；用它保证所有相机同一坐标系')
    p.add_argument('--points', default=None,
                   help='无交互模式: "u,v,X,Y;..."，前 4 组拟合，其余作为留出验证点')
    p.add_argument('--roi', default=None,
                   help='有效区域：full 表示整幅画面；或 "x,y;x,y;..." 像素多边形；缺省沿用标定四角')
    p.add_argument('--check', action='store_true', help='只校验已有标定文件')
    args = p.parse_args()

    if args.check:
        check(args.out)
        return

    shared_world = None
    if args.shared:
        with open(args.shared, 'r', encoding='utf-8') as f:
            shared_world = [(float(x), float(y)) for x, y in json.load(f)['points']]
        if len(shared_world) != 4:
            raise SystemExit('公共控制点文件需要 4 个点')
        print('[info] 使用公共控制点 %s，world_hash=%s'
              % (args.shared, protocol.world_hash(shared_world)))

    if args.points:
        obs = parse_observations(args.points)
        pixel_pts = [(o[0], o[1]) for o in obs[:4]]
        world_pts = [(o[2], o[3]) for o in obs[:4]]
        holdout = obs[4:]
        if shared_world:
            world_pts = shared_world      # 以公共控制点为准，避免手抄出错
            if holdout:
                print('[info] --shared 只覆盖前 4 个世界坐标；留出点仍使用 --points 中给出的坐标')
        # 无交互模式也要知道图像尺寸，从 --source 抓一帧
        frame = grab_frame(args.source, args.width, args.height, args.camera)
        roi_poly, roi_source = build_roi(args.roi, frame.shape[1], frame.shape[0])
        calib = solve(pixel_pts, world_pts, holdout=holdout,
                      roi_polygon=roi_poly, roi_source=roi_source)
        save(calib, args.out, (frame.shape[1], frame.shape[0]))
        return

    frame = grab_frame(args.source, args.width, args.height, args.camera)
    print('[info] 画面尺寸 %dx%d，请在窗口里依次点击 4 个地面角点' % (frame.shape[1], frame.shape[0]))
    pixel_pts = click_points(frame)

    if shared_world:
        world_pts = shared_world
    elif args.world:
        world_pts = parse_world(args.world)
    else:
        print('[input] 按点击顺序输入四个点的真实坐标（米），格式 X,Y')
        world_pts = []
        for i, (u, v) in enumerate(pixel_pts, 1):
            while True:
                raw = input('  P%d 像素(%.1f, %.1f) 真实坐标 X,Y = ' % (i, u, v))
                try:
                    X, Y = [float(x) for x in raw.replace(' ', '').split(',')]
                    world_pts.append((X, Y))
                    break
                except ValueError:
                    print('  格式不对，示例: 3.5,2.0')

    roi_poly, roi_source = build_roi(args.roi, frame.shape[1], frame.shape[0])
    calib = solve(pixel_pts, world_pts, roi_polygon=roi_poly, roi_source=roi_source)
    save(calib, args.out, (frame.shape[1], frame.shape[0]))


if __name__ == '__main__':
    main()
