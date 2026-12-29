"""地面四点标定，离线跑一次，生成 calibration.json。

用法一（交互，推荐）：先抓一帧，在画面上依次点击四个地面角点，再输入它们的真实坐标
    python calib.py --source 0 --world "0,0;6,0;6,4;0,4"
    点击顺序必须和 --world 里的坐标顺序一致，建议按 左上 -> 右上 -> 右下 -> 左下 的顺时针走。

用法二（完全无交互，适合脚本和复现）
    python calib.py --points "320,980,0,0;1600,960,6,0;1750,420,6,4;180,430,0,4"

用法三（只校验已有标定文件）
    python calib.py --check

交互操作：鼠标左键点一个点；点了 4 个后按 Enter 计算；按 r 重来；按 q 放弃。
"""
import argparse
import json

import cv2
import numpy as np

import config
import protocol

MAX_DISPLAY_W = 1280  # 1080P 原图直接显示会超出屏幕，点击坐标要按比例换算回去


def solve(pixel_pts, world_pts):
    """求像素 -> 世界的单应矩阵，并做一次闭合校验。

    注意方向：src 传像素点、dst 传世界点，得到的 H 直接正乘就能把像素映射成米。
    """
    src = np.array(pixel_pts, dtype=np.float64).reshape(4, 2)
    dst = np.array(world_pts, dtype=np.float64).reshape(4, 2)
    H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    H_inv = np.linalg.inv(H)

    # 校验：把点击的像素点映射回世界，和输入的真值比
    errs = []
    for (u, v), (X, Y) in zip(src, dst):
        p = H.dot(np.array([u, v, 1.0]))
        px, py = p[0] / p[2], p[1] / p[2]
        errs.append(float(np.hypot(px - X, py - Y)))

    return {
        'H': H.tolist(),
        'H_inv': H_inv.tolist(),
        'corners_pixel': src.tolist(),
        'corners_world': dst.tolist(),
        'valid_polygon': src.tolist(),
        # 坐标系指纹：多设备时中心站靠它判断各相机是否映射到同一个地面坐标系
        'world_hash': protocol.world_hash(dst.tolist()),
        'check_error_m': errs,
        'check_mean_error_m': float(np.mean(errs)),
    }


def save(calib, path, image_size):
    calib['image_size'] = list(image_size)
    calib['note'] = 'H maps pixel -> world (meters); world = H @ [u, v, 1], then divide by 3rd component'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)
    print('[save] %s' % path)
    print('[check] mean reprojection error = %.4f m  (per point: %s)'
          % (calib['check_mean_error_m'],
             ', '.join('%.4f' % e for e in calib['check_error_m'])))


def parse_points(text):
    """'u,v,X,Y;u,v,X,Y;...' -> (pixel_pts, world_pts)"""
    pixel_pts, world_pts = [], []
    for item in text.split(';'):
        item = item.strip()
        if not item:
            continue
        u, v, X, Y = [float(x) for x in item.replace(' ', '').split(',')]
        pixel_pts.append((u, v))
        world_pts.append((X, Y))
    if len(pixel_pts) != 4:
        raise ValueError('需要正好 4 个点，实际 %d 个' % len(pixel_pts))
    return pixel_pts, world_pts


def grab_frame(source, width, height):
    from capture import FrameSource
    src = FrameSource(source, width, height)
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
        p = H.dot(np.array([u, v, 1.0]))
        ex, ey = p[0] / p[2] - X, p[1] / p[2] - Y
        print('  P%d pixel(%7.1f,%7.1f) -> world(%6.2f,%6.2f)  err=%.4f m'
              % (i, u, v, X + ex, Y + ey, float(np.hypot(ex, ey))))
    print('[check] mean = %.4f m' % c.get('check_mean_error_m', float('nan')))
    print('[check] valid_polygon = %s' % c['valid_polygon'])
    print('[check] world_hash = %s' % c.get('world_hash', 'MISSING（多设备时请重标）'))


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
    p.add_argument('--out', default=config.CALIB_FILE)
    p.add_argument('--world', default=None, help='交互模式下四个点的真实坐标: "0,0;6,0;6,4;0,4"')
    p.add_argument('--shared', default=None,
                   help='公共控制点文件（多设备必用），例如 common_ground.json；用它保证所有相机同一坐标系')
    p.add_argument('--points', default=None, help='无交互模式: "u,v,X,Y;..." 四组')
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
        pixel_pts, world_pts = parse_points(args.points)
        if shared_world:
            world_pts = shared_world      # 以公共控制点为准，避免手抄出错
        # 无交互模式也要知道图像尺寸，从 --source 抓一帧
        frame = grab_frame(args.source, args.width, args.height)
        calib = solve(pixel_pts, world_pts)
        save(calib, args.out, (frame.shape[1], frame.shape[0]))
        return

    frame = grab_frame(args.source, args.width, args.height)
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

    calib = solve(pixel_pts, world_pts)
    save(calib, args.out, (frame.shape[1], frame.shape[0]))


if __name__ == '__main__':
    main()
