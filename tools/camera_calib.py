"""棋盘格相机内参/畸变标定，生成 camera.json。

用法：
    # 实时摄像头：举着棋盘格在画面中不同位置/角度停留，采集足够视角后自动结束
    python tools/camera_calib.py --source 0 --pattern 9x6 --square 0.025

    # 视频或图片序列（每帧/每张都要能看到完整棋盘格）
    python tools/camera_calib.py --source chessboard.mp4 --pattern 9x6 --square 0.025
    python tools/camera_calib.py --source chess_imgs/ --pattern 9x6 --square 0.025

输出 camera.json，供 capture.FrameSource、main.py、node.py、ui.py、calib.py
通过 --camera 自动加载（默认就是项目根目录的 camera.json）。标定后像素坐标已去畸变，
需要重新运行 calib.py / 网页标定地面单应矩阵。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from capture import FrameSource


def parse_pattern(text):
    try:
        cols, rows = text.lower().replace('*', 'x').split('x')
        cols, rows = int(cols), int(rows)
    except Exception:
        raise ValueError('棋盘格格式应为 列x行，例如 9x6')
    if cols < 2 or rows < 2:
        raise ValueError('棋盘格行列数至少为 2')
    return cols, rows


def find_corners(gray, pattern):
    """优先用 SB 检测器；旧版 OpenCV 回退到经典检测 + 亚像素细化。"""
    if hasattr(cv2, 'findChessboardCornersSB'):
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
        if found:
            return True, corners.astype(np.float32)
    found, corners = cv2.findChessboardCorners(gray, pattern)
    if not found:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description='棋盘格相机内参/畸变标定')
    p.add_argument('--source', default=str(config.CAM_INDEX), help='摄像头序号 / 视频 / 图片目录')
    p.add_argument('--pattern', default='9x6', help='棋盘格内角点数：列x行，默认 9x6')
    p.add_argument('--square', type=float, default=0.025, help='棋盘格方格边长（米），默认 0.025')
    p.add_argument('--width', type=int, default=config.CAM_WIDTH)
    p.add_argument('--height', type=int, default=config.CAM_HEIGHT)
    p.add_argument('--out', default=config.CAMERA_FILE, help='输出文件，默认 camera.json')
    p.add_argument('--views', type=int, default=20, help='采到多少个有效视角后自动结束')
    p.add_argument('--max-frames', type=int, default=600, help='最多读取多少帧，0 表示不限')
    p.add_argument('--min-views', type=int, default=6, help='最少有效视角数')
    args = p.parse_args()

    cols, rows = parse_pattern(args.pattern)
    pattern = (cols, rows)

    try:
        src = FrameSource(args.source, args.width, args.height, camera_file=None)
    except Exception as exc:
        print('[ERROR] 打不开视频源 %s: %s' % (args.source, exc))
        return 2

    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(args.square)
    obj_points, img_points, view_names = [], [], []
    image_size = None
    n_frame = 0
    print('[init] source=%s kind=%s pattern=%dx%d square=%.4fm'
          % (args.source, src.kind, cols, rows, args.square))
    try:
        while True:
            ok, frame = src.read()
            if not ok:
                break
            n_frame += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = find_corners(gray, pattern)
            if found:
                obj_points.append(objp.copy())
                img_points.append(corners.reshape(-1, 1, 2))
                view_names.append(n_frame)
                image_size = (gray.shape[1], gray.shape[0])
                print('[view] %d: 已采集 %d/%d' % (n_frame, len(obj_points), args.views))
                if len(obj_points) >= args.views:
                    break
            if args.max_frames and n_frame >= args.max_frames:
                break
    finally:
        src.release()

    if len(obj_points) < max(3, args.min_views):
        print('[ERROR] 有效视角只有 %d 个（至少需要 %d 个）；'
              '请保证棋盘格完整出现在画面中、光照均匀、多角度多位置移动'
              % (len(obj_points), max(3, args.min_views)))
        return 1

    w, h = image_size
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None)
    per_view = []
    for op, ip, rv, tv in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        diff = proj.reshape(-1, 2) - ip.reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))))

    result = {
        'camera_matrix': K.tolist(),
        'dist_coeffs': dist.ravel().tolist(),
        'image_size': [int(w), int(h)],
        'rms_px': float(rms),
        'mean_view_rms_px': float(np.mean(per_view)),
        'max_view_rms_px': float(np.max(per_view)),
        'per_view_rms_px': per_view,
        'view_frames': view_names,
        'n_views': len(obj_points),
        'pattern': [cols, rows],
        'square_m': float(args.square),
        'note': 'camera_matrix/dist_coeffs from OpenCV calibrateCamera; undistort is applied in capture.FrameSource',
    }
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print('[save] %s  views=%d  rms=%.3f px  max_view_rms=%.3f px'
          % (args.out, len(obj_points), rms, float(np.max(per_view))))
    print('[next] 重新运行 calib.py / 网页标定地面四点，使地面单应矩阵基于去畸变后的像素坐标')
    return 0


if __name__ == '__main__':
    sys.exit(main())
