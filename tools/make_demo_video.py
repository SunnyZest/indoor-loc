"""生成一段合成测试视频，用于在没有摄像头、也没有数据集时验证程序能否跑通。

画面里画的是几何方块，不是真人，YOLO 不会把它们当成 person。
所以这个脚本只验证"采集-循环-CSV-统计"这条管道，验证不了检测效果。
检测效果请用真实摄像头或 datasets 里的序列。

    python tools/make_demo_video.py --out demo.mp4 --frames 240
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='demo.mp4')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--frames', type=int, default=240)
    p.add_argument('--fps', type=int, default=30)
    args = p.parse_args()

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(args.out, fourcc, args.fps, (args.width, args.height))
    if not writer.isOpened():
        raise SystemExit('打不开视频写入器: %s' % args.out)

    w, h = args.width, args.height
    # 地面四边形，模拟标定四点（近大远小）
    ground = np.array([[int(w * 0.18), int(h * 0.92)],
                       [int(w * 0.82), int(h * 0.92)],
                       [int(w * 0.64), int(h * 0.52)],
                       [int(w * 0.36), int(h * 0.52)]], dtype=np.int32)

    for i in range(args.frames):
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        cv2.polylines(frame, [ground], True, (0, 200, 255), 2)
        for k in range(3):
            phase = i / float(args.frames) * 2 * math.pi + k * 2.1
            depth = 0.35 + 0.2 * k
            cx = int(w * (0.5 + 0.22 * math.sin(phase)))
            foot_y = int(h * (0.92 - depth * 0.5 + 0.03 * math.sin(phase * 2)))
            bw = int(w * (0.09 + 0.04 * (1 - depth)))
            bh = int(bw * 3.0)
            x1, y1 = cx - bw // 2, foot_y - bh
            cv2.rectangle(frame, (x1, y1), (x1 + bw, foot_y), (90, 160, 90), -1)
            cv2.circle(frame, (cx, foot_y), 4, (0, 0, 255), -1)
        cv2.putText(frame, 'synthetic frame %d' % (i + 1), (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2, cv2.LINE_AA)
        writer.write(frame)

    writer.release()
    print('[ok] %s  %dx%d  %d frames' % (args.out, w, h, args.frames))


if __name__ == '__main__':
    main()
