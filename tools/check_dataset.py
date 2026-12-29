"""数据集自检：确认一个 MOT 格式的序列目录能不能直接喂给 metrics.py recall。

    python tools/check_dataset.py --seq D:/datasets/MOT17-04

检查三件事：img1/ 里有没有图、gt/gt.txt 格式对不对、图与标注的帧号是否对得上。
"""
import argparse
import glob
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seq', required=True, help='序列目录，需含 img1/ 与 gt/gt.txt')
    args = p.parse_args()

    seq = args.seq
    img_dir = os.path.join(seq, 'img1')
    gt_path = os.path.join(seq, 'gt', 'gt.txt')

    imgs = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    print('[1] 图像目录 %s -> %d 张' % (img_dir, len(imgs)))
    if not imgs:
        print('    FAIL: img1/ 里没有 jpg。MOT17 解压后结构应为 <seq>/img1/000001.jpg')
        return
    first = cv2.imread(imgs[0])
    print('    首帧尺寸 = %dx%d' % (first.shape[1], first.shape[0]))

    if not os.path.exists(gt_path):
        print('[2] FAIL: 找不到 %s，算不了召回率' % gt_path)
        return

    n_line = n_person = 0
    frames = set()
    cls_counter = {}
    with open(gt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 7:
                continue
            n_line += 1
            frames.add(int(float(parts[0])))
            cls = int(float(parts[7])) if len(parts) > 7 else 1
            cls_counter[cls] = cls_counter.get(cls, 0) + 1
            if cls == 1 and float(parts[6]) > 0:
                n_person += 1
    print('[2] 标注 %s -> %d 行，%d 帧，类别分布 %s'
          % (gt_path, n_line, len(frames), cls_counter))
    print('    行人框（cls=1 且 conf=1）= %d' % n_person)

    max_frame = max(frames) if frames else 0
    print('[3] 图像 %d 张 vs 标注最大帧号 %d -> %s'
          % (len(imgs), max_frame,
             'OK' if len(imgs) >= max_frame else 'WARN: 图像数少于标注帧号'))

    print('')
    print('可以直接跑：')
    print('  python metrics.py recall --seq %s' % seq)
    print('  python main.py --source %s --no-show' % img_dir)


if __name__ == '__main__':
    main()
