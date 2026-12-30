"""离线评测，生成 metrics.txt。三个子命令各管一项验收指标。

    # 1) 定位精度：9 个控制点平均误差（需要先跑 main.py 打出 point_id 标签）
    python metrics.py locate --csv results.csv --gt groundtruth.csv

    # 2) 检测召回率：在带标注的数据集序列上自动算，替代人工数 200 帧
    python metrics.py recall --seq D:/datasets/MOT17-04

    # 3) 帧率：读 main.py 写的 run_summary.json
    python metrics.py fps --summary run_summary.json

三个子命令默认都往同一个 metrics.txt 追加，也可以 --report 指定别的文件。
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import config


# ---------------- 定位精度 ----------------
MIN_SAMPLES = 20
ERROR_LIMIT = 0.30


def point_metrics(samples, truth):
    """单个站点的逐帧距离统计，供命令行和网页共用。"""
    pts = np.asarray(samples, dtype=float)
    delta = pts - truth
    distances = np.linalg.norm(delta, axis=1)
    return dict(x=float(pts[:, 0].mean()), y=float(pts[:, 1].mean()),
                bias=float(np.linalg.norm(delta.mean(axis=0))),
                mean=float(distances.mean()), p95=float(np.percentile(distances, 95)),
                max=float(distances.max()))


def cmd_locate(args):
    from collections import Counter, defaultdict
    from diagnostics import frame_path

    if args.min_samples < 1 or not np.isfinite(args.threshold) or args.threshold < 0:
        raise SystemExit('最少帧数必须为正整数，误差阈值必须为非负有限数')
    truth = {}
    with open(args.gt, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            pid = int(row['point_id'])
            xy = (float(row['X']), float(row['Y']))
            if pid in truth or not np.isfinite(xy).all() or xy in truth.values():
                raise SystemExit('真值点编号和位置必须唯一，坐标必须有效')
            truth[pid] = xy
    if set(truth) != set(range(1, 10)):
        raise SystemExit('数据不足：真值表必须完整包含 1 至 9 号点')

    # 同一帧出现多个目标时，无法知道哪个是站在控制点上的人。
    frames = defaultdict(list)
    with open(args.csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'point_id', 'x', 'y'} <= set(reader.fieldnames or []):
            raise SystemExit('请提供 main.py 生成的带 point_id 标签的 CSV')
        has_ids = 'frame_id' in reader.fieldnames
        for i, row in enumerate(reader, 1):
            if not any((v or '').strip() for v in row.values()):
                continue  # 跳过空行
            try:
                pid = int(row['point_id'] or -1)
            except ValueError:
                raise SystemExit('第 %d 行 point_id 不是整数' % i)
            if pid <= 0:
                continue
            if pid not in truth:
                raise SystemExit('未知点号 P%d' % pid)
            if has_ids:
                raw_fid = (row['frame_id'] or '').strip()
                if not raw_fid:
                    raise SystemExit('第 %d 行缺少 frame_id' % i)
                try:
                    fid = int(raw_fid)
                except ValueError:
                    raise SystemExit('第 %d 行 frame_id 不是整数' % i)
            else:
                fid = i
            try:
                x, y = float(row['x']), float(row['y'])
            except (TypeError, ValueError):
                raise SystemExit('第 %d 行坐标不是数字' % i)
            frames[fid].append((pid, x, y))

    samples = defaultdict(list)
    for rows in frames.values():
        if len(rows) == 1:
            pid, x, y = rows[0]
            if np.isfinite([x, y]).all():
                samples[pid].append((x, y))

    totals = Counter()
    log = frame_path(args.csv)
    if log.exists() and has_ids:
        with log.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                pid = int(row['point_id'])
                if pid > 0:
                    totals[pid] += 1

    lines = ['', '== 定位精度（距离单位 m） ==',
             '点号  有效帧  有效率  均值偏差  逐帧平均误差  P95  最大误差']
    errors = []
    short = []
    for pid in sorted(truth):
        n = len(samples[pid])
        if n < args.min_samples:
            short.append('P%d(%d)' % (pid, n))
        rate = '%.1f%%' % (100 * n / totals[pid]) if totals[pid] >= max(1, n) else '--'
        if not n:
            lines.append('P%d  0  %s  无有效样本' % (pid, rate))
            continue
        stat = point_metrics(samples[pid], truth[pid])
        errors.append(stat['mean'])
        lines.append('P%d  %d  %s  %.3f  %.3f  %.3f  %.3f' %
                     (pid, n, rate, stat['bias'], stat['mean'], stat['p95'], stat['max']))
    if not has_ids:
        lines.append('缺少 frame_id，仅提供逐行参考统计，无法确认独立帧数')
    if short or not has_ids:
        lines.append('判定：数据不足（每点至少 %d 个有效单人帧）%s' %
                     (args.min_samples, ' '.join(short)))
        code = 2
    else:
        mean_e = float(np.mean(errors))
        code = 0 if mean_e <= args.threshold + 1e-12 else 1
        lines.append('九点等权逐帧平均误差 = %.4f m，判定：%s（要求 <= %.3f m）' %
                     (mean_e, 'FAIL' if code else 'PASS', args.threshold))
    text = '\n'.join(lines)
    print(text)
    append_report(args.report, text)
    return code


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter)


def match_detections(gts, dets, iou_thres):
    """一对一最大匹配：只在 IoU 达标的边上做匈牙利分配，返回命中数。"""
    if not gts or not dets:
        return 0
    mat = np.array([[iou(g, d) for d in dets] for g in gts], dtype=float)
    if mat.size == 0:
        return 0
    cost = np.where(mat >= iou_thres, -mat, 1e6)
    rows, cols = linear_sum_assignment(cost)
    return int(sum(1 for r, c in zip(rows, cols) if mat[r, c] >= iou_thres))


def load_mot_gt(path, min_visibility=0.0):
    """MOT 标注格式：frame,id,left,top,w,h,conf,cls,visibility"""
    gt = {}
    if not os.path.exists(path):
        return gt
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 7:
                continue
            frame = int(float(parts[0]))
            x, y, w, h = [float(v) for v in parts[2:6]]
            conf_flag = float(parts[6])
            cls = int(float(parts[7])) if len(parts) > 7 else 1
            vis = float(parts[8]) if len(parts) > 8 else 1.0
            if conf_flag <= 0 or cls != 1 or vis < min_visibility:
                continue  # 忽略区域和非行人类别不计入召回
            gt.setdefault(frame, []).append((x, y, x + w, y + h))
    return gt


def cmd_recall(args):
    from capture import FrameSource
    from detector import PersonDetector

    gt = load_mot_gt(args.gt, args.min_visibility)
    if not gt:
        raise SystemExit('没有读到标注: %s' % args.gt)

    # MOT17 等序列目录通常形如 <seq>/img1 与 <seq>/gt/gt.txt；同时兼容直接传 img1 目录
    img_dir = args.seq
    if os.path.isdir(args.seq) and os.path.isdir(os.path.join(args.seq, 'img1')):
        img_dir = os.path.join(args.seq, 'img1')
    src = FrameSource(img_dir, camera_file=getattr(args, 'camera', config.CAMERA_FILE))
    det = PersonDetector(weights=args.weights, imgsz=args.imgsz, conf=args.conf,
                         min_box_h=args.min_box_h, device=args.device)
    det.warmup(3)

    n_gt = n_hit = n_det = 0
    t_proc = 0.0
    frame_no = 0
    while True:
        ok, frame = src.read()
        if not ok:
            break
        frame_no += 1
        t0 = time.perf_counter()
        boxes = det.detect(frame)
        t_proc += time.perf_counter() - t0

        dets = [(b.x1, b.y1, b.x2, b.y2) for b in boxes]
        gts = gt.get(frame_no, [])
        n_det += len(dets)
        n_gt += len(gts)

        n_hit += match_detections(gts, dets, args.iou_thres)

        if args.max_frames and frame_no >= args.max_frames:
            break

    src.release()
    recall = n_hit / float(n_gt) if n_gt else 0.0
    precision = n_hit / float(n_det) if n_det else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fps = frame_no / t_proc if t_proc > 0 else 0.0
    text = '\n'.join([
        '',
        '== 检测指标（召回率 / 精确率 / F1） ==',
        '序列      = %s' % args.seq,
        '帧数      = %d' % frame_no,
        '真值框数  = %d' % n_gt,
        '命中数    = %d' % n_hit,
        '检出框数  = %d（命中 %d，误检 %d）' % (n_det, n_hit, max(0, n_det - n_hit)),
        '漏检数    = %d' % max(0, n_gt - n_hit),
        '精确率    = %.4f' % precision,
        '召回率    = %.4f' % recall,
        'F1        = %.4f' % f1,
        '处理帧率  = %.2f FPS' % fps,
        '判定：%s（召回率要求 >= %.2f）' % ('PASS' if recall >= args.threshold else 'FAIL', args.threshold),
    ])
    print(text)
    append_report(args.report, text)


# ---------------- 帧率 ----------------
def cmd_fps(args):
    with open(args.summary, 'r', encoding='utf-8') as f:
        s = json.load(f)
    if s.get('error'):
        raise SystemExit('无法评测失败的运行：' + s['error'])
    text = '\n'.join([
        '',
        '== 实时性 ==',
        '输入        = %s' % s.get('source'),
        '帧尺寸      = %s' % s.get('frame_size'),
        '设备        = %s' % s.get('device'),
        '总帧数      = %d' % s.get('frames', 0),
        '纯处理耗时  = %.3f s' % s.get('proc_seconds', 0),
        '纯处理帧率  = %.2f FPS' % s.get('fps_processing', 0),
        '端到端帧率  = %.2f FPS' % s.get('fps_end_to_end', 0),
        '判定：%s（要求 >= %.1f FPS）'
        % ('PASS' if s.get('fps_processing', 0) >= args.threshold else 'FAIL', args.threshold),
    ])
    print(text)
    append_report(args.report, text)


def append_report(path, text):
    header = ''
    if not os.path.exists(path):
        header = '室内目标检测与定位系统  评测结果\n'
    with open(path, 'a', encoding='utf-8') as f:
        f.write(header + text + '\n')


def main():
    p = argparse.ArgumentParser(description='离线评测')
    sub = p.add_subparsers(dest='cmd', required=True)

    a = sub.add_parser('locate', help='9 个控制点的定位误差')
    a.add_argument('--csv', default=config.RESULT_CSV)
    a.add_argument('--gt', default='groundtruth.csv')
    a.add_argument('--report', default='metrics.txt')
    a.add_argument('--threshold', type=float, default=ERROR_LIMIT)
    a.add_argument('--min-samples', type=int, default=MIN_SAMPLES, help='每点最少有效单人帧数')
    a.set_defaults(func=cmd_locate)

    b = sub.add_parser('recall', help='在带标注序列上算召回率')
    b.add_argument('--seq', required=True, help='含 img1/ 和 gt/gt.txt 的序列目录')
    b.add_argument('--gt', default=None, help='默认 <seq>/gt/gt.txt')
    b.add_argument('--weights', default=config.WEIGHTS)
    b.add_argument('--imgsz', type=int, default=config.IMGSZ)
    b.add_argument('--conf', type=float, default=config.CONF_THRES)
    b.add_argument('--min-box-h', type=float, default=config.MIN_BOX_H)
    b.add_argument('--device', default=None)
    b.add_argument('--camera', default=config.CAMERA_FILE,
                   help='相机内参/畸变文件（默认 camera.json；none 表示不启用去畸变）')
    b.add_argument('--iou-thres', type=float, default=0.5)
    b.add_argument('--min-visibility', type=float, default=0.0)
    b.add_argument('--max-frames', type=int, default=0)
    b.add_argument('--report', default='metrics.txt')
    b.add_argument('--threshold', type=float, default=0.90)
    b.set_defaults(func=cmd_recall)

    c = sub.add_parser('fps', help='读 run_summary.json 出帧率结论')
    c.add_argument('--summary', default=config.SUMMARY_JSON)
    c.add_argument('--report', default='metrics.txt')
    c.add_argument('--threshold', type=float, default=10.0)
    c.set_defaults(func=cmd_fps)

    args = p.parse_args()
    if args.func is cmd_recall and args.gt is None:
        args.gt = os.path.join(args.seq, 'gt', 'gt.txt')
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
