"""多设备数据体检：时间对齐、坐标一致性、标定几何合理性、world_hash 强度。

只读 hub_results.csv 与 calib*.json，不修改任何项目文件。

    python tools/analyze_multi.py
    python tools/analyze_multi.py --csv hub_results.csv
"""
import argparse
import collections
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import protocol


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def per_device(rows):
    print("== 1. 各设备观测分布 ==")
    by_dev = collections.defaultdict(list)
    for r in rows:
        by_dev[r["dev"]].append(r)
    for dev, rs in sorted(by_dev.items()):
        x = np.array([float(r["x"]) for r in rs])
        y = np.array([float(r["y"]) for r in rs])
        u = np.array([int(r["u"]) for r in rs])
        v = np.array([int(r["v"]) for r in rs])
        c = np.array([float(r["conf"]) for r in rs])
        print("  %-8s n=%-4d  x=[%.2f,%.2f]  y=[%.2f,%.2f]  u=[%d,%d] v=[%d,%d]  conf=%.2f"
              % (dev, len(rs), x.min(), x.max(), y.min(), y.max(),
                 u.min(), u.max(), v.min(), v.max(), c.mean()))
        pb = collections.Counter((int(r["u"]) // 320, int(r["v"]) // 270) for r in rs)
        print("           像素 320x270 网格前四: %s"
              % ", ".join("(%d,%d)x%d" % (k[0], k[1], n) for k, n in pb.most_common(4)))
    return by_dev


def time_alignment(by_dev):
    print("\n== 2. 时间对齐（跨机时钟偏移扫描） ==")
    devs = sorted(by_dev)
    if len(devs) < 2:
        print("  只有一个设备，跳过")
        return
    a_dev, b_dev = devs[0], devs[1]
    A = by_dev[a_dev]
    B = by_dev[b_dev]
    ta = np.array([float(r["t"]) for r in A])
    tb = np.array([float(r["t"]) for r in B])

    def hits(offset, tol=0.1):
        return sum(1 for t in ta if np.min(np.abs(tb - (t + offset))) <= tol)

    print("  %s 跨度 %.1f..%.1f s   %s 跨度 %.1f..%.1f s"
          % (a_dev, ta.min(), ta.max(), b_dev, tb.min(), tb.max()))
    print("  零偏移命中(±0.1s): %d/%d" % (hits(0.0), len(ta)))

    scan = [(off / 100.0, hits(off / 100.0)) for off in range(-1000, 1001, 10)]
    best_off, best_hit = max(scan, key=lambda kv: kv[1])
    print("  最佳偏移 %+.2f s 命中 %d/%d" % (best_off, best_hit, len(ta)))

    avg = float(np.mean([h for _, h in scan]))
    print("  全扫描平均命中 %.1f，峰值/平均 = %.1f  (>2 才算真相关)"
          % (avg, best_hit / max(avg, 1e-9)))

    dists = []
    for r in A:
        t = float(r["t"]) + best_off
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) <= 0.1:
            rb = B[j]
            dx = float(r["x"]) - float(rb["x"])
            dy = float(r["y"]) - float(rb["y"])
            dists.append(float(np.hypot(dx, dy)))
    if dists:
        d = np.sort(np.array(dists))
        print("  对齐后坐标差: 中位 %.2f m  p25 %.2f  p75 %.2f  ≤0.5m 占 %.0f%%"
              % (d[len(d) // 2], d[len(d) // 4], d[3 * len(d) // 4],
                 100.0 * float(np.mean(d <= 0.5))))

    # 时钟偏移是否稳定：分段扫描，若各段最佳偏移接近，说明是系统时钟差
    print("\n  -- 偏移稳定性（判断是时钟差还是巧合） --")
    n = len(A)
    for k, (lo, hi) in enumerate(((0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)), 1):
        seg = A[lo:hi]
        if len(seg) < 10:
            continue
        seg_t = np.array([float(r["t"]) for r in seg])

        def seg_hits(offset):
            return sum(1 for t in seg_t if np.min(np.abs(tb - (t + offset))) <= 0.1)

        seg_scan = [(o / 100.0, seg_hits(o / 100.0)) for o in range(-1000, 1001, 20)]
        so, sh = max(seg_scan, key=lambda kv: kv[1])
        print("    第%d段 n=%-3d 最佳偏移 %+6.2f s  命中 %d" % (k, len(seg), so, sh))

    # 坐标差是固定偏置还是随机
    if len(dists) >= 5:
        dxs, dys = [], []
        for r in A:
            t = float(r["t"]) + best_off
            j = int(np.argmin(np.abs(tb - t)))
            if abs(tb[j] - t) <= 0.1:
                dxs.append(float(r["x"]) - float(B[j]["x"]))
                dys.append(float(r["y"]) - float(B[j]["y"]))
        dxs, dys = np.array(dxs), np.array(dys)
        print("  坐标差 dx 均值 %+.2f 标准差 %.2f | dy 均值 %+.2f 标准差 %.2f"
              % (dxs.mean(), dxs.std(), dys.mean(), dys.std()))
        if dxs.std() < 0.5 and dys.std() < 0.5:
            print("    -> 偏差基本恒定，更像两台相机标定到不同位置，而非两个人")
        else:
            print("    -> 偏差分散，更像两台相机看到的是不同的人/不同时刻")


def camera_model_consistency(path):
    """单应矩阵若真来自'针孔相机看地面'，两个焦距约束应给出接近的 f。"""
    try:
        c = json.load(open(path, encoding="utf-8"))
        H = np.array(c["H"], dtype=float)
        w, h = c.get("image_size", [1920, 1080])
    except Exception:
        return
    M = np.linalg.inv(H)  # world -> pixel
    cx, cy = w / 2.0, h / 2.0
    m1, m2 = M[:, 0], M[:, 1]

    def k_inv(m):
        return np.array([m[0] - cx * m[2], m[1] - cy * m[2], m[2]])

    b1, b2 = k_inv(m1), k_inv(m2)
    d1 = m1[2] * m2[2]
    f2_a = -(b1[0] * b2[0] + b1[1] * b2[1]) / d1 if abs(d1) > 1e-15 else float("nan")
    d2 = m1[2] ** 2 - m2[2] ** 2
    f2_b = ((b2[0] ** 2 + b2[1] ** 2) - (b1[0] ** 2 + b1[1] ** 2)) / d2 if abs(d2) > 1e-15 else float("nan")
    if not (np.isfinite(f2_a) and np.isfinite(f2_b) and f2_a > 0 and f2_b > 0):
        print("  %-22s 焦距约束退化，无法判定" % os.path.basename(path))
        return
    fa, fb = np.sqrt(f2_a), np.sqrt(f2_b)
    ratio = max(fa, fb) / min(fa, fb)
    verdict = "自洽" if ratio < 1.3 else ("可疑" if ratio < 2.0 else "明显不自洽")
    print("  %-22s f_a=%7.0f  f_b=%7.0f  ratio=%.2f  -> %s"
          % (os.path.basename(path), fa, fb, ratio, verdict))


def window_cooccurrence(rows):
    print("\n== 3. 时间窗共现 ==")
    win = collections.defaultdict(set)
    for r in rows:
        win[r["window_id"]].add(r["dev"])
    both = [w for w, s in win.items() if len(s) >= 2]
    print("  有目标的时间窗 %d 个，其中双设备 %d 个（%.0f%%）"
          % (len(win), len(both), 100.0 * len(both) / max(len(win), 1)))


def calib_geometry(path):
    try:
        c = json.load(open(path, encoding="utf-8"))
    except Exception as e:
        print("  %-22s 读取失败 %s" % (os.path.basename(path), e))
        return
    cp = c.get("corners_pixel")
    if not cp or len(cp) != 4:
        print("  %-22s 缺 corners_pixel" % os.path.basename(path))
        return
    p = [np.array(q, dtype=float) for q in cp]
    top = float(np.linalg.norm(p[1] - p[0]))
    bot = float(np.linalg.norm(p[3] - p[2]))
    left = float(np.linalg.norm(p[3] - p[0]))
    right = float(np.linalg.norm(p[2] - p[1]))
    print("  %-22s top/bottom=%.3f  left/right=%.3f  world_hash=%s"
          % (os.path.basename(path), top / bot, left / right, c.get("world_hash")))
    if top / bot > 0.85:
        print("        -> 近平行四边形：更像正对相机平面的矩形，不像斜视地面")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="hub_results.csv")
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = args.csv if os.path.isabs(args.csv) else os.path.join(root, args.csv)

    rows = load_rows(csv_path)
    print("样本: %s  共 %d 行\n" % (os.path.basename(csv_path), len(rows)))

    by_dev = per_device(rows)
    time_alignment(by_dev)
    window_cooccurrence(rows)

    print("\n== 4. 标定几何合理性（斜视地面应明显梯形） ==")
    for path in sorted(glob.glob(os.path.join(root, "calib*.json"))):
        calib_geometry(path)

    print("\n== 4b. 单应矩阵是否来自真实针孔相机 ==")
    for path in sorted(glob.glob(os.path.join(root, "calib*.json"))):
        camera_model_consistency(path)

    print("\n== 5. world_hash 强度 ==")
    w = [[0, 0], [6, 0], [6, 4], [0, 4]]
    # hash 只吃世界坐标，跟像素点、相机内外参都无关
    print("  同一组世界点 -> hash: %s" % protocol.world_hash(w))
    print("  世界点整体平移 1 m -> hash: %s"
          % protocol.world_hash([[1, 1], [7, 1], [7, 5], [1, 5]]))
    print("  结论: hash 只能发现'两台机器填了不同的世界坐标'，")
    print("        发现不了'世界坐标一样、但像素点全点错了'。它不校验相机几何。")


if __name__ == "__main__":
    main()
