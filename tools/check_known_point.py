"""已知点校验：验证标定精度，以及两台设备的坐标系是否一致。

用途：标定完成后，让一个人站在一个用卷尺量过的地面点上静止 20 秒，
再用本脚本读 hub_results.csv，看每台设备算出来的坐标离真值有多远。
这是整个项目里唯一能直接判定"标定到底准不准"的检查。

用法：

    # 1) 先采集：hub + 两台 node 同时运行，人站在 (3.0, 2.0) 不动 20 秒
    # 2) 再校验，只取最近 20 秒的数据
    python tools/check_known_point.py --truth 3.0,2.0 --last 20

    # 指定文件、只看某台设备
    python tools/check_known_point.py --csv hub_results.csv --truth 3.0,2.0 --dev cam-A

判读标准：
    单台误差   <= 0.30 m    该相机标定可用
    两台均值差 <= 0.30 m    两台相机映射到了同一个坐标系

注意：Windows 控制台默认 GBK，中文可能乱码，建议加 -X utf8 运行：
    D:\\miniconda3\\envs\\yolov8\\python.exe -X utf8 tools\\check_known_point.py --truth 3.0,2.0 --last 20
"""
import argparse
import collections
import csv
import os
import sys
from pathlib import Path

import numpy as np


def parse_xy(text):
    parts = text.replace(" ", "").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("格式应为 X,Y，例如 3.0,2.0")
    return float(parts[0]), float(parts[1])


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def filter_rows(rows, args, last_frame=None):
    if args.dev:
        rows = [r for r in rows if r["dev"] in args.dev]
    if not rows:
        return rows

    t = np.array([float(r["t"]) for r in rows])
    keep = np.ones(len(rows), dtype=bool)
    if args.start is not None:
        keep &= t >= args.start
    if args.end is not None:
        keep &= t <= args.end
    if args.last and args.last > 0:
        keep &= t >= (t.max() if last_frame is None else last_frame) - args.last
    return [r for r, k in zip(rows, keep) if k]


def summarize(rows, truth):
    x = np.array([float(r["x"]) for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    err = np.hypot(x - truth[0], y - truth[1])
    return {
        "n": len(rows),
        "mean": (float(x.mean()), float(y.mean())),
        "median": (float(np.median(x)), float(np.median(y))),
        "err_mean": float(err.mean()),
        "err_median": float(np.hypot(np.median(x) - truth[0], np.median(y) - truth[1])),
        "std": (float(x.std()), float(y.std())),
        "p95": float(np.percentile(err, 95)),
        "obj_idx": sorted({int(r["obj_idx"]) for r in rows}),
    }


def main():
    ap = argparse.ArgumentParser(description="已知点校验：标定精度 + 跨设备一致性")
    ap.add_argument("--csv", default="hub_results.csv", help="中心站输出的 CSV")
    ap.add_argument("--truth", required=True, type=parse_xy,
                    help="人站立处的真实地面坐标，格式 X,Y（米）")
    ap.add_argument("--tol", type=float, default=0.30, help="单台误差容限（米）")
    ap.add_argument("--cross-tol", type=float, default=0.30, help="跨设备均值差容限（米）")
    ap.add_argument("--last", type=float, default=0,
                    help="只取最后 N 秒；0 表示全部（建议采集 20 s 后取 20）")
    ap.add_argument("--start", type=float, default=None, help="起始 epoch 秒")
    ap.add_argument("--end", type=float, default=None, help="结束 epoch 秒")
    ap.add_argument("--dev", action="append", default=None,
                    help="只分析指定设备，可重复，例如 --dev cam-A --dev cam-B")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = args.csv if os.path.isabs(args.csv) else os.path.join(root, args.csv)
    if not os.path.exists(csv_path):
        print("[ERROR] 找不到 %s" % csv_path)
        print("        先运行 hub.py 和 node.py 采集数据")
        return 2

    # 最后若干秒可能全是空帧，不能从最后一次成功定位倒推。
    last_frame = None
    log_path = Path(csv_path).with_suffix('.frames.csv')
    if log_path.exists():
        with log_path.open(encoding='utf-8-sig') as f:
            last_frame = max((float(r['timestamp']) for r in csv.DictReader(f)
                              if not args.dev or r['dev'] in args.dev), default=None)
    rows = filter_rows(load_rows(csv_path), args, last_frame)
    if not rows:
        print("[ERROR] 筛选后没有数据")
        print("        检查 --last / --start / --end 时间范围，或 --dev 设备名")
        return 2

    t = np.array([float(r["t"]) for r in rows])
    print("== 已知点校验 ==")
    print("  真值 (%.2f, %.2f) m    单台容差 %.2f m    跨设备容差 %.2f m"
          % (args.truth[0], args.truth[1], args.tol, args.cross_tol))
    print("  数据 %s    筛选后 %d 行    时间跨度 %.1f s"
          % (os.path.basename(csv_path), len(rows), t.max() - t.min()))
    print("")

    by_dev = collections.defaultdict(list)
    for r in rows:
        by_dev[r["dev"]].append(r)

    missing = set(args.dev or []) - set(by_dev)
    if missing:
        print("[ERROR] 指定设备没有有效记录：", sorted(missing))
        return 2
    results = {}
    all_ok = True
    for dev, rs in sorted(by_dev.items()):
        s = summarize(rs, args.truth)
        results[dev] = s
        if s["n"] < 20 or max(s["obj_idx"]) > 1:
            print("  %s 数据不足或同帧多人，请采集至少 20 个单人帧" % dev)
            return 2
        ok = s["err_mean"] <= args.tol + 1e-12
        all_ok &= ok
        print("  %-8s n=%-4d 均值 (%6.2f,%6.2f)  中位 (%6.2f,%6.2f)  逐帧平均误差 %.2f m  %s"
              % (dev, s["n"], s["mean"][0], s["mean"][1],
                 s["median"][0], s["median"][1], s["err_mean"],
                 "[PASS]" if ok else "[FAIL]"))
        print("           标准差 x=%.2f y=%.2f   p95 误差 %.2f m   obj_idx=%s"
              % (s["std"][0], s["std"][1], s["p95"], s["obj_idx"]))


    # 跨设备一致性
    if len(results) >= 2:
        devs = sorted(results)
        print("")
        print("  跨设备一致性：")
        for i in range(len(devs)):
            for j in range(i + 1, len(devs)):
                a, b = results[devs[i]], results[devs[j]]
                d = float(np.hypot(a["mean"][0] - b["mean"][0],
                                   a["mean"][1] - b["mean"][1]))
                ok = d <= args.cross_tol
                all_ok &= ok
                print("    %s vs %s  均值间距 %.2f m  %s"
                      % (devs[i], devs[j], d, "[PASS]" if ok else "[FAIL]"))
    else:
        print("")
        print("  [WARN] 只有一台设备有数据，无法检查跨设备一致性")
        print("         确认另一台 node.py 在运行，且人在它的有效区域内")

    # 诊断
    print("")
    print("  判读：")
    if all_ok:
        print("    单台误差和跨设备一致性都在容差内。" if len(results) >= 2
              else "    本次仅通过单台已知点检查，未验证跨设备一致性。")
        print("    可以进入 9 个控制点的正式精度评测（metrics.py locate）。")
    else:
        worst = max(results.items(), key=lambda kv: kv[1]["err_mean"])
        dev, s = worst
        if s["err_mean"] > args.tol:
            if max(s["std"]) < 0.15:
                print("    %s 偏差稳定（标准差小），说明是系统性偏移，不是抖动。" % dev)
                print("    优先检查：标定四点是否点在真实地面上、世界坐标是否填对、")
                print("    点击顺序是否和 common_ground.json 一致（左上→右上→右下→左下）。")
            else:
                print("    %s 误差大且分散（标准差 %.2f/%.2f），常见原因：" % (dev, s["std"][0], s["std"][1]))
                print("    人没站稳、画面里有多个人、或检测框抖动导致落脚点漂移。")
        if len(results) >= 2:
            print("    若跨设备间距超限，两台相机没有映射到同一坐标系：")
            print("    检查两台 calib 的 world_hash 是否相同，且标定时点的是同一组公共控制点。")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
