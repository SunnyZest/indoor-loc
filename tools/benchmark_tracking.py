"""固定种子的模拟对照。只检验几何、时序和算法，不代表相机实测。"""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import protocol
from experiment_export import compare_dual
from fusion import Fusion
from tracking import Tracker

WORLD = [[0, 0], [6, 0], [6, 4], [0, 4]]


def hello(dev):
    return dict(type='hello', dev=dev, corners_world=WORLD, world_hash=protocol.world_hash(WORLD))


def simulate(directory, seed=2026):
    rng = np.random.default_rng(seed)
    truth = [[x, y] for y in (.8, 2., 3.2) for x in (1.2, 3., 4.8)]
    run = dict(device='A', camera=dict(world=WORLD), truth=truth, samples={})
    clock = [0.]
    path = directory/'synthetic.fused.csv'
    fusion = Fusion(path, clock=lambda: clock[0])
    trackers = {dev: Tracker() for dev in 'AB'}
    for dev in trackers:
        fusion.register(hello(dev))
    seq = 0
    for pid, xy in enumerate(truth, 1):
        clock[0] += 2.
        frames = run['samples'][str(pid)] = []
        for _ in range(40):
            seq += 1
            for dev, tr in trackers.items():
                t = round(clock[0] + (.025 if dev == 'B' else 0.), 4)
                x, y = xy + rng.normal(0, .10, 2)
                records = [dict(x=float(x), y=float(y), conf=.85)]
                tr.update(t, records)
                if dev == 'A':
                    frames.append(dict(records[0], t=t, seq=seq, status='ok'))
                fusion.push(dict(dev=dev, t=t, seq=seq, objs=records))
            clock[0] += .1
    fusion.close()
    with path.open(encoding='utf-8') as f:
        result = compare_dual(run, f)

    # 第二段独立模拟：单人沿直线行走，A、B 先后遮挡，最后共同遮挡。
    path = directory/'walk.fused.csv'
    fusion = Fusion(path, clock=lambda: clock[0])
    trackers = {dev: Tracker() for dev in 'AB'}
    for dev in trackers:
        fusion.register(hello(dev))
    visible = dict(A=0, B=0)
    for i in range(60):
        clock[0] += .1
        for dev, tr in trackers.items():
            t = 100 + i/10
            hidden = (15 <= i < 25 if dev == 'A' else 32 <= i < 42) or 48 <= i < 53
            records = [] if hidden else [dict(x=1+.06*i, y=2., conf=.9)]
            visible[dev] += len(records)
            tr.update(t, records)
            fusion.push(dict(dev=dev, t=t, seq=i, objs=records))
    fusion.close()
    with path.open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return dict(synthetic=True, seed=seed, static=result, walk=dict(frames=60, visible=visible,
                counts=dict(fusion.counts), global_ids=len({r['global_id'] for r in rows})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(simulate(Path(folder), args.seed), ensure_ascii=False, indent=2))
