"""假设备端：不接摄像头、不跑检测，直接按设定轨迹往中心站发观测。

用途是验证中心站的时间窗对齐、CSV 落盘、俯视图回显这条链路，
不需要真人和真摄像头，结果也是可预期的。

    # 终端 1
    python hub.py --port 9000 --view
    # 终端 2、3
    python tools/fake_node.py --dev cam-A --x0 1.0 --y0 1.0 --vx 0.06
    python tools/fake_node.py --dev cam-B --x0 1.2 --y0 1.1 --vx 0.06

两个人沿同一方向走，轨迹应该重合——这说明两台设备的坐标系是一致的。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import protocol
from node import HubLink


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dev', required=True)
    p.add_argument('--hub', default='127.0.0.1:%d' % protocol.DEFAULT_PORT)
    p.add_argument('--n', type=int, default=100, help='发多少帧')
    p.add_argument('--rate', type=float, default=10.0, help='每秒帧数')
    p.add_argument('--x0', type=float, default=1.0)
    p.add_argument('--y0', type=float, default=1.0)
    p.add_argument('--vx', type=float, default=0.05)
    p.add_argument('--vy', type=float, default=0.0)
    p.add_argument('--shared', default='common_ground.json')
    p.add_argument('--fake-hash', default=None, help='故意传错指纹，验证中心站的一致性告警')
    args = p.parse_args()

    with open(args.shared, 'r', encoding='utf-8') as f:
        corners = [(float(x), float(y)) for x, y in json.load(f)['points']]
    wh = args.fake_hash or protocol.world_hash(corners)

    link = HubLink(args.hub, retry_seconds=5)
    link.send({'type': 'hello', 'dev': args.dev, 'world_hash': wh,
               'corners_world': [list(c) for c in corners],
               'image_size': [1920, 1080], 'calib': 'fake', 'thumb': False})

    dt = 1.0 / args.rate
    for i in range(args.n):
        X = args.x0 + args.vx * i
        Y = args.y0 + args.vy * i
        link.send({'type': 'frame', 'dev': args.dev, 'seq': i + 1,
                   't': round(time.time(), 4),
                   'objs': [{'u': 960, 'v': 900, 'x': round(X, 2), 'y': round(Y, 2),
                             'conf': 0.91}]})
        time.sleep(dt)
    link.close()
    print('[fake] dev=%s sent %d frames, world_hash=%s' % (args.dev, args.n, wh))


if __name__ == '__main__':
    main()
