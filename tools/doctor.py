"""上机前自检：依赖、显卡、摄像头、权重、标定文件、到中心站的网络。

两台笔记本部署时，先各自跑一遍这个，比跑起来再排查快得多。

    python tools/doctor.py                      # 只查本机
    python tools/doctor.py --cam 0 --calib calib_cam-A.json
    python tools/doctor.py --hub 192.168.1.10:9000   # 顺便测到中心站的连通性
"""
import argparse
import json
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OK = '[ OK ]'
WARN = '[WARN]'
FAIL = '[FAIL]'


def check_deps():
    print('--- 依赖 ---')
    print('%s python %s' % (OK, sys.version.split()[0]))
    ok = True
    for name, need in (('cv2', 'opencv'), ('numpy', 'numpy'), ('scipy', 'scipy'), ('ultralytics', 'ultralytics'), ('torch', 'torch')):
        try:
            mod = __import__(name)
            print('%s %-12s %s' % (OK, need, getattr(mod, '__version__', '?')))
        except ImportError:
            print('%s %-12s 未安装，请先 conda activate yolov8' % (FAIL, need))
            ok = False
    if not ok:
        return False

    import torch
    if torch.cuda.is_available():
        print('%s GPU          %s (CUDA %s)'
              % (OK, torch.cuda.get_device_name(0), torch.version.cuda))
    else:
        print('%s GPU          不可用，将用 CPU 推理（1080P 单帧约 60~80 ms）' % WARN)
    return True


def check_weights(path):
    print('--- 权重 ---')
    if os.path.exists(path):
        print('%s %s (%.1f MB)' % (OK, path, os.path.getsize(path) / 1048576.0))
        return True
    print('%s 找不到 %s；首次运行 ultralytics 会联网下载，断网环境请先拷过来' % (WARN, path))
    return False


def check_camera(index, width, height):
    print('--- 摄像头 ---')
    import cv2
    backend = cv2.CAP_MSMF if os.name == 'nt' else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        print('%s 摄像头 %d 打不开：被占用、序号不对，或没插' % (FAIL, index))
        return False
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FPS, 30)
    frame = None
    for _ in range(5):
        ok, f = cap.read()
        if ok:
            frame = f
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if frame is None:
        print('%s 摄像头 %d 能打开但读不到画面' % (FAIL, index))
        return False
    h, w = frame.shape[:2]
    print('%s 摄像头 %d  %dx%d  %.0f fps' % (OK, index, w, h, fps))
    if (w, h) != (width, height):
        print('%s 实际分辨率不是请求的 %dx%d，标定和 MIN_BOX_H 要按实际值调整'
              % (WARN, width, height))
    return True


def check_calib(path):
    print('--- 标定 ---')
    if not os.path.exists(path):
        print('%s 找不到 %s，先跑 calib.py' % (FAIL, path))
        return False
    try:
        with open(path, 'r', encoding='utf-8') as f:
            c = json.load(f)
    except Exception as e:
        print('%s 标定文件读不出来: %s' % (FAIL, e))
        return False
    wh = c.get('world_hash')
    err = c.get('check_mean_error_m')
    print('%s image_size=%s' % (OK, c.get('image_size')))
    print('%s world_hash=%s' % (OK if wh else WARN, wh or '缺失（多设备必须重标）'))
    print('%s 有效区 ROI source=%s' % (OK, c.get('roi_source', 'calib')))
    if err is not None:
        # 四点单应的内样本残差恒近零，不能作为精度结论
        print('[INFO] 四点内样本残差 %.4f m（仅校验求解方向，不代表实际精度）' % err)
    if c.get('holdout_error_m'):
        hm = c.get('holdout_mean_error_m')
        flag = OK if hm is not None and hm <= 0.05 else WARN
        print('%s 留出点平均误差 %.4f m，最大 %.4f m（n=%d）%s'
              % (flag, hm, c.get('holdout_max_error_m', float('nan')),
                 len(c['holdout_error_m']), '' if flag == OK else '，偏大，建议重标或做九点验证'))
    else:
        print('%s 缺少留出点验证数据；请用 --points 追加未参与拟合的点，或运行九点实验/check_known_point'
              % WARN)
    return bool(wh)


def check_network(endpoint):
    print('--- 网络 ---')
    host, _, port = endpoint.partition(':')
    port = int(port or 9000)
    # 本机 IP 列表，方便对端填地址
    ips = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith('127.') and ip not in ips:
                ips.append(ip)
                print('%s 本机 IP      %s' % (OK, ip))
    except OSError:
        pass
    if len(ips) > 1:
        print('       装了 VMware / Hyper-V 会有虚拟网卡，选和另一台电脑同网段的那个（一般 192.168.x.x）')
    t0 = time.time()
    try:
        s = socket.create_connection((host, port), timeout=3)
        s.close()
        print('%s 到中心站 %s:%d 连通，耗时 %.0f ms' % (OK, host, port, (time.time() - t0) * 1000))
        return True
    except OSError as e:
        print('%s 到中心站 %s:%d 不通（%s）' % (FAIL, host, port, e))
        print('       检查：同一局域网？中心站 hub.py 起了吗？防火墙放行 %d 端口了吗？' % port)
        return False


def main():
    p = argparse.ArgumentParser(description='上机前自检')
    p.add_argument('--cam', type=int, default=0)
    p.add_argument('--width', type=int, default=1920)
    p.add_argument('--height', type=int, default=1080)
    p.add_argument('--weights', default='yolov8n.pt')
    p.add_argument('--calib', default=None)
    p.add_argument('--hub', default=None, help='中心站地址，如 192.168.1.10:9000')
    args = p.parse_args()

    results = [check_deps()]
    results.append(check_weights(args.weights))
    results.append(check_camera(args.cam, args.width, args.height))
    if args.calib:
        results.append(check_calib(args.calib))
    if args.hub:
        results.append(check_network(args.hub))

    print('')
    if all(results):
        print('自检通过，可以开跑')
    else:
        print('有项目未通过，先按上面的提示处理')
    return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
