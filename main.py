"""主程序：把 M1 -> M2 -> M3 -> M4 串成一条串行链路。

用法示例：
    # 实时摄像头（默认 1920x1080）
    python main.py --source 0

    # 回放数据集序列（MOT17 的 img1 目录）
    python main.py --source D:/datasets/MOT17-04/img1 --no-show

    # 只看处理耗时，不弹窗（测帧率必须用这个）
    python main.py --source 0 --no-show --max-frames 300

按键：q 退出；1~9 给当前目标打控制点标签；0 取消标签。
"""
import argparse
import json
import time

import cv2

import config
from diagnostics import FrameLog
from capture import FrameSource
from detector import PersonDetector
from locate import Locator
from tracking import Tracker, track_frame
from output import ResultWriter, draw_overlay


def parse_args():
    p = argparse.ArgumentParser(description='室内人员检测与地面坐标定位')
    p.add_argument('--source', default=str(config.CAM_INDEX),
                   help='摄像头序号 / 视频文件 / 图像序列目录')
    p.add_argument('--source-fps', type=float, default=30.0,
                   help='图像序列回放的媒体帧率（仅 --source 为图片目录时生效）')
    p.add_argument('--camera', default=config.CAMERA_FILE,
                   help='相机内参/畸变文件（默认 camera.json；none 表示不启用去畸变）')
    p.add_argument('--weights', default=config.WEIGHTS)
    p.add_argument('--foot-mode', choices=['box', 'pose', 'auto'], default=config.FOOT_MODE,
                   help='落脚点来源：box 框底中点；pose 强制姿态关键点；auto 有姿态权重则用姿态')
    p.add_argument('--pose-weights', default=config.POSE_WEIGHTS,
                   help='YOLOv8-pose 权重路径（如 yolov8n-pose.pt）')
    p.add_argument('--calib', default=config.CALIB_FILE)
    p.add_argument('--out', default=config.RESULT_CSV)
    p.add_argument('--summary', default=config.SUMMARY_JSON)
    p.add_argument('--width', type=int, default=config.CAM_WIDTH)
    p.add_argument('--height', type=int, default=config.CAM_HEIGHT)
    p.add_argument('--imgsz', type=int, default=config.IMGSZ)
    p.add_argument('--conf', type=float, default=config.CONF_THRES)
    p.add_argument('--min-box-h', type=float, default=config.MIN_BOX_H,
                   help='最小框高（1080P 基准，运行时会按实际帧高自动缩放）')
    p.add_argument('--device', default=None, help='0 表示第一块 GPU，cpu 表示只用 CPU')
    p.add_argument('--max-frames', type=int, default=0, help='0 表示不限')
    p.add_argument('--warmup', type=int, default=3, help='预热帧数，不计入帧率')
    p.add_argument('--tag', type=int, default=-1, help='全程给所有记录打固定控制点标签')
    p.add_argument('--no-show', action='store_true', help='不弹窗，只算指标')
    return p.parse_args()


def main():
    args = parse_args()

    src = FrameSource(args.source, args.width, args.height,
                      fps=args.source_fps, camera_file=args.camera)
    det = PersonDetector(weights=args.weights, imgsz=args.imgsz, conf=args.conf,
                         min_box_h=args.min_box_h, device=args.device,
                         foot_mode=args.foot_mode, pose_weights=args.pose_weights)
    loc = Locator(args.calib)
    log = FrameLog(args.out, args.summary)
    writer = ResultWriter(args.out)

    print('[init] source=%s kind=%s size=%s' % (args.source, src.kind, src.actual_size))
    print('[init] device=%s half=%s imgsz=%d conf=%.2f min_box_h=%d foot=%s'
          % (det.device, det.half, det.imgsz, det.conf, det.min_box_h,
             getattr(det, 'foot_mode', 'box')))

    det.warmup(args.warmup)

    tracker = Tracker()
    det.collect_weak = True
    tag = args.tag
    n_frame = 0
    n_record = 0
    t_proc = 0.0
    t_loop = 0.0
    fps_disp = None
    t_start = time.perf_counter()

    error = None
    last_size = None
    try:
        while True:
            t_loop0 = time.perf_counter()
            ok, frame = src.read()
            if not ok:
                break
            n_frame += 1

            timestamp = src.timestamp()
            w, h = src.size_of(frame)
            if n_frame == 1 or (w, h) != last_size:
                last_size = (w, h)
                if src.actual_size is None:      # 摄像头初始化时拿不到，首帧回填
                    src.actual_size = (w, h)
                sx, sy = loc.match_frame_size(w, h)
                if (sx, sy) != (1.0, 1.0):
                    print('[warn] frame %dx%d != calib %s, pixel scaled by %.3f/%.3f'
                          % (w, h, loc.image_size, sx, sy))

            t0 = time.perf_counter()
            boxes = det.detect(frame)
            records, drops = loc.project_boxes(boxes)
            track_frame(tracker, src.clock(), det, loc, records)
            stats = {**det.last_stats, **drops}
            t_proc += time.perf_counter() - t0

            writer.write_frame(n_frame, timestamp, records, tag)
            log.write('local', n_frame, timestamp, stats, len(records), tag)
            if n_frame % 100 == 0 and not n_record and not records:
                print('[warn] 尚无有效坐标，累计统计', dict(log.totals))
            n_record += len(records)

            if not args.no_show:
                if n_frame % 10 == 0:
                    fps_disp = n_frame / max(time.perf_counter() - t_start, 1e-6)
                draw_overlay(frame, loc, records, boxes, fps_disp, tag, tracker)
                cv2.imshow('indoor-loc', frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if ord('1') <= key <= ord('9'):
                    tag = key - ord('0')
                elif key == ord('0'):
                    tag = -1

            t_loop += time.perf_counter() - t_loop0

            if args.max_frames and n_frame >= args.max_frames:
                break

    except ValueError as exc:
        error = str(exc)
    except KeyboardInterrupt:
        pass
    finally:
        writer.close()
        log.close()
        src.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    # 帧率分开统计：t_proc 是纯处理耗时，t_loop 含读帧和显示
    fps_proc = n_frame / t_proc if t_proc > 0 else 0.0
    fps_loop = n_frame / t_loop if t_loop > 0 else 0.0
    if not n_frame and not error:
        error = '未读到视频帧，请检查设备或文件'
    summary = {
        'error': error,
        'source': args.source,
        'diagnostics': dict(log.totals),
        'frames': n_frame,
        'records': n_record,
        'proc_seconds': round(t_proc, 3),
        'loop_seconds': round(t_loop, 3),
        'fps_processing': round(fps_proc, 2),
        'fps_end_to_end': round(fps_loop, 2),
        'frame_size': list(src.actual_size) if src.actual_size else None,
        'device': str(det.device),
        'foot_mode': getattr(det, 'foot_mode', 'box'),
        'foot_pixel_sigma': getattr(det, 'foot_pixel_sigma', config.FOOT_PIXEL_SIGMA_PX),
        'timestamp_mode': 'epoch' if src.kind == 'camera' else 'media_seconds',
        'conf': det.conf,
        'min_box_h': det.min_box_h,
        'show': not args.no_show,
    }
    with open(args.summary, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if error:
        raise SystemExit('[ERROR] ' + error)
    if not n_record:
        print('[warn] 无定位记录，检查视频源和逐帧日志', dict(log.totals))
    print('[done] frames=%d records=%d' % (n_frame, n_record))
    print('[done] fps_processing=%.2f fps_end_to_end=%.2f' % (fps_proc, fps_loop))
    print('[done] csv=%s summary=%s' % (args.out, args.summary))


if __name__ == '__main__':
    main()
