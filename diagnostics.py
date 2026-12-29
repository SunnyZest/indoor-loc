"""独立记录每帧的去向，目标 CSV 仍然只包含有效坐标。"""
import csv
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path


def frame_path(csv_path):
    path = Path(csv_path)
    return path.with_name(path.stem + '.frames.csv')


class FrameLog:
    def __init__(self, csv_path, summary=None, extra=()):
        path = frame_path(csv_path)
        files = [Path(csv_path), path, *extra]
        if summary:
            files.append(Path(summary))
        if len({p.resolve() for p in files}) != len(files):
            raise ValueError('目标、逐帧日志和摘要必须使用不同路径')
        previous = [p for p in files if p.is_file()]
        if previous:
            archive = path.parent / 'runs' / (path.stem + datetime.now().strftime('-%Y%m%d-%H%M%S-%f'))
            archive.mkdir(parents=True)
            for p in previous:
                shutil.copy2(p, archive / p.name)
            print('[archive]', archive)

        self.file = path.open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['dev', 'frame_id', 'timestamp', 'point_id', 'raw',
                              'drop_height', 'drop_region', 'drop_projection', 'records', 'status'])
        self.totals = Counter()

    def write(self, dev, seq, timestamp, stats, records, tag=-1):
        fields = ('raw', 'drop_height', 'drop_region', 'drop_projection')
        stats = stats or {}
        if records:
            status = 'ok'
        elif 'raw' not in stats:
            status = 'unknown'
        elif not stats['raw']:
            status = 'no_detection'
        elif stats.get('drop_projection'):
            status = 'projection_failed'
        elif stats.get('drop_region'):
            status = 'outside_region'
        else:
            status = 'too_short'
        self.writer.writerow([dev, seq, timestamp, tag, *(stats.get(k, '') for k in fields),
                              records, status])
        self.file.flush()
        self.totals.update({k: stats[k] for k in fields if k in stats})
        self.totals[status] += 1

    def close(self):
        self.file.close()
