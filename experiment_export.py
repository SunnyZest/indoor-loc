"""网页和离线压缩包共享 SVG 图表，CSV 可用 metrics.py 复算。"""
import csv
import io
import json
import math
from zipfile import ZipFile, ZIP_DEFLATED

from experiment import evaluate


def chart(summary, kind):
    points = summary['points']
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 300" width="540" height="300" font-family="Arial,Microsoft YaHei,sans-serif" font-size="12" fill="#475569">',
           '<rect width="540" height="300" fill="white"/>']
    def text(x, y, label, color='#475569', anchor='middle'):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}">{label}</text>')

    def line(x, y, x2, y2, color='#e2e8f0', dash='none'):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-dasharray="{dash}"/>')

    if kind == 'errors':
        limit = summary['threshold']
        top = math.ceil(max([limit] + [p.get('mean', 0) for p in points]) * 12) / 10
        def height(v):
            return 200 * v / top
        for i in range(5):
            y = 246 - i * 50
            line(46, y, 523, y)
            text(39, y+4, '%.2f' % (top * i / 4), anchor='end')
        for p in points:
            x = 20 + 53 * p['id']
            text(x, 267, 'P%d' % p['id'])
            if 'mean' in p:
                v = p['mean']
                color = '#94a3b8' if not p['ready'] else ('#2563eb' if v <= limit else '#d97706')
                h = height(v)
                svg.append(f'<rect x="{x-14}" y="{246-h}" width="28" height="{h}" rx="3" fill="{color}"/>')
                text(x, 238-h, '%.3f' % v)
        y = 246-height(limit)
        line(46, y, 523, y, '#dc2626', '5 4')
        text(46, 18, '平均误差（米）', anchor='start')
        text(520, 18, '参考线 %.2f 米' % limit, '#be123c', 'end')
        text(280, 291, '灰色表示样本不足，最终判定按九点等权平均')
    else:
        coords = [p['truth'] for p in points] + [(p['x'], p['y']) for p in points if 'mean' in p]
        xs, ys = zip(*coords)
        scale = min(410 / max(.1, max(xs)-min(xs)), 180 / max(.1, max(ys)-min(ys)))
        def pos(x, y):
            return 270+(x-(max(xs)+min(xs))/2)*scale, 145+(y-(max(ys)+min(ys))/2)*scale
        text(28, 20, '○ 真值', '#2563eb', 'start')
        text(115, 20, '● 测量均值', '#d97706', 'start')
        text(510, 20, 'X 向右，Y 向下（米）', anchor='end')
        for x in sorted(set(xs[:9])):
            u = pos(x, 0)[0]
            line(u, 36, u, 259)
        for y in sorted(set(ys[:9])):
            v = pos(0, y)[1]
            line(40, v, 505, v)
        for p in points:
            x, y = pos(*p['truth'])
            if 'mean' in p:
                u, v = pos(p['x'], p['y'])
                line(x, y, u, v, '#d97706')
                svg.append(f'<circle cx="{u}" cy="{v}" r="4" fill="#d97706"/>')
            svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="none" stroke="#2563eb" stroke-width="2"/>')
            text(x, y+24, 'P%d' % p['id'])
        text(270, 291, '等比例绘制，连线表示均值偏差')
    return ''.join(svg) + '</svg>'


def archive(run):
    summary = evaluate(run)
    output = io.BytesIO()
    with ZipFile(output, 'w', ZIP_DEFLATED) as z:
        def table(name, columns, rows):
            stream = io.StringIO()
            writer = csv.writer(stream)
            writer.writerow(columns.split())
            writer.writerows(rows)
            z.writestr(name, stream.getvalue().encode('utf-8-sig'))

        z.writestr('summary.json', json.dumps(dict(summary, camera=run['camera']),
                                              ensure_ascii=False, indent=2))
        for kind in ('errors', 'positions'):
            z.writestr(kind + '.svg', chart(summary, kind))
        table('groundtruth.csv', 'point_id X Y', ([p['id'], *p['truth']] for p in summary['points']))
        stats, targets, frames = [], [], []
        for p in summary['points']:
            pid = p['id']
            stats.append([pid, *p['truth'], p['total'], p['valid'],
                          p['valid']/p['total'] if p['total'] else None,
                          *[p.get(k) for k in ('x', 'y', 'bias', 'mean', 'p95', 'max')], p['ready'],
                          p.get('filtered', {}).get('mean'), p.get('filtered', {}).get('p95')])
            for r in run['samples'].get(str(pid), []):
                fid = len(frames)+1
                frames.append([fid, r['t'], pid, r['seq'], r['status'], r.get('raw'),
                               r.get('drop_height'), r.get('drop_region'), r.get('drop_projection')])
                if r['status'] == 'ok':
                    targets.append([fid, r['t'], 1, r['u'], r['v'], r['x'], r['y'], r['conf'],
                                    pid, math.hypot(r['x']-p['truth'][0], r['y']-p['truth'][1]),
                                    r.get('track_id'), r.get('fx'), r.get('fy')])
        table('points.csv', 'point_id X Y total valid rate mean_x mean_y bias_m mean_m p95_m max_m ready filtered_mean_m filtered_p95_m', stats)
        table('results.csv', 'frame_id timestamp obj_idx u v x y conf point_id error_m track_id fx fy', targets)
        table('results.frames.csv', 'frame_id timestamp point_id seq status raw drop_height drop_region drop_projection', frames)
    return output.getvalue()


def compare_dual(run, stream):
    """按设备、帧序号和采集时刻精确连接，三个方案使用相同的单人观测。"""
    from metrics import MIN_SAMPLES, point_metrics
    import protocol

    world = protocol.world_hash(run['camera']['world'])
    wanted = {}
    for pid, frames in run['samples'].items():
        for r in frames:
            if r['status'] == 'ok' and 'fx' in r:
                wanted[(r['seq'], round(r['t'], 4))] = (int(pid), r)
    points = {i: dict(raw=[], filtered=[], dual=[]) for i in range(1, 10)}
    for row in csv.DictReader(stream):
        if row['kind'] != 'dual' or row['world_hash'] != world:
            continue
        for src in json.loads(row['sources']):
            if len(src) < 5 or src[0] != run['device']:
                continue
            pair = wanted.pop((src[1], round(src[4], 4)), None)
            if not pair:
                continue
            pid, r = pair
            group = points[pid]
            group['raw'].append((r['x'], r['y']))
            group['filtered'].append((r['fx'], r['fy']))
            group['dual'].append((float(row['x']), float(row['y'])))
    results = []
    for pid, group in points.items():
        n = len(group['raw'])
        item = dict(point_id=pid, n=n, ready=n >= MIN_SAMPLES)
        for name, samples in group.items():
            item[name] = point_metrics(samples, run['truth'][pid-1])['mean'] if n else None
        results.append(item)
    complete = sum(p['ready'] for p in results)
    mean = None
    if complete == 9:
        mean = {k: sum(p[k] for p in results)/9 for k in ('raw','filtered','dual')}
    return dict(complete=complete, mean=mean, points=results)


def comparison_table(data):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, ['point_id', 'n', 'ready', 'raw', 'filtered', 'dual'])
    writer.writeheader()
    writer.writerows(data['points'])
    if data['mean']:
        writer.writerow(dict(point_id='mean_m', **data['mean']))
    return buf.getvalue().encode('utf-8-sig')
