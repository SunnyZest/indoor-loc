"""多视角几何融合核心。

与旧版“按置信度标量加权平均”不同，这里把每个视角的观测看成带 2×2 协方差的地面点：
  1. 像素落脚点 (u, v) 的误差经单应矩阵雅可比 J 传播为世界坐标协方差
         Σ = J · diag((σ_px / conf)²) · Jᵀ + σ_calib² · I
     远处/斜视区域的雅可比更大，权重自动降低；
  2. 多个视角的观测使用信息滤波（逆协方差加权最小二乘）融合：
         Λ = Σ Σ_i⁻¹,  x̂ = Λ⁻¹ Σ Σ_i⁻¹ x_i,  Σ̂ = Λ⁻¹
  3. 跨视角关联使用欧氏门限 + 马氏距离门限（联合协方差），再匈牙利一对一匹配；
  4. 支持任意 N 路视角（上限由 config.MAX_VIEWS 控制），两路时输出 kind='dual'，
     ≥3 路输出 kind='multi'。

所有坐标均为统一地面坐标系下的米制坐标。
"""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

import config


def _inv2(M):
    M = np.asarray(M, dtype=np.float64)
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    if not np.isfinite(det) or det <= 1e-12:
        return None
    return np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]], dtype=np.float64) / det


def _clamp_cov(cov):
    cov = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    vals, vecs = np.linalg.eigh(cov)
    lo = float(config.FUSION_MIN_SIGMA_M) ** 2
    hi = float(config.FUSION_MAX_SIGMA_M) ** 2
    vals = np.clip(vals, lo, hi)
    return (vecs * vals) @ vecs.T


def iso_cov(conf=1.0):
    """无单应/无像素坐标时的各向同性协方差；置信度越低方差越大。"""
    c = float(conf) if conf and math.isfinite(conf) else 1.0
    c = max(0.2, min(1.0, c))
    sigma = config.FUSION_FALLBACK_SIGMA_M / c
    sigma = max(config.FUSION_MIN_SIGMA_M, min(config.FUSION_MAX_SIGMA_M, sigma))
    return np.eye(2, dtype=np.float64) * sigma ** 2


class GroundModel:
    """单相机地面单应模型：负责把像素测量误差传播为地面协方差。"""

    def __init__(self, H, image_size=None, pixel_sigma=config.FOOT_PIXEL_SIGMA_PX,
                 calib_sigma=config.CALIB_SIGMA_M):
        H = np.asarray(H, dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all():
            raise ValueError('H 必须是有限的 3x3 矩阵')
        self.H = H
        self.H_inv = np.linalg.inv(H)
        if image_size is not None and len(image_size) >= 2:
            self.image_size = (float(image_size[0]), float(image_size[1]))
        else:
            self.image_size = None
        self.pixel_sigma = float(pixel_sigma)
        self.calib_sigma = float(calib_sigma)

    @classmethod
    def from_hello(cls, hello, pixel_sigma=None):
        """从节点 hello 消息构建；缺少/非法 H 时返回 None（融合回退各向同性）。"""
        H = hello.get('H')
        if H is None:
            return None
        try:
            if pixel_sigma is None:
                pixel_sigma = hello.get('foot_pixel_sigma')
            if pixel_sigma is None:
                pixel_sigma = (config.POSE_PIXEL_SIGMA_PX if hello.get('foot_mode') == 'pose'
                               else config.FOOT_PIXEL_SIGMA_PX)
            return cls(H, image_size=hello.get('image_size'), pixel_sigma=pixel_sigma)
        except Exception:
            return None

    def covariance(self, u, v, conf=1.0, frame_size=None):
        """像素点 (u, v) 在当前帧分辨率下的地面 2×2 协方差。"""
        H = self.H
        sx = sy = 1.0
        if self.image_size and frame_size is not None and len(frame_size) >= 2:
            cw, ch = self.image_size
            if cw > 0 and ch > 0:
                sx = float(frame_size[0]) / cw
                sy = float(frame_size[1]) / ch
                if not np.isfinite(sx) or not np.isfinite(sy) or sx <= 0 or sy <= 0:
                    sx = sy = 1.0
        uu, vv = float(u) / sx, float(v) / sy
        p = H.dot(np.array([uu, vv, 1.0], dtype=np.float64))
        w = p[2]
        if not np.isfinite(p).all() or abs(w) < 1e-9:
            return np.eye(2, dtype=np.float64) * config.FUSION_MAX_SIGMA_M ** 2
        X, Y = p[0] / w, p[1] / w
        # d(X,Y)/d(u,v)，其中 u,v 是运行帧像素；H 接受的是标定分辨率像素 uu=u/sx
        J = np.array([
            [(H[0, 0] - X * H[2, 0]) / w / sx, (H[0, 1] - X * H[2, 1]) / w / sy],
            [(H[1, 0] - Y * H[2, 0]) / w / sx, (H[1, 1] - Y * H[2, 1]) / w / sy],
        ], dtype=np.float64)
        c = float(conf) if conf and math.isfinite(conf) else 1.0
        c = max(0.2, min(1.0, c))
        pix_var = (self.pixel_sigma / c) ** 2
        cov = pix_var * (J @ J.T) + (self.calib_sigma ** 2) * np.eye(2, dtype=np.float64)
        return _clamp_cov(cov)


def fuse_observations(obs):
    """信息滤波融合同一目标的多个观测，返回 (x, y, cov)。"""
    if not obs:
        return 0.0, 0.0, np.eye(2) * config.FUSION_MAX_SIGMA_M ** 2
    if len(obs) == 1:
        o = obs[0]
        cov = o.get('cov')
        cov = _clamp_cov(cov) if cov is not None else iso_cov(o.get('conf', 1.0))
        return float(o['x']), float(o['y']), cov
    Lam = np.zeros((2, 2), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    for o in obs:
        cov = o.get('cov')
        cov = np.asarray(cov, dtype=np.float64) if cov is not None else iso_cov(o.get('conf', 1.0))
        inv = _inv2(cov)
        if inv is None:
            continue
        Lam += inv
        b += inv.dot(np.array([float(o['x']), float(o['y'])], dtype=np.float64))
    cov_f = _inv2(Lam)
    if cov_f is None:
        xs = [float(o['x']) for o in obs]
        ys = [float(o['y']) for o in obs]
        return sum(xs) / len(xs), sum(ys) / len(ys), np.eye(2) * config.FUSION_MAX_SIGMA_M ** 2
    mean = cov_f.dot(b)
    if not np.isfinite(mean).all():
        xs = [float(o['x']) for o in obs]
        ys = [float(o['y']) for o in obs]
        return sum(xs) / len(xs), sum(ys) / len(ys), _clamp_cov(cov_f)
    return float(mean[0]), float(mean[1]), _clamp_cov(cov_f)


def associate_clusters(clusters, rows, gate=config.FUSION_GATE,
                       mahal_gate=config.MAHALANOBIS_GATE):
    """把当前视角的观测按欧氏+马氏门限分配到已有融合簇（匈牙利一对一）。"""
    if not clusters or not rows:
        return []
    cost = np.full((len(clusters), len(rows)), 1e6, dtype=np.float64)
    for i, cl in enumerate(clusters):
        cc = cl.get('cov')
        if cc is None:
            cc = iso_cov(cl.get('conf', 1.0))
        for j, r in enumerate(rows):
            dx = float(r['x']) - float(cl['x'])
            dy = float(r['y']) - float(cl['y'])
            if math.hypot(dx, dy) > gate:
                continue
            rc = r.get('cov')
            if rc is None:
                rc = iso_cov(r.get('conf', 1.0))
            inv_s = _inv2(np.asarray(cc, dtype=np.float64) + np.asarray(rc, dtype=np.float64))
            if inv_s is None:
                continue
            d = np.array([dx, dy], dtype=np.float64)
            m2 = float(d.dot(inv_s).dot(d))
            if m2 <= mahal_gate:
                cost[i, j] = m2
    ri, cj = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(ri, cj) if cost[i, j] < 1e5]


def _rows_for_frame(frame, t, models):
    rows = []
    dt = t - float(frame['t'])
    for i, obj in enumerate(frame.get('objs', []), 1):
        fx = obj.get('fx')
        fy = obj.get('fy')
        base_x = fx if fx is not None else obj['x']
        base_y = fy if fy is not None else obj['y']
        x = float(base_x) + dt * float(obj.get('vx', 0.0) or 0.0)
        y = float(base_y) + dt * float(obj.get('vy', 0.0) or 0.0)
        conf = obj.get('conf')
        if conf is None or not all(math.isfinite(v) for v in (x, y, float(conf))) \
                or not 0 < float(conf) <= 1:
            continue
        conf = float(conf)
        model = models.get(frame['dev']) if models else None
        u, v = obj.get('u'), obj.get('v')
        if model is not None and u is not None and v is not None:
            cov = model.covariance(u, v, conf, frame.get('frame_size'))
        else:
            cov = iso_cov(conf)
        source = [frame['dev'], frame.get('seq'), obj.get('track_id'), i, frame['t']]
        rows.append(dict(x=x, y=y, conf=conf, u=u, v=v, cov=cov, sources=[source]))
    return rows


def _new_cluster(obs):
    x, y, cov = fuse_observations(obs)
    return dict(x=x, y=y, cov=cov, obs=list(obs))


def _refresh_cluster(cl):
    x, y, cov = fuse_observations(cl['obs'])
    cl['x'], cl['y'], cl['cov'] = x, y, cov


def fuse_frames(frames, models=None, t=None, gate=config.FUSION_GATE,
                mahal_gate=config.MAHALANOBIS_GATE):
    """把同一时刻附近的多路帧融合成若干目标观测。

    frames: [{'dev','t','seq','objs':[...],'frame_size':...}, ...]
    models: {dev: GroundModel} 或 None（None 时退化为各向同性协方差）
    返回行字段：x,y,conf,kind,sources,cov,n_views,gap（多视角时）
    """
    if not frames:
        return []
    frames = sorted(frames, key=lambda f: float(f['t']))
    if t is None:
        t = float(frames[0]['t'])
    clusters = []
    for frame in frames:
        rows = _rows_for_frame(frame, float(t), models)
        if not rows:
            continue
        if not clusters:
            for r in rows:
                clusters.append(_new_cluster([r]))
            continue
        pairs = associate_clusters(clusters, rows, gate, mahal_gate)
        used_rows = set()
        for i, j in pairs:
            clusters[i]['obs'].append(rows[j])
            _refresh_cluster(clusters[i])
            used_rows.add(j)
        for j, r in enumerate(rows):
            if j not in used_rows:
                clusters.append(_new_cluster([r]))

    out = []
    for cl in clusters:
        obs = cl['obs']
        n = len(obs)
        kind = 'single' if n == 1 else ('dual' if n == 2 else 'multi')
        row = dict(x=float(cl['x']), y=float(cl['y']),
                   conf=float(max(o['conf'] for o in obs)), kind=kind,
                   sources=[], cov=cl['cov'], n_views=n)
        for o in obs:
            row['sources'].extend(o['sources'])
        if n == 2:
            row['gap'] = math.hypot(obs[0]['x'] - obs[1]['x'], obs[0]['y'] - obs[1]['y'])
        elif n > 2:
            row['gap'] = max(math.hypot(a['x'] - b['x'], a['y'] - b['y'])
                             for ai, a in enumerate(obs) for b in obs[ai + 1:])
        out.append(row)
    return out
