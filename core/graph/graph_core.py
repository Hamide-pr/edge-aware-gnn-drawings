"""Trace geometry, normalisation and the 30 node features (sizes in mm)."""
from __future__ import annotations


import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def load_traces(path):
    path = Path(path)
    traces = []
    for i, t in enumerate(np.load(path, allow_pickle=True)):
        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 2 or t.shape[1] != 2 or (not len(t)) or (not np.isfinite(t).all()):
            raise ValueError(f'Trace {i} is empty or invalid. No trace IDs were dropped/reordered.')
        t = t[np.r_[True, np.any(np.diff(t, axis=0) != 0, axis=1)]]
        traces.append(t)
    if not traces:
        raise ValueError('Input contains no traces')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return (traces, digest)

def length(t):
    return float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum())

def sample(t, n=16):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))]
    if len(t) < 2 or d[-1] < 1e-12:
        return np.repeat(t[:1], n, axis=0)
    keep = np.r_[True, np.diff(d) > 1e-12]
    return np.column_stack([np.interp(np.linspace(0, d[-1], n), d[keep], t[keep, k]) for k in (0, 1)])

def curvatures(points):
    result = np.zeros(len(points), float)
    if len(points) < 3:
        return result
    a, b = (np.diff(points, axis=0)[:-1], np.diff(points, axis=0)[1:])
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(a + b, axis=1)
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    result[1:-1] = np.divide(2 * np.abs(cross), den, out=np.zeros_like(den), where=den > 1e-15)
    result[0] = result[1]
    result[-1] = result[-2]
    return result

def unit(v):
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else np.zeros(2)

def endpoint_topology(traces, tolerance=1e-05):
    records = []
    for i, t in enumerate(traces):
        pts = sample(t, 16)
        curv = curvatures(pts)
        records.append(dict(trace=i, side=0, point=t[0], tangent=unit(pts[0] - pts[1]), curvature=curv[0]))
        if len(t) > 1:
            records.append(dict(trace=i, side=1, point=t[-1], tangent=unit(pts[-1] - pts[-2]), curvature=curv[-1]))
    coords = np.asarray([r['point'] for r in records])
    tree = cKDTree(coords)
    assigned = np.full(len(records), -1, int)
    clusters = []
    for i in range(len(records)):
        if assigned[i] >= 0:
            continue
        members = sorted((j for j in tree.query_ball_point(coords[i], tolerance) if assigned[j] < 0))
        cid = len(clusters)
        assigned[members] = cid
        clusters.append(members)
    counts = np.ones((len(traces), 2), float)
    for cid, members in enumerate(clusters):
        for i in members:
            records[i]['cluster'] = cid
            counts[records[i]['trace'], records[i]['side']] = len(members)
    return (records, clusters, counts)

from dataclasses import dataclass
from typing import Iterable
import numpy as np

@dataclass(frozen=True)
class NormaliseResult:
    traces: list[np.ndarray]
    offset: np.ndarray
    scale: float
    bbox_min: np.ndarray
    bbox_max: np.ndarray

def normalise_traces(traces: Iterable[np.ndarray]) -> NormaliseResult:
    traces_list = [np.asarray(t, dtype=np.float64) for t in traces]
    if not traces_list:
        return NormaliseResult(traces=[], offset=np.zeros(2, dtype=np.float64), scale=1.0, bbox_min=np.zeros(2, dtype=np.float64), bbox_max=np.zeros(2, dtype=np.float64))
    all_pts = np.concatenate(traces_list, axis=0)
    bbox_min = all_pts.min(axis=0)
    bbox_max = all_pts.max(axis=0)
    extent = bbox_max - bbox_min
    extent_max = float(extent.max())
    if extent_max < 1e-12:
        scale = 1.0
    else:
        scale = 1.0 / extent_max
    scaled_extent = extent * scale
    centring = (1.0 - scaled_extent) * 0.5
    out_traces = []
    for tr in traces_list:
        moved = (tr - bbox_min) * scale + centring
        out_traces.append(moved.astype(np.float64))
    return NormaliseResult(traces=out_traces, offset=bbox_min - centring / scale, scale=scale, bbox_min=bbox_min, bbox_max=bbox_max)

def denormalise_point(p: np.ndarray, result: NormaliseResult) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) / result.scale + result.offset

from typing import Iterable
import numpy as np

def resample_polyline(trace: np.ndarray, n: int) -> np.ndarray:
    pts = np.asarray(trace, dtype=np.float64)
    L = pts.shape[0]
    if L == 0:
        return np.zeros((n, 2), dtype=np.float64)
    if L == 1 or n < 2:
        return np.tile(pts[0], (n, 1))
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg_lens.sum())
    if total < 1e-12:
        return np.tile(pts[0], (n, 1))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, total, n)
    out = np.empty((n, 2), dtype=np.float64)
    j = 0
    for i, t in enumerate(targets):
        while j + 1 < L and cum[j + 1] < t:
            j += 1
        if j + 1 >= L:
            out[i] = pts[-1]
            continue
        seg = cum[j + 1] - cum[j]
        if seg < 1e-12:
            out[i] = pts[j]
        else:
            alpha = (t - cum[j]) / seg
            out[i] = (1.0 - alpha) * pts[j] + alpha * pts[j + 1]
    return out

NODE_FEATURE_NAMES = [
    'row0', 'col0', 'row1', 'col1', 'row2', 'col2', 'row3', 'col3',
    'seg_ratio_0', 'seg_ratio_1', 'seg_ratio_2',
    'log_length_mm', 'chord_ratio', 'cos_ang_0', 'cos_ang_1',
    'log_curvature_1', 'log_curvature_2',
    'orientation_cos2', 'orientation_sin2',
    'dist_to_center', 'dist_to_nearest_edge', 'log_local_density',
    'closed_loop', 'log_bbox_row_mm', 'log_bbox_col_mm', 'bbox_elongation',
    'curvature_log_std', 'start_branch_count', 'end_branch_count', 'stroke_width_mm']
NODE_FEATURE_COUNT = len(NODE_FEATURE_NAMES)
EDGE_FEATURE_COUNT = 14
N_SAMPLES = 4
DENSITY_RADIUS_MM = 5.0


def mm_per_pixel(dpi):
    dpi = float(dpi)
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError('Source DPI must be positive')
    return 25.4 / dpi


def stroke_widths_mm(traces, binary_path, mm_per_px, strip=2048, pad=64):
    """Median ink width along each trace, measured on the thinning binary image."""
    import cv2
    image = cv2.imread(str(binary_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f'Binary image not readable: {binary_path}')
    ink = image < 128
    del image
    h, w = ink.shape
    for t in traces:
        if (t[:, 0] < -1).any() or (t[:, 0] > h).any() or (t[:, 1] < -1).any() or (t[:, 1] > w).any():
            raise ValueError('Traces lie outside the binary image: wrong binary/DPI for these traces')
    half = np.zeros((h, w), np.uint8)
    for y0 in range(0, h, strip):
        ya, yb = max(0, y0 - pad), min(h, y0 + strip + pad)
        d = cv2.distanceTransform(ink[ya:yb].astype(np.uint8), cv2.DIST_L2, 5)
        d = np.minimum(np.rint(d * 4), 255).astype(np.uint8)
        half[y0:min(h, y0 + strip)] = d[y0 - ya:y0 - ya + min(strip, h - y0)]
    del ink
    widths = np.zeros(len(traces), np.float64)
    off = 0; total = 0
    for i, t in enumerate(traces):
        n = int(min(2000, max(2, np.ceil(length(t)) + 1)))
        p = np.rint(resample_polyline(t, n)).astype(int)
        p[:, 0] = np.clip(p[:, 0], 0, h - 1); p[:, 1] = np.clip(p[:, 1], 0, w - 1)
        v = half[p[:, 0], p[:, 1]] / 4.0
        off += int((v == 0).sum()); total += len(v)
        widths[i] = max(2.0 * float(np.median(v)) - 1.0, 0.0) * mm_per_px
    info = dict(off_ink_fraction=off / max(total, 1),
                width_mm_p5=float(np.percentile(widths, 5)),
                width_mm_median=float(np.median(widths)),
                width_mm_p95=float(np.percentile(widths, 95)))
    if info['off_ink_fraction'] > .5:
        raise ValueError('Most trace pixels are not on the binary ink: binary does not match traces')
    return widths, info


def _curvature_xp(points, xp, eps=1e-12):
    """Menger curvature at interior samples of (n,k,2) points; ends copied."""
    n, k, _ = points.shape
    out = xp.zeros((n, k), dtype=xp.float64)
    if k < 3:
        return out
    a = points[:, 1:-1] - points[:, :-2]
    b = points[:, 2:] - points[:, 1:-1]
    den = xp.linalg.norm(a, axis=2) * xp.linalg.norm(b, axis=2) * xp.linalg.norm(a + b, axis=2)
    cross = xp.abs(a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0])
    out[:, 1:-1] = xp.where(den > eps, 2 * cross / xp.maximum(den, eps), 0)
    out[:, 0] = out[:, 1]; out[:, -1] = out[:, -2]
    return out


def node_feature_inputs(traces, normalized_traces, mm_per_px):
    """CPU resampling/search inputs shared by the CPU and CUDA paths."""
    norm_pts = np.concatenate(normalized_traces)
    centroid_px = np.asarray([t.mean(axis=0) for t in traces])
    density = np.asarray(cKDTree(centroid_px * mm_per_px).query_ball_point(
        centroid_px * mm_per_px, DENSITY_RADIUS_MM, return_length=True), float) - 1
    return dict(
        samples_norm=np.asarray([resample_polyline(t, N_SAMPLES) for t in normalized_traces]),
        samples_mm=np.asarray([resample_polyline(t, N_SAMPLES) for t in traces]) * mm_per_px,
        dense_mm=np.asarray([sample(t, 16) for t in traces]) * mm_per_px,
        length_mm=np.asarray([length(t) for t in traces]) * mm_per_px,
        spans_mm=np.asarray([np.ptp(t, axis=0) for t in traces]) * mm_per_px,
        centroid_norm=np.asarray([t.mean(axis=0) for t in normalized_traces]),
        low=norm_pts.min(axis=0), high=norm_pts.max(axis=0), density=density,
        closed=np.asarray([len(t) > 2 and np.linalg.norm(t[0] - t[-1]) < 1e-10 for t in traces], float))


def node_feature_math(inputs, branch_counts, widths_mm, xp=np):
    """All node arithmetic; xp = numpy (CPU) or cupy (CUDA) gives identical formulas."""
    g = {k: xp.asarray(v, dtype=xp.float64) for k, v in inputs.items()}
    s = g['samples_mm']; L = g['length_mm']; eps = 1e-12
    n = s.shape[0]
    diffs = s[:, 1:] - s[:, :-1]
    seg = xp.linalg.norm(diffs, axis=2)
    seg_ratio = xp.where(L[:, None] > eps, seg / xp.maximum(L[:, None], eps), 0)
    chord_vec = s[:, -1] - s[:, 0]
    chord = xp.linalg.norm(chord_vec, axis=1)
    chord_ratio = xp.where(L > eps, chord / xp.maximum(L, eps), 0)
    a, b = diffs[:, :-1], diffs[:, 1:]
    den = xp.maximum(xp.linalg.norm(a, axis=2) * xp.linalg.norm(b, axis=2), eps)
    cos_ang = xp.clip(xp.sum(a * b, axis=2) / den, -1, 1)
    curv = xp.log1p(_curvature_xp(s, xp)[:, 1:-1])
    theta = xp.arctan2(chord_vec[:, 0], chord_vec[:, 1])
    has_dir = chord > 1e-6
    orient = xp.stack([xp.where(has_dir, xp.cos(2 * theta), 0), xp.where(has_dir, xp.sin(2 * theta), 0)], 1)
    c = g['centroid_norm']
    centre = xp.linalg.norm(c - 0.5, axis=1)
    edge = xp.minimum(c - g['low'], g['high'] - c).min(axis=1)
    spans = g['spans_mm']
    elong = (spans.max(axis=1) - spans.min(axis=1)) / xp.maximum(spans.sum(axis=1), eps)
    curv_std = xp.std(xp.log1p(_curvature_xp(g['dense_mm'], xp, 1e-15)), axis=1)
    x = xp.column_stack((
        g['samples_norm'].reshape(n, -1), seg_ratio, xp.log1p(L), chord_ratio, cos_ang, curv, orient,
        centre, edge, xp.log1p(g['density']),
        g['closed'], xp.log1p(spans), elong, curv_std,
        xp.asarray(branch_counts, dtype=xp.float64), xp.asarray(widths_mm, dtype=xp.float64)))
    return x.astype(xp.float32)


def build_node_features(traces, normalized_traces, branch_counts, widths_mm, mm_per_px):
    """CPU node features. traces: source pixels; normalized_traces: page-relative."""
    if not traces:
        return np.zeros((0, NODE_FEATURE_COUNT), np.float32), list(NODE_FEATURE_NAMES)
    x = node_feature_math(node_feature_inputs(traces, normalized_traces, mm_per_px),
                          branch_counts, widths_mm, np)
    if x.shape[1] != NODE_FEATURE_COUNT or not np.isfinite(x).all():
        raise ValueError('Invalid node features')
    return x, list(NODE_FEATURE_NAMES)


def load_graph_arrays(node_path,edge_path):
    with np.load(node_path,allow_pickle=False) as f:
        nodes={k:f[k] for k in f.files}
    with np.load(edge_path,allow_pickle=False) as f:
        edges={k:f[k] for k in f.files}
    if str(nodes['source_sha256'].item())!=str(edges['source_sha256'].item()):
        raise ValueError('Node/edge inputs came from different trace files')
    n=len(nodes['features'])
    if n!=int(edges['n_traces']):raise ValueError('Node/edge trace count mismatch')
    if not np.array_equal(nodes['trace_ids'],np.arange(n)):
        raise ValueError('Trace IDs were changed')
    ei,ea=edges['edge_index'],edges['edge_attr']
    if ei.ndim!=2 or ei.shape[0]!=2 or ea.ndim!=2 or ea.shape[0]!=ei.shape[1]:
        raise ValueError('Invalid edge shapes')
    if ei.size and (ei.min()<0 or ei.max()>=n):raise ValueError('Invalid edge trace ID')
    if len(edges['edge_type'])!=ei.shape[1]:raise ValueError('Edge type mismatch')
    if not np.isfinite(nodes['features']).all() or not np.isfinite(ea).all():
        raise ValueError('Non-finite features')
    if nodes['features'].ndim!=2 or nodes['features'].shape[1]!=NODE_FEATURE_COUNT or ea.shape[1]!=EDGE_FEATURE_COUNT:
        raise ValueError(f'Expected {NODE_FEATURE_COUNT} node and {EDGE_FEATURE_COUNT} edge features (rebuild old graphs)')
    if not np.issubdtype(ei.dtype,np.integer) or not np.isin(edges['edge_type'],[0,1,2]).all():
        raise ValueError('Invalid edge index dtype or relation types')
    if (nodes['feature_names'].tolist()!=NODE_FEATURE_NAMES
            or len(edges['edge_feature_names'])!=EDGE_FEATURE_COUNT):
        raise ValueError('Feature names/dimensions differ')
    for key in ['edge_anchor_start','edge_anchor_end']:
        if key in edges and (edges[key].shape!=(ei.shape[1],2) or not np.isfinite(edges[key]).all()):
            raise ValueError('Invalid connection anchors')
    return nodes,edges
