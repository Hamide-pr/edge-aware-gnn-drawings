"""Trace extraction from the skeleton (GPU): skeleton tracing, smoothing,
corner splitting and trace merging.
"""

import numpy as np
from collections import deque
from scipy.signal import savgol_filter

NEIGHBOR_OFFSETS = [
    (-1,  0),
    (-1,  1),
    ( 0,  1),
    ( 1,  1),
    ( 1,  0),
    ( 1, -1),
    ( 0, -1),
    (-1, -1),
]


def _to_binary(img: np.ndarray) -> np.ndarray:
    """Ensure binary 0/1 uint8 image."""
    return (img > 0).astype(np.uint8)


def classify_skeleton_points(skel: np.ndarray):
    """Classify skeleton pixels into endpoints, junctions, and regular points
    based on the number of 8-connected neighbours.
    """
    skel = _to_binary(skel)
    rows, cols = skel.shape
    endpoints = []
    junctions = []
    regulars = []

    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            if skel[r, c] != 1:
                continue

            cnt = 0
            for dr, dc in NEIGHBOR_OFFSETS:
                if skel[r + dr, c + dc] == 1:
                    cnt += 1

            if cnt == 1:
                endpoints.append((r, c))
            elif cnt >= 3:
                junctions.append((r, c))
            else:
                regulars.append((r, c))

    return endpoints, junctions, regulars


def _neighbors_of(r, c, skel: np.ndarray):
    """Yield 8-connected neighbors that are foreground."""
    rows, cols = skel.shape
    for dr, dc in NEIGHBOR_OFFSETS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < rows and 0 <= cc < cols and skel[rr, cc] == 1:
            yield rr, cc


def _follow_trace(start, skel: np.ndarray, visited: np.ndarray):
    """Follow a trace, preferring the straightest continuation when more than one
    unvisited neighbor exists.
    """
    trace = []

    r, c = start
    prev = None

    while True:
        if visited[r, c]:
            break

        visited[r, c] = True
        trace.append((r, c))

        nbrs = [p for p in _neighbors_of(r, c, skel) if not visited[p]]

        if len(nbrs) == 0:
            break

        if len(nbrs) == 1:
            prev = (r, c)
            r, c = nbrs[0]
            continue

        if prev is None:
            next_pt = nbrs[0]
        else:
            prev_vec = np.array([r - prev[0], c - prev[1]], dtype=np.float64)

            best_score = -np.inf
            next_pt = None

            for nb in nbrs:
                vec = np.array([nb[0] - r, nb[1] - c], dtype=np.float64)

                score = np.dot(prev_vec, vec)

                if score > best_score:
                    best_score = score
                    next_pt = nb

        prev = (r, c)
        r, c = next_pt

    return trace


def extract_traces(skel: np.ndarray, min_length: int = 2):
    """Extract ordered pixel traces from a thinned skeleton."""
    skel = _to_binary(skel)
    rows, cols = skel.shape
    visited = np.zeros_like(skel, dtype=bool)

    endpoints, junctions, regulars = classify_skeleton_points(skel)

    traces = []

    for start in endpoints:
        r, c = start
        if visited[r, c]:
            continue
        trace = _follow_trace(start, skel, visited)
        if len(trace) >= min_length:
            traces.append(np.array(trace, dtype=np.float32))

    for r in range(rows):
        for c in range(cols):
            if skel[r, c] == 1 and not visited[r, c]:
                trace = _follow_trace((r, c), skel, visited)
                if len(trace) >= min_length:
                    traces.append(np.array(trace, dtype=np.float32))

    return traces


def smooth_trace(trace: np.ndarray, window: int = 3):
    """Moving-average smoothing of a trace. The end points are kept fixed."""
    L = trace.shape[0]
    if L <= 2 or window < 3:
        return trace.copy()

    if window % 2 == 0:
        window += 1
    half = window // 2

    smoothed = trace.copy()
    weights = np.ones(window, dtype=np.float32)
    weights /= weights.sum()

    for i in range(1, L - 1):
        start = max(0, i - half)
        end = min(L, i + half + 1)
        w = weights[(half - (i - start)):(half + (end - i))]
        segment = trace[start:end]
        smoothed[i] = np.sum(segment * w[:, None], axis=0)

    return smoothed


def smooth_traces(traces, window: int = 3):
    """Apply smoothing to a list of traces."""
    return [smooth_trace(t, window=window) for t in traces]


def _angle_between_vectors(u: np.ndarray, v: np.ndarray) -> float:
    """Angle in degrees between two vectors."""
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu < 1e-8 or nv < 1e-8:
        return 0.0
    dot = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    return float(np.degrees(np.arccos(dot)))


def _local_turn_angles(trace: np.ndarray, k: int = 3) -> np.ndarray:
    """Compute a local turning angle at each point using short neighborhoods
    on both sides of the point.
    """
    trace = np.asarray(trace, dtype=np.float64)
    L = trace.shape[0]
    angles = np.zeros(L, dtype=np.float64)

    if L < 2 * k + 1:
        return angles

    for i in range(k, L - k):
        vin = trace[i] - trace[i - k]
        vout = trace[i + k] - trace[i]
        angles[i] = _angle_between_vectors(vin, vout)

    return angles


def _corner_indices_from_turning_angle(
    angles: np.ndarray,
    angle_threshold: float = 35.0,
    min_dist: int = 8,
) -> list[int]:
    """Detect corner indices from local turning angles."""
    L = len(angles)
    if L < 3:
        return []

    candidates = []
    for i in range(1, L - 1):
        a = angles[i]
        if a < angle_threshold:
            continue
        if a >= angles[i - 1] and a > angles[i + 1]:
            candidates.append(i)

    if not candidates:
        return []

    filtered = []
    last_kept = -min_dist
    for idx in candidates:
        if idx - last_kept >= min_dist:
            filtered.append(idx)
            last_kept = idx

    return filtered


def split_trace_at_corners(
    trace: np.ndarray,
    k: int = 3,
    angle_threshold: float = 35.0,
    min_dist: int = 8,
    min_seg_len: int = 4,
):
    """Split a trace at locally detected turning-angle corners."""
    trace = np.asarray(trace, dtype=np.float64)
    L = trace.shape[0]

    if L < max(2 * min_seg_len, 2 * k + 1):
        return [trace]

    angles = _local_turn_angles(trace, k=k)
    corner_idxs = _corner_indices_from_turning_angle(
        angles,
        angle_threshold=angle_threshold,
        min_dist=min_dist,
    )

    if not corner_idxs:
        return [trace]

    segments = []
    prev = 0
    for idx in corner_idxs:
        if idx + 1 - prev >= min_seg_len:
            segments.append(trace[prev:idx + 1].copy())
            prev = idx

    if L - prev >= min_seg_len:
        segments.append(trace[prev:].copy())

    if not segments:
        return [trace]

    return segments


def split_traces_at_corners(
    traces,
    k: int = 3,
    angle_threshold: float = 35.0,
    min_dist: int = 8,
    min_seg_len: int = 4,
):
    """Apply local turning-angle corner splitting to all traces."""
    new_traces = []
    for tr in traces:
        segs = split_trace_at_corners(
            tr,
            k=k,
            angle_threshold=angle_threshold,
            min_dist=min_dist,
            min_seg_len=min_seg_len,
        )
        new_traces.extend(segs)
    return new_traces


def _outward_tangent(trace: np.ndarray, at_start: bool, k: int = 3) -> np.ndarray:
    """Unit vector pointing outward from a trace endpoint."""
    trace = np.asarray(trace, dtype=np.float64)
    L = trace.shape[0]

    if L < 2:
        return np.zeros(2, dtype=np.float64)

    kk = max(1, min(k, L - 1))

    if at_start:
        v = trace[0] - trace[kk]
    else:
        v = trace[-1] - trace[-1 - kk]

    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(2, dtype=np.float64)

    return v / n


def _continuation_angle_deg(
    tiny: np.ndarray,
    tiny_end_idx: int,
    large: np.ndarray,
    large_end_idx: int,
    tangent_k: int,
) -> float:
    """0 degrees means the tiny trace continues the large trace straight.
    Larger angle means worse continuation.
    """
    t_tiny = _outward_tangent(
        tiny,
        at_start=(tiny_end_idx == 0),
        k=tangent_k,
    )

    t_large = _outward_tangent(
        large,
        at_start=(large_end_idx == 0),
        k=tangent_k,
    )

    if np.linalg.norm(t_tiny) < 1e-12 or np.linalg.norm(t_large) < 1e-12:
        return 180.0

    cos_cont = -float(np.dot(t_tiny, t_large))
    cos_cont = max(-1.0, min(1.0, cos_cont))

    return float(np.degrees(np.arccos(cos_cont)))


def _join_tiny_to_large(
    large: np.ndarray,
    tiny: np.ndarray,
    large_end_idx: int,
    tiny_end_idx: int,
) -> np.ndarray:
    """Join tiny trace to large trace with correct orientation."""
    large = np.asarray(large, dtype=np.float64)
    tiny = np.asarray(tiny, dtype=np.float64)

    if large_end_idx == -1 and tiny_end_idx == 0:
        return np.concatenate([large, tiny[1:]], axis=0)

    elif large_end_idx == -1 and tiny_end_idx == -1:
        return np.concatenate([large, tiny[-2::-1]], axis=0)

    elif large_end_idx == 0 and tiny_end_idx == 0:
        return np.concatenate([tiny[-1:0:-1], large], axis=0)

    else:
        return np.concatenate([tiny[:-1], large], axis=0)


def absorb_tiny_fragments(
    traces,
    max_tiny_length: int = 10,
    snap_tol: float = 2.5,
    multi_candidate_angle_threshold_deg: float = 50.0,
    tangent_k: int = 3,
):
    """Absorb very short trace fragments into nearby longer parent traces."""
    work = [np.asarray(t, dtype=np.float64).copy() for t in traces]
    n_original = len(work)

    tiny_indices = [
        i for i, t in enumerate(work)
        if 2 <= t.shape[0] <= max_tiny_length
    ]

    absorbed = set()
    n_skipped_no_match = 0
    n_skipped_ambiguous = 0
    n_absorbed_single = 0
    n_absorbed_multi = 0

    snap_tol_sq = float(snap_tol) ** 2

    for tiny_i in tiny_indices:
        if tiny_i in absorbed:
            continue

        tiny = work[tiny_i]

        if tiny.shape[0] < 2:
            continue

        candidates = []

        for large_i, large in enumerate(work):
            if large_i == tiny_i or large_i in absorbed:
                continue

            if large.shape[0] <= max_tiny_length:
                continue

            for tiny_end_idx in (0, -1):
                tiny_end = tiny[tiny_end_idx]

                for large_end_idx in (0, -1):
                    large_end = large[large_end_idx]

                    d = tiny_end - large_end
                    dist_sq = float(d[0] * d[0] + d[1] * d[1])

                    if dist_sq <= snap_tol_sq:
                        candidates.append(
                            (large_i, large_end_idx, tiny_end_idx)
                        )

        if not candidates:
            n_skipped_no_match += 1
            continue

        n_at_start = sum(1 for (_, _, tiny_end) in candidates if tiny_end == 0)
        n_at_end = sum(1 for (_, _, tiny_end) in candidates if tiny_end == -1)

        if (n_at_start > 1 and n_at_end == 0) or (n_at_end > 1 and n_at_start == 0):
            n_skipped_ambiguous += 1
            continue

        if len(candidates) == 1:
            chosen = candidates[0]
            n_absorbed_single += 1

        else:
            best_angle = float("inf")
            chosen = None

            for cand in candidates:
                large_i_c, large_end_idx_c, tiny_end_idx_c = cand

                angle = _continuation_angle_deg(
                    tiny=tiny,
                    tiny_end_idx=tiny_end_idx_c,
                    large=work[large_i_c],
                    large_end_idx=large_end_idx_c,
                    tangent_k=tangent_k,
                )

                if angle < best_angle:
                    best_angle = angle
                    chosen = cand

            if chosen is None or best_angle > multi_candidate_angle_threshold_deg:
                n_skipped_ambiguous += 1
                continue

            n_absorbed_multi += 1

        large_i, large_end_idx, tiny_end_idx = chosen

        work[large_i] = _join_tiny_to_large(
            large=work[large_i],
            tiny=tiny,
            large_end_idx=large_end_idx,
            tiny_end_idx=tiny_end_idx,
        )

        absorbed.add(tiny_i)

    new_traces = [
        t for i, t in enumerate(work)
        if i not in absorbed
    ]

    absorbed_lengths = []
    absorbed_centroids = []

    for i in absorbed:
        t_orig = work[i]
        absorbed_lengths.append(int(t_orig.shape[0]))
        c = t_orig.mean(axis=0)
        absorbed_centroids.append((float(c[0]), float(c[1])))

    stats = {
        "n_original": n_original,
        "n_tiny_found": len(tiny_indices),
        "n_absorbed": len(absorbed),
        "n_absorbed_single": n_absorbed_single,
        "n_absorbed_multi": n_absorbed_multi,
        "n_skipped_no_match": n_skipped_no_match,
        "n_skipped_ambiguous": n_skipped_ambiguous,
        "n_remaining": len(new_traces),
        "absorbed_lengths": absorbed_lengths,
        "absorbed_centroids": absorbed_centroids,
    }

    return new_traces, stats


def remove_small_traces(traces, min_points: int = 4):
    """Split traces into kept and small."""
    kept = []
    small = []
    for t in traces:
        if t.shape[0] >= min_points:
            kept.append(t.copy())
        else:
            small.append(t.copy())
    return kept, small


def _trace_endpoints(trace: np.ndarray):
    """Return start and end point of a trace."""
    return trace[0].copy(), trace[-1].copy()


def _point_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _cluster_points(points: np.ndarray, merge_tol: float = 2.5):
    """Cluster points by distance using union-find."""
    N = len(points)
    if N == 0:
        return [], []

    parent = list(range(N))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i, j in _gpu_close_pairs(points, merge_tol):
        union(i, j)

    groups = {}
    for i in range(N):
        r = find(i)
        groups.setdefault(r, []).append(i)

    clusters = list(groups.values())
    centers = [np.mean(points[idxs], axis=0) for idxs in clusters]
    return centers, clusters


def _snap_trace_end(trace: np.ndarray, which: str, target: np.ndarray):
    """Snap one endpoint of a trace to target."""
    out = trace.copy()
    if which == "start":
        out[0] = target
    elif which == "end":
        out[-1] = target
    else:
        raise ValueError("which must be 'start' or 'end'")
    return out


def merge_junctions_and_terminals(
    traces,
    merge_tol: float = 2.5,
    min_points: int = 4,
    bridge_tol: float = 5.0,
):
    """Remove short traces, use them as bridges between nearby end points,
    and merge nearby end points of the remaining traces.
    """
    kept, small = remove_small_traces(traces, min_points=min_points)

    if not kept:
        return traces

    endpoint_refs = []
    endpoint_coords = []

    for ti, tr in enumerate(kept):
        s, e = _trace_endpoints(tr)
        endpoint_refs.append((ti, "start"))
        endpoint_coords.append(s)
        endpoint_refs.append((ti, "end"))
        endpoint_coords.append(e)

    endpoint_coords = np.asarray(endpoint_coords, dtype=np.float64)

    for st in small:
        s_small, e_small = _trace_endpoints(st)

        if len(endpoint_coords) == 0:
            continue

        d_start = np.linalg.norm(endpoint_coords - s_small[None, :], axis=1)
        d_end = np.linalg.norm(endpoint_coords - e_small[None, :], axis=1)

        i_start = int(np.argmin(d_start))
        i_end = int(np.argmin(d_end))

        if d_start[i_start] <= bridge_tol and d_end[i_end] <= bridge_tol:
            ref_a = endpoint_refs[i_start]
            ref_b = endpoint_refs[i_end]

            mid = 0.5 * (endpoint_coords[i_start] + endpoint_coords[i_end])

            ta, wa = ref_a
            tb, wb = ref_b

            kept[ta] = _snap_trace_end(kept[ta], wa, mid)
            kept[tb] = _snap_trace_end(kept[tb], wb, mid)

            endpoint_coords[i_start] = mid
            endpoint_coords[i_end] = mid

    endpoint_refs = []
    endpoint_coords = []

    for ti, tr in enumerate(kept):
        s, e = _trace_endpoints(tr)
        endpoint_refs.append((ti, "start"))
        endpoint_coords.append(s)
        endpoint_refs.append((ti, "end"))
        endpoint_coords.append(e)

    endpoint_coords = np.asarray(endpoint_coords, dtype=np.float64)
    centers, clusters = _cluster_points(endpoint_coords, merge_tol=merge_tol)

    for center, cluster in zip(centers, clusters):
        for idx in cluster:
            ti, which = endpoint_refs[idx]
            kept[ti] = _snap_trace_end(kept[ti], which, center)

    return kept


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < eps:
        return np.zeros_like(v, dtype=np.float64)
    return v / n


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    u = _normalize(u)
    v = _normalize(v)
    if np.linalg.norm(u) < 1e-8 or np.linalg.norm(v) < 1e-8:
        return 180.0
    dot = np.clip(np.dot(u, v), -1.0, 1.0)
    return float(np.degrees(np.arccos(dot)))


def _endpoint_tangent(trace: np.ndarray, which: str, k: int = 3) -> np.ndarray:
    """Local tangent near one endpoint."""
    tr = np.asarray(trace, dtype=np.float64)
    n = len(tr)

    if n < 2:
        return np.array([0.0, 0.0], dtype=np.float64)

    k = max(1, min(k, n - 1))

    if which == "start":
        v = tr[k] - tr[0]
    elif which == "end":
        v = tr[-1] - tr[-1 - k]
    else:
        raise ValueError("which must be 'start' or 'end'")

    return _normalize(v)


def _perpendicular_distance_to_line(point: np.ndarray,
                                    line_point: np.ndarray,
                                    line_dir: np.ndarray) -> float:
    """Distance from point to infinite line defined by line_point + t * line_dir"""
    d = _normalize(line_dir)
    if np.linalg.norm(d) < 1e-8:
        return float("inf")

    w = np.asarray(point, dtype=np.float64) - np.asarray(line_point, dtype=np.float64)
    proj = np.dot(w, d) * d
    perp = w - proj
    return float(np.linalg.norm(perp))


def _merge_pair(t1: np.ndarray, t2: np.ndarray, mode: str) -> np.ndarray:
    """Merge traces with correct orientation and avoid duplicate seam point."""
    if mode == "end_start":
        a = t1
        b = t2
    elif mode == "end_end":
        a = t1
        b = t2[::-1]
    elif mode == "start_start":
        a = t1[::-1]
        b = t2
    elif mode == "start_end":
        a = t1[::-1]
        b = t2[::-1]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if np.linalg.norm(a[-1] - b[0]) < 1e-8:
        return np.vstack([a, b[1:]])
    return np.vstack([a, b])


def _mode_geometry(t1: np.ndarray, t2: np.ndarray, mode: str, tangent_k: int = 3):
    """Return endpoint pair and forward continuation tangents for a candidate merge.
    Tangents are oriented so both should point through the gap in the merged direction.
    """
    if mode == "end_start":
        p1, p2 = t1[-1], t2[0]
        d1 = _endpoint_tangent(t1, "end", k=tangent_k)
        d2 = _endpoint_tangent(t2, "start", k=tangent_k)
    elif mode == "end_end":
        p1, p2 = t1[-1], t2[-1]
        d1 = _endpoint_tangent(t1, "end", k=tangent_k)
        d2 = -_endpoint_tangent(t2, "end", k=tangent_k)
    elif mode == "start_start":
        p1, p2 = t1[0], t2[0]
        d1 = -_endpoint_tangent(t1, "start", k=tangent_k)
        d2 = _endpoint_tangent(t2, "start", k=tangent_k)
    elif mode == "start_end":
        p1, p2 = t1[0], t2[-1]
        d1 = -_endpoint_tangent(t1, "start", k=tangent_k)
        d2 = -_endpoint_tangent(t2, "end", k=tangent_k)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    gap = p2 - p1
    gap_len = float(np.linalg.norm(gap))
    gap_dir = _normalize(gap) if gap_len > 1e-8 else np.zeros(2, dtype=np.float64)

    tang_angle = _angle_deg(d1, d2)
    gap_angle_1 = _angle_deg(d1, gap_dir) if gap_len > 1e-8 else 0.0
    gap_angle_2 = _angle_deg(d2, gap_dir) if gap_len > 1e-8 else 0.0
    perp1 = _perpendicular_distance_to_line(p2, p1, d1)
    perp2 = _perpendicular_distance_to_line(p1, p2, d2)
    perp = max(perp1, perp2)

    return {
        "p1": p1,
        "p2": p2,
        "d1": d1,
        "d2": d2,
        "gap_len": gap_len,
        "tang_angle": tang_angle,
        "gap_angle": max(gap_angle_1, gap_angle_2),
        "perp": perp,
    }


def _collinear_merge_score(geom: dict,
                           dist_thresh: float,
                           perp_thresh: float,
                           w_gap: float = 1.0,
                           w_tang: float = 0.08,
                           w_gapang: float = 0.04,
                           w_perp: float = 1.5) -> float:
    """Merge score; lower is better."""
    gap_term = geom["gap_len"] / max(dist_thresh, 1e-8)
    perp_term = geom["perp"] / max(perp_thresh, 1e-8)

    return (
        w_gap * gap_term
        + w_tang * geom["tang_angle"]
        + w_gapang * geom["gap_angle"]
        + w_perp * perp_term
    )


def _candidate_merge_info(t1: np.ndarray,
                          t2: np.ndarray,
                          mode: str,
                          dist_thresh: float = 6.0,
                          perp_thresh: float = 2.0,
                          tangent_k: int = 3,
                          max_tangent_angle: float = 35.0,
                          max_gap_angle: float = 40.0):
    """Candidate merge information, or None if the merge is clearly wrong."""
    if len(t1) < 2 or len(t2) < 2:
        return None

    geom = _mode_geometry(t1, t2, mode, tangent_k=tangent_k)

    if geom["gap_len"] > dist_thresh:
        return None
    if geom["perp"] > perp_thresh:
        return None
    if geom["tang_angle"] > max_tangent_angle:
        return None
    if geom["gap_angle"] > max_gap_angle:
        return None

    score = _collinear_merge_score(
        geom,
        dist_thresh=dist_thresh,
        perp_thresh=perp_thresh,
    )

    out = dict(geom)
    out["mode"] = mode
    out["score"] = score
    return out


def merge_collinear_traces(traces,
                           dist_thresh: float = 6.0,
                           perp_thresh: float = 2.0,
                           tangent_k: int = 3,
                           min_trace_points: int = 3,
                           max_tangent_angle: float = 35.0,
                           max_gap_angle: float = 40.0,
                           score_thresh: float = 3.2,
                           max_rounds: int = 6):
    """Fast score-based collinear merging using endpoint-neighborhood search."""
    merged = [np.asarray(t, dtype=np.float64).copy() for t in traces]

    def endpoint_records(trace_list):
        recs = []
        for ti, tr in enumerate(trace_list):
            if len(tr) < min_trace_points:
                continue
            recs.append({
                "trace_idx": ti,
                "which": "start",
                "point": tr[0].copy(),
            })
            recs.append({
                "trace_idx": ti,
                "which": "end",
                "point": tr[-1].copy(),
            })
        return recs

    def mode_from_endpoint_pair(w1: str, w2: str):
        if w1 == "end" and w2 == "start":
            return "end_start"
        if w1 == "end" and w2 == "end":
            return "end_end"
        if w1 == "start" and w2 == "start":
            return "start_start"
        if w1 == "start" and w2 == "end":
            return "start_end"
        return None

    round_idx = 0
    changed = True

    while changed and round_idx < max_rounds:
        changed = False
        round_idx += 1

        n = len(merged)
        recs = endpoint_records(merged)

        if len(recs) < 2:
            break

        candidate_pairs = []
        pts = np.asarray([r["point"] for r in recs], dtype=np.float64)

        candidate_pairs = _gpu_close_pairs(
            pts, dist_thresh,
            np.asarray([record["trace_idx"] for record in recs], dtype=np.int32))

        best_for = [None] * n
        best_score = [np.inf] * n

        for a, b in candidate_pairs:
            ra = recs[a]
            rb = recs[b]

            i = ra["trace_idx"]
            j = rb["trace_idx"]

            if i == j:
                continue
            if len(merged[i]) < min_trace_points or len(merged[j]) < min_trace_points:
                continue

            mode_ij = mode_from_endpoint_pair(ra["which"], rb["which"])
            if mode_ij is not None:
                info_ij = _candidate_merge_info(
                    merged[i], merged[j], mode_ij,
                    dist_thresh=dist_thresh,
                    perp_thresh=perp_thresh,
                    tangent_k=tangent_k,
                    max_tangent_angle=max_tangent_angle,
                    max_gap_angle=max_gap_angle,
                )
                if info_ij is not None and info_ij["score"] < best_score[i]:
                    best_score[i] = info_ij["score"]
                    best_for[i] = {
                        "j": j,
                        "mode": mode_ij,
                        "score": info_ij["score"],
                    }

            mode_ji = mode_from_endpoint_pair(rb["which"], ra["which"])
            if mode_ji is not None:
                info_ji = _candidate_merge_info(
                    merged[j], merged[i], mode_ji,
                    dist_thresh=dist_thresh,
                    perp_thresh=perp_thresh,
                    tangent_k=tangent_k,
                    max_tangent_angle=max_tangent_angle,
                    max_gap_angle=max_gap_angle,
                )
                if info_ji is not None and info_ji["score"] < best_score[j]:
                    best_score[j] = info_ji["score"]
                    best_for[j] = {
                        "j": i,
                        "mode": mode_ji,
                        "score": info_ji["score"],
                    }

        used = set()
        new_traces = []

        for i in range(n):
            if i in used:
                continue

            mi = best_for[i]

            if mi is None or mi["score"] > score_thresh:
                new_traces.append(merged[i])
                used.add(i)
                continue

            j = mi["j"]
            if j in used:
                new_traces.append(merged[i])
                used.add(i)
                continue

            mj = best_for[j]
            if mj is None or mj["j"] != i or mj["score"] > score_thresh:
                new_traces.append(merged[i])
                used.add(i)
                continue

            merged_trace = _merge_pair(merged[i], merged[j], mi["mode"])
            new_traces.append(merged_trace)
            used.add(i)
            used.add(j)
            changed = True

        merged = new_traces

    return merged


import cupy as cp


def require_cuda():
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("CUDA GPU required; there is no CPU fallback")
    cp.zeros(1, dtype=cp.uint8)
    cp.cuda.get_current_stream().synchronize()
    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


_CLASSIFY = cp.RawKernel(r'''
extern "C" __global__ void classify(const unsigned char* s, unsigned char* ep,
                                     long long n, int h, int w) {
    long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int r=i/w, c=i%w;
    ep[i]=0;
    if(!s[i] || r==0 || c==0 || r==h-1 || c==w-1) return;
    int count=0;
    for(int dr=-1;dr<=1;dr++) for(int dc=-1;dc<=1;dc++)
        if(dr || dc) count += (s[i+(long long)dr*w+dc]==1);
    ep[i] = (count==1);
}
''', 'classify')


def extract_traces_cuda(skel, min_length=2):
    skel = _to_binary(skel)
    h, w = skel.shape
    device = cp.asarray(skel)
    endpoints_mask = cp.empty_like(device)
    _CLASSIFY(((device.size+255)//256,), (256,),
              (device, endpoints_mask, np.int64(device.size), np.int32(h), np.int32(w)))
    endpoint_indices = cp.asnumpy(cp.flatnonzero(endpoints_mask))
    foreground_indices = cp.asnumpy(cp.flatnonzero(device))
    del device, endpoints_mask
    visited = np.zeros_like(skel, dtype=bool)
    traces = []
    for indices in (endpoint_indices, foreground_indices):
        for flat in indices:
            r, c = divmod(int(flat), w)
            if visited[r, c]:
                continue
            trace = _follow_trace((r, c), skel, visited)
            if len(trace) >= min_length:
                traces.append(np.asarray(trace, dtype=np.float32))
    return traces


def _pack(traces, dtype):
    arrays = [np.asarray(t, dtype=dtype).reshape(-1, 2) for t in traces]
    lengths = np.asarray([len(t) for t in arrays], dtype=np.int64)
    bounds = np.r_[np.int64(0), np.cumsum(lengths)]
    points = np.concatenate(arrays) if bounds[-1] else np.empty((0, 2), dtype=dtype)
    ids = np.repeat(np.arange(len(arrays), dtype=np.int32), lengths)
    return points, bounds, ids


_SMOOTH = cp.RawKernel(r'''
extern "C" __global__ void smooth(const float* p, float* out, const long long* b,
                                  const int* ids, long long n, int window) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    long long lo=b[ids[i]], hi=b[ids[i]+1];
    if(hi-lo<=2 || window<3 || i==lo || i==hi-1) {
        out[2*i]=p[2*i]; out[2*i+1]=p[2*i+1]; return;
    }
    int half=window/2;
    float x=0, y=0, weight=1.0f/window;
    for(long long j=i-half;j<=i+half;j++) if(j>=lo && j<hi) {
        x+=p[2*j]*weight; y+=p[2*j+1]*weight;
    }
    out[2*i]=x; out[2*i+1]=y;
}
''', 'smooth', options=('--fmad=false',))


def smooth_traces_cuda(traces, window=3):
    if window % 2 == 0:
        window += 1
    points, bounds, ids = _pack(traces, np.float32)
    if not len(points):
        return [np.asarray(t).copy() for t in traces]
    p = cp.asarray(points)
    out = cp.empty_like(p)
    _SMOOTH(((len(points)+255)//256,), (256,),
            (p, out, cp.asarray(bounds), cp.asarray(ids), np.int64(len(points)), np.int32(window)))
    result = cp.asnumpy(out)
    return [result[bounds[i]:bounds[i+1]].copy() for i in range(len(traces))]


_ANGLES = cp.RawKernel(r'''
extern "C" __global__ void angles(const double* p, double* out, const long long* b,
                                  const int* ids, long long n, int k) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    out[i]=0;
    long long lo=b[ids[i]], hi=b[ids[i]+1];
    if(i-lo<k || hi-i<=k) return;
    double x=p[2*i]-p[2*(i-k)], y=p[2*i+1]-p[2*(i-k)+1];
    double u=p[2*(i+k)]-p[2*i], v=p[2*(i+k)+1]-p[2*i+1];
    double a=sqrt(x*x+y*y), z=sqrt(u*u+v*v);
    if(a<1e-8 || z<1e-8) return;
    double dot=fmin(1.0,fmax(-1.0,(x*u+y*v)/(a*z)));
    out[i]=acos(dot)*57.2957795130823208768;
}
''', 'angles', options=('--fmad=false',))


def split_traces_at_corners_cuda(traces, k=3, angle_threshold=35.0,
                                min_dist=8, min_seg_len=4):
    points, bounds, ids = _pack(traces, np.float64)
    if not len(points):
        return [np.asarray(t, dtype=np.float64).copy() for t in traces]
    output = cp.zeros(len(points), dtype=cp.float64)
    _ANGLES(((len(points)+255)//256,), (256,),
            (cp.asarray(points), output, cp.asarray(bounds), cp.asarray(ids),
             np.int64(len(points)), np.int32(k)))
    angles = cp.asnumpy(output)
    result = []
    for tid in range(len(traces)):
        lo, hi = bounds[tid:tid+2]
        trace = points[lo:hi]
        length = len(trace)
        if length < max(2*min_seg_len, 2*k+1):
            result.append(trace.copy()); continue
        corners = _corner_indices_from_turning_angle(
            angles[lo:hi], angle_threshold, min_dist)
        if not corners:
            result.append(trace.copy()); continue
        pieces, prev = [], 0
        for idx in corners:
            if idx+1-prev >= min_seg_len:
                pieces.append(trace[prev:idx+1].copy()); prev=idx
        if length-prev >= min_seg_len:
            pieces.append(trace[prev:].copy())
        result.extend(pieces if pieces else [trace.copy()])
    return result


def _gpu_close_pairs(points, distance, owners=None):
    """Batched GPU distances, returning original lexicographic (a,b) order."""
    n = len(points)
    if not n:
        return []
    p = cp.asarray(points, dtype=cp.float64)
    cols = cp.arange(n)[None, :]
    own = cp.asarray(owners) if owners is not None else None
    pairs = []
    for start in range(0, n, 128):
        end = min(n, start+128)
        delta = p[start:end, None, :]-p[None, :, :]
        distances = cp.sqrt(cp.sum(delta*delta, axis=2))
        mask = (distances <= distance) & (cols > cp.arange(start,end)[:,None])
        if own is not None:
            mask &= own[start:end,None] != own[None,:]
        a,b = cp.nonzero(mask)
        ab = cp.asnumpy(cp.stack((a+start,b),axis=1))
        pairs.extend((int(i),int(j)) for i,j in ab)
    return pairs


_PAINT = cp.RawKernel(r'''
extern "C" __global__ void paint(const int* p, const int* ids, int* owners,
                                 long long n, int h, int w) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int r=p[2*i], c=p[2*i+1], id=ids[i]+1;
    for(int dr=-2;dr<=2;dr++) for(int dc=-2;dc<=2;dc++) {
        int rr=r+dr, cc=c+dc;
        if(rr>=0 && cc>=0 && rr<h && cc<w)
            atomicMax(&owners[(long long)rr*w+cc], id);
    }
}
''', 'paint')
_RENDER = cp.RawKernel(r'''
extern "C" __global__ void render(const unsigned char* s, const int* owners,
                                  const unsigned char* colors, unsigned char* out,
                                  long long n) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int id=owners[i];
    for(int c=0;c<3;c++) out[3*i+c]=id ? colors[3*(id-1)+c] : (s[i]==1 ? 255 : 0);
}
''', 'render')


def overlay_cuda(skel, traces, seed=42):
    h,w=skel.shape
    points, bounds, ids = _pack(traces, np.int32)
    rng=np.random.default_rng(seed)
    colors=np.asarray([rng.integers(50,255,size=3) for _ in traces],dtype=np.uint8)
    s=cp.asarray(skel, dtype=cp.uint8)
    owners=cp.zeros((h,w),dtype=cp.int32)
    if len(points):
        _PAINT(((len(points)+255)//256,), (256,),
               (cp.asarray(points),cp.asarray(ids),owners,np.int64(len(points)),np.int32(h),np.int32(w)))
    out=cp.empty((h,w,3),dtype=cp.uint8)
    _RENDER(((s.size+255)//256,), (256,),
            (s,owners,cp.asarray(colors),out,np.int64(s.size)))
    return cp.asnumpy(out)


def coverage_cuda(skel, traces):
    h,w=skel.shape
    points, bounds, ids = _pack(traces,np.int64)
    p=cp.asarray(points)
    if len(points):
        valid=(p[:,0]>=0)&(p[:,0]<h)&(p[:,1]>=0)&(p[:,1]<w)
        p=p[valid]
        covered=int(cp.unique(p[:,0]*w+p[:,1]).size)
    else:
        covered=0
    total=int(cp.count_nonzero(cp.asarray(skel)==1).get())
    ratio=covered/total if total else 0.0
    print(f"coverage: {covered} / {total} = {ratio:.4f}")
    return ratio


extract_traces = extract_traces_cuda
smooth_traces = smooth_traces_cuda
split_traces_at_corners = split_traces_at_corners_cuda
