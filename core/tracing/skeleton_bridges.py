"""Bridge collapse: replaces the short bridge that thinning creates at an oblique
crossing with a single crossing point.

Input and output: uint8 skeleton, 1 = skeleton, 0 = background.
"""
import numpy as np
import cv2

_N8 = ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1))


def collapse_crossing_bridges(skel, dpi, max_bridge_mm=2.5, arm_mm=2.0,
                              max_angle_deg=8.0, max_offset_mm=0.25,
                              clear_mm=0.3):
    """Return (fixed_skeleton, report). The input array is not modified."""
    skel = np.ascontiguousarray(np.asarray(skel) > 0, dtype=np.uint8)
    H, W = skel.shape
    px_per_mm = dpi / 25.4
    max_bridge = max(2, int(round(max_bridge_mm * px_per_mm)))
    arm_len = max(4, int(round(arm_mm * px_per_mm)))
    cos_tol = float(np.cos(np.radians(max_angle_deg)))
    max_offset = max(2.0, max_offset_mm * px_per_mm)
    clear_px = max(3, int(round(clear_mm * px_per_mm)))
    straight_tol = 0.04

    kernel = np.ones((3, 3), np.float32)
    kernel[1, 1] = 0
    count = cv2.filter2D(skel, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    ys, xs = np.nonzero((skel == 1) & (count >= 3))
    del count
    jpix = set(zip(ys.tolist(), xs.tolist()))
    cluster_of, clusters = {}, []
    for p in jpix:
        if p in cluster_of:
            continue
        cid = len(clusters)
        cluster_of[p] = cid
        stack, members = [p], []
        while stack:
            q = stack.pop()
            members.append(q)
            for dy, dx in _N8:
                r = (q[0] + dy, q[1] + dx)
                if r in jpix and r not in cluster_of:
                    cluster_of[r] = cid
                    stack.append(r)
        clusters.append(members)

    def ink(p):
        y, x = p
        return 0 <= y < H and 0 <= x < W and skel[y, x] == 1

    arm_cache = {}

    def arms(cid):
        if cid in arm_cache:
            return arm_cache[cid]
        members = set(clusters[cid])
        starts = set()
        for q in members:
            for dy, dx in _N8:
                r = (q[0] + dy, q[1] + dx)
                if r not in members and ink(r):
                    starts.add(r)
        groups, seen = [], set()
        for s in starts:
            if s in seen:
                continue
            seen.add(s)
            group, stack = [s], [s]
            while stack:
                q = stack.pop()
                for dy, dx in _N8:
                    r = (q[0] + dy, q[1] + dx)
                    if r in starts and r not in seen:
                        seen.add(r)
                        group.append(r)
                        stack.append(r)
            groups.append(group)
        arm_cache[cid] = (members, groups)
        return members, groups

    def walk(group, members, max_steps):
        """Follow an arm outward. Returns (path, other_cluster_or_None)."""
        visited = set(members)
        visited.update(group)
        path, frontier = [group[0]], list(group)
        for _ in range(max_steps):
            cands = []
            for q in frontier:
                for dy, dx in _N8:
                    r = (q[0] + dy, q[1] + dx)
                    if r not in visited and ink(r):
                        cands.append(r)
            if not cands:
                return path, None
            hit = [r for r in cands if r in cluster_of]
            if hit:
                path.append(hit[0])
                return path, cluster_of[hit[0]]
            visited.update(cands)
            path.append(cands[0])
            frontier = [cands[0]]
        return path, None

    def arm_path_and_dir(group, members):
        path, hit = walk(group, members, arm_len)
        if len(path) < 8:
            return path, None
        if hit is None:
            part = path[len(path) // 2:]
        else:
            q = len(path) // 4
            part = path[q:len(path) - q]
        v = np.subtract(part[-1], part[0]).astype(float)
        n = np.hypot(*v)
        if n == 0:
            return path, None
        pts = np.asarray(part, float) - part[0]
        deviation = np.abs(pts[:, 0] * v[1] - pts[:, 1] * v[0]) / n
        if deviation.max() > max(1.5, straight_tol * n):
            return path, None
        return path, v / n

    bridges = {}
    for cid in range(len(clusters)):
        members, groups = arms(cid)
        if len(groups) != 3:
            continue
        for gi, g in enumerate(groups):
            path, other = walk(g, members, max_bridge)
            if other is None or other == cid:
                continue
            key = (min(cid, other), max(cid, other))
            if key not in bridges:
                bridges[key] = (cid, gi, other, path)

    used, collapsed, rejected_details = set(), [], []

    def reject(bridge, reason, **extra):
        cy, cx = bridge[len(bridge) // 2]
        rejected_details.append(dict(centre=[int(cy), int(cx)], reason=reason,
                                     bridge_pixels=len(bridge), **extra))
    for a, ga, b, bridge in bridges.values():
        if a in used or b in used:
            continue
        ma, groups_a = arms(a)
        mb, groups_b = arms(b)
        bset = set(bridge)
        outer_a = [g for i, g in enumerate(groups_a) if i != ga]
        outer_b = [g for g in groups_b if not (set(g) & bset)]
        if len(groups_b) != 3 or len(outer_b) != 2:
            reject(bridge, 'other_junction_not_3_arms', arms=len(groups_b))
            continue
        pa = [arm_path_and_dir(g, ma) for g in outer_a]
        pb = [arm_path_and_dir(g, mb) for g in outer_b]
        dirs = [d for _, d in pa + pb]
        if any(d is None for d in dirs):
            reject(bridge, 'arm_short_or_curved')
            continue
        def measure(i, j):
            """(angle error in degrees, sideways offset in px) between arm i
            at A and arm j at B. A straight line through the bridge has both
            small: opposite directions AND on the same line.
            """
            (path_a, da), (path_b, db) = pa[i], pb[j]
            cos = float(np.clip(-np.dot(da, db), -1, 1))
            axis = da - db
            norm = np.hypot(*axis)
            if norm == 0:
                return 180.0, float('inf')
            axis /= norm
            gap = np.subtract(path_b[-1], path_a[-1]).astype(float)
            offset = abs(axis[0] * gap[1] - axis[1] * gap[0])
            return float(np.degrees(np.arccos(cos))), float(offset)

        best = None
        for pairs in (((0, 0), (1, 1)), ((0, 1), (1, 0))):
            m = [measure(i, j) for i, j in pairs]
            angle = max(v[0] for v in m)
            offset = max(v[1] for v in m)
            if best is None or (angle, offset) < best[1:]:
                best = (pairs, angle, offset)
        pairs, angle, offset = best
        if angle > max_angle_deg:
            reject(bridge, 'not_straight', angle_deg=round(angle, 1),
                   offset_px=round(offset, 1))
            continue
        if offset > max_offset:
            reject(bridge, 'offset_not_same_line', angle_deg=round(angle, 1),
                   offset_px=round(offset, 1))
            continue

        bys, bxs = zip(*bridge)
        y0 = max(0, min(bys) - clear_px - 1); y1 = min(H, max(bys) + clear_px + 2)
        x0 = max(0, min(bxs) - clear_px - 1); x1 = min(W, max(bxs) + clear_px + 2)
        not_bridge = np.ones((y1 - y0, x1 - x0), np.uint8)
        not_bridge[np.array(bys) - y0, np.array(bxs) - x0] = 0
        dist = cv2.distanceTransform(not_bridge, cv2.DIST_L2, 3)
        near = dist <= clear_px

        def outside(p):
            y, x = p
            return not (y0 <= y < y1 and x0 <= x < x1 and near[y - y0, x - x0])

        anchors = []
        for path, _ in pa + pb:
            anchor = next((p for p in path if outside(p)), None)
            anchors.append(anchor)
        if any(p is None for p in anchors):
            reject(bridge, 'arm_inside_clear_zone')
            continue
        window = skel[y0:y1, x0:x1]
        window[near] = 0
        for i, j in pairs:
            (ya, xa), (yb, xb) = anchors[i], anchors[2 + j]
            cv2.line(skel, (int(xa), int(ya)), (int(xb), int(yb)), 1, 1,
                     lineType=cv2.LINE_8)
        _remove_corner_pixels(skel, anchors)
        _remove_orphan_fragments(skel, y0, y1, x0, x1, clear_px)
        cy, cx = bridge[len(bridge) // 2]
        used.update((a, b))
        collapsed.append(dict(centre=[int(cy), int(cx)],
                              bridge_pixels=len(bridge),
                              angle_deg=round(angle, 1),
                              offset_px=round(offset, 1)))

    report = dict(dpi=int(dpi), max_bridge_px=max_bridge, arm_px=arm_len,
                  max_angle_deg=max_angle_deg, max_offset_px=max_offset,
                  junction_clusters=len(clusters),
                  bridge_candidates=len(bridges),
                  collapsed=len(collapsed), rejected=len(rejected_details),
                  rejected_by_reason={r: sum(d['reason'] == r
                                             for d in rejected_details)
                                      for r in sorted({d['reason']
                                                       for d in rejected_details})},
                  collapsed_details=collapsed,
                  rejected_details=rejected_details)
    return skel, report


def save_bridge_debug(raw, fixed, report, path, half_mm=2.0, max_tiles=80):
    """Save a contact sheet: one tile per candidate, raw (left) vs fixed
    (right). Green frame = collapsed, red frame = rejected (reason printed).
    """
    dpi = report['dpi']
    half = max(20, int(round(half_mm * dpi / 25.4)))
    items = ([(d, 'collapsed', (0, 160, 0)) for d in report['collapsed_details']] +
             [(d, d['reason'], (0, 0, 220)) for d in
              sorted(report['rejected_details'],
                     key=lambda d: d.get('angle_deg', 999))])
    items = items[:max_tiles]
    if not items:
        return None
    H, W = raw.shape
    size = 2 * half
    scale = max(1, 240 // size)
    tiles = []
    for d, label, colour in items:
        cy, cx = d['centre']
        y0, x0 = min(max(cy - half, 0), H - size), min(max(cx - half, 0), W - size)
        pair = []
        for img in (raw, fixed):
            t = np.full((size, size, 3), 255, np.uint8)
            t[img[y0:y0 + size, x0:x0 + size] > 0] = (0, 0, 0)
            pair.append(cv2.resize(t, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_NEAREST))
        tile = np.hstack([pair[0], np.full((pair[0].shape[0], 6, 3), 128, np.uint8),
                          pair[1]])
        tile = cv2.copyMakeBorder(tile, 30, 6, 6, 6, cv2.BORDER_CONSTANT, value=colour)
        text = f"{label} @({cy},{cx})"
        if 'angle_deg' in d:
            text += f" a={d['angle_deg']} o={d['offset_px']}"
        cv2.putText(tile, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    width = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, width - t.shape[1],
                                cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for t in tiles]
    cols = 4
    rows = [np.hstack(tiles[i:i + cols] + [np.full_like(tiles[0], 255)] *
                      (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f'Could not save: {path}')
    return path


def _remove_corner_pixels(skel, points):
    """Delete redundant 'L-corner' pixels around the redrawn lines."""
    H, W = skel.shape
    ys, xs = zip(*points)
    y0, y1 = max(1, min(ys) - 2), min(H - 1, max(ys) + 3)
    x0, x1 = max(1, min(xs) - 2), min(W - 1, max(xs) + 3)
    changed = True
    while changed:
        changed = False
        for y, x in zip(*np.nonzero(skel[y0:y1, x0:x1])):
            y += y0
            x += x0
            nb = [(y + dy, x + dx) for dy, dx in _N8 if skel[y + dy, x + dx]]
            if len(nb) != 2:
                continue
            (ya, xa), (yb, xb) = nb
            orth = all(abs(py - y) + abs(px - x) == 1 for py, px in nb)
            if orth and abs(ya - yb) == 1 and abs(xa - xb) == 1:
                skel[y, x] = 0
                changed = True


def _remove_orphan_fragments(skel, y0, y1, x0, x1, clear_px):
    """Delete tiny spur pieces left floating after the clear zone was erased."""
    H, W = skel.shape
    ya, yb = max(0, y0 - clear_px), min(H, y1 + clear_px)
    xa, xb = max(0, x0 - clear_px), min(W, x1 + clear_px)
    region = np.ascontiguousarray(skel[ya:yb, xa:xb])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    h, w = region.shape
    for label in range(1, count):
        x, y, bw, bh, area = stats[label]
        touches_edge = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_edge and area < 2 * clear_px:
            skel[ya:yb, xa:xb][labels == label] = 0
