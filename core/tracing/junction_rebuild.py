"""Junction rebuild: redraws crossings that thinning has distorted.

The arms leaving a junction region are fitted with straight lines or arcs,
paired by their angle error and sideways offset, and redrawn through one
common point. A region is left unchanged if any check fails.

Input and output: uint8 arrays, 1 = ink or skeleton, 0 = background.
"""
import numpy as np
import cv2

_N8 = ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1))


def _walk(skel, start, blocked, max_steps, junction):
    """Follow a 1-pixel skeleton from start, away from 'blocked' pixels.
    Stops at an end, at another junction pixel, or after max_steps.
    """
    H, W = skel.shape
    path = [start]
    visited = set(blocked)
    visited.add(start)
    cur = start
    prev_dir = None
    for _ in range(max_steps):
        cands = []
        for dy, dx in _N8:
            r = (cur[0] + dy, cur[1] + dx)
            if (0 <= r[0] < H and 0 <= r[1] < W and skel[r] and r not in visited):
                cands.append(r)
        if not cands:
            return path, 'end'
        if len(cands) > 1 and prev_dir is not None:
            cands.sort(key=lambda r: -((r[0] - cur[0]) * prev_dir[0] + (r[1] - cur[1]) * prev_dir[1]))
        nxt = cands[0]
        visited.update(cands)
        prev_dir = (nxt[0] - cur[0], nxt[1] - cur[1])
        path.append(nxt)
        cur = nxt
        if junction[cur]:
            return path, 'junction'
    return path, 'length'


def _fit_line(points):
    """Principal-axis line fit. Returns (centre, unit direction, max residual)."""
    p = np.asarray(points, float)
    c = p.mean(axis=0)
    u, s, vt = np.linalg.svd(p - c, full_matrices=False)
    d = vt[0]
    res = np.abs((p - c) @ np.array([-d[1], d[0]]))
    return c, d, float(res.max())


def _fit_circle(points):
    """Algebraic circle fit. Returns (centre_row, centre_col, radius, rms)."""
    p = np.asarray(points, float)
    y, x = p[:, 0], p[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    c, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = c[0], c[1]
    r2 = c[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))
    return float(cy), float(cx), r, rms


def rebuild_junctions(skel, ink, dpi, region_factor=1.2, arm_mm=0.7,
                      max_angle_deg=6.0, max_offset_mm=0.1, max_arms=8,
                      min_arc_radius_mm=1.5, max_region_mm=1.2, ink_tolerance_px=1,
                      return_debug=True):
    """Return (new_skeleton, report). Inputs are not modified."""
    skel = (np.asarray(skel) > 0).astype(np.uint8).copy()
    ink = (np.asarray(ink) > 0).astype(np.uint8)
    H, W = skel.shape
    px = dpi / 25.4
    arm_px = max(12, int(round(arm_mm * px)))
    max_offset = max(1.5, max_offset_mm * px)
    cos_tol = float(np.cos(np.radians(max_angle_deg)))
    cos_par = float(np.cos(np.radians(max_angle_deg + 10)))
    min_arc_r = min_arc_radius_mm * px
    max_region = max_region_mm * px

    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    ink_ok = cv2.dilate(ink, np.ones((2 * ink_tolerance_px + 1,) * 2, np.uint8))
    kernel = np.ones((3, 3), np.float32)
    kernel[1, 1] = 0
    count = cv2.filter2D(skel, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    junction = ((skel == 1) & (count >= 3))
    n_cl, labels, stats, cents = cv2.connectedComponentsWithStats(
        junction.astype(np.uint8), connectivity=8)

    report = dict(dpi=int(dpi), arm_px=arm_px, max_offset_px=round(max_offset, 2),
                  max_angle_deg=max_angle_deg, junction_clusters=n_cl - 1)
    if n_cl <= 1:
        report.update(regions=0, rebuilt=0, rejected=0, rejected_by_reason={},
                      rebuilt_details=[], rejected_details=[])
        return skel, report

    skel_pts = np.argwhere(skel == 1)
    radius = np.zeros(n_cl)
    for c in range(1, n_cl):
        x, y, w, h, _ = stats[c]
        cy, cx = cents[c][1], cents[c][0]
        win = 6
        y0, y1 = max(0, int(cy) - win * 4), min(H, int(cy) + win * 4 + 1)
        x0, x1 = max(0, int(cx) - win * 4), min(W, int(cx) + win * 4 + 1)
        sub = (skel[y0:y1, x0:x1] == 1) & ~junction[y0:y1, x0:x1]
        hw = np.median(dist[y0:y1, x0:x1][sub]) if sub.any() else 1.0
        radius[c] = 0.5 * max(w, h) + region_factor * 2 * max(hw, 1.0)
    from scipy.spatial import cKDTree
    centres = np.array([[cents[c][1], cents[c][0]] for c in range(1, n_cl)])
    tree = cKDTree(centres)
    parent = list(range(n_cl - 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    rmax = radius[1:].max()
    lo = centres.copy()
    hi = centres.copy()
    size = np.ones(len(centres), int)
    cand = []
    for a, b in tree.query_pairs(2 * rmax):
        d = float(np.linalg.norm(centres[a] - centres[b]))
        if d < radius[a + 1] + radius[b + 1]:
            cand.append((d, a, b))
    for d, a, b in sorted(cand):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        nlo = np.minimum(lo[ra], lo[rb])
        nhi = np.maximum(hi[ra], hi[rb])
        if float((nhi - nlo).max()) > max_region_mm * px or size[ra] + size[rb] > 6:
            continue
        parent[rb] = ra
        lo[ra], hi[ra], size[ra] = nlo, nhi, size[ra] + size[rb]
    regions = {}
    for k in range(n_cl - 1):
        regions.setdefault(find(k), []).append(k + 1)

    rebuilt, rejected = [], []

    def reject(centre, reason, **extra):
        rejected.append(dict(centre=[int(centre[0]), int(centre[1])], reason=reason, **extra))

    out = skel.copy()
    for cluster_ids in regions.values():
        cc = np.array([[cents[c][1], cents[c][0]] for c in cluster_ids])
        span = float(np.ptp(cc, axis=0).max()) if len(cc) > 1 else 0.0
        big = max(max(stats[c][2], stats[c][3]) for c in cluster_ids)
        if span + big > max_region or len(cluster_ids) > 6:
            reject(cc.mean(axis=0), 'region_too_large')
            continue
        x_, y_, w_, h_ = (stats[cluster_ids[0]][k] for k in range(4))
        cpts = np.vstack([np.argwhere(labels[max(0, int(cc[:, 0].min()) - 50):int(cc[:, 0].max()) + 51,
                                             max(0, int(cc[:, 1].min()) - 50):int(cc[:, 1].max()) + 51] == c)
                          + [max(0, int(cc[:, 0].min()) - 50), max(0, int(cc[:, 1].min()) - 50)]
                          for c in cluster_ids])
        centre = cpts.mean(axis=0)
        r_reg = max(radius[c] + np.linalg.norm(np.array([cents[c][1], cents[c][0]]) - centre)
                    for c in cluster_ids)
        m = int(np.ceil(r_reg + arm_px + 4))
        y0, y1 = max(0, int(centre[0]) - m), min(H, int(centre[0]) + m + 1)
        x0, x1 = max(0, int(centre[1]) - m), min(W, int(centre[1]) + m + 1)
        sk = out[y0:y1, x0:x1]
        jn = junction[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        region = np.zeros(sk.shape, bool)
        for c in cluster_ids:
            cy, cx = cents[c][1], cents[c][0]
            region |= (yy - cy) ** 2 + (xx - cx) ** 2 <= radius[c] ** 2
        if not (sk.astype(bool) & region).any():
            continue
        other = jn & region & ~np.isin(labels[y0:y1, x0:x1], cluster_ids)
        if other.any():
            reject(centre, 'busy_region')
            continue
        inside = sk.astype(bool) & region
        if (inside & (count[y0:y1, x0:x1] == 1)).any() or (inside & (count[y0:y1, x0:x1] == 0)).any():
            reject(centre, 'free_end_inside')
            continue
        border = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        starts = np.argwhere(border & sk.astype(bool) & ~region)
        if len(starts) == 0:
            continue
        grp = np.zeros(sk.shape, np.uint8)
        grp[tuple(starts.T)] = 1
        n_arm, arm_lab = cv2.connectedComponents(grp, connectivity=8)
        if not 4 <= n_arm - 1 <= max_arms:
            reject(centre, f'{n_arm - 1}_arms')
            continue
        blocked = {tuple(p) for p in np.argwhere(inside)}
        arms = []
        ok = True
        for a in range(1, n_arm):
            s = tuple(np.argwhere(arm_lab == a)[0])
            path, why = _walk(sk, s, blocked, arm_px, jn & ~region)
            if len(path) < 0.6 * arm_px:
                ok = False
                reason = 'arm_too_short'
                break
            fit = path[len(path) // 3:]
            c, d, res = _fit_line(fit)
            if np.dot(np.subtract(path[-1], path[0]), d) < 0:
                d = -d
            anchor = path[len(path) // 3]
            straight = res <= max(1.2, 0.03 * len(fit))
            arms.append(dict(path=path, fit=fit, dir=d, centre=c, anchor=anchor,
                             straight=straight))
        if not ok:
            reject(centre, reason)
            continue
        if len(arms) % 2:
            reject(centre, 'odd_number_of_arms', arms=len(arms))
            continue
        n = len(arms)
        cost, shape = {}, {}
        for i in range(n):
            for j in range(i + 1, n):
                ai, aj = arms[i], arms[j]
                di, dj = ai['dir'], aj['dir']
                cos = -float(di @ dj)
                if ai['straight'] and aj['straight'] and cos >= cos_tol:
                    ax = di - dj
                    ax /= np.linalg.norm(ax)
                    nrm = np.array([-ax[1], ax[0]])
                    off = abs(float((aj['centre'] - ai['centre']) @ nrm))
                    if off <= max_offset:
                        cost[(i, j)] = (np.degrees(np.arccos(min(1, cos))) / max_angle_deg
                                        + off / max_offset)
                        shape[(i, j)] = ('line',)
                        continue
                if cos < 0.5:
                    continue
                circ = _fit_circle(ai['fit'] + aj['fit'])
                if circ is None or circ[2] < min_arc_r or circ[3] > 1.0:
                    continue
                cost[(i, j)] = 1.0 + circ[3]
                shape[(i, j)] = ('arc',) + circ

        def match(idx):
            if not idx:
                return 0.0, []
            i, best = idx[0], None
            for j in idx[1:]:
                if (i, j) not in cost:
                    continue
                sub = match([k for k in idx[1:] if k != j])
                if sub is None:
                    continue
                total = cost[(i, j)] + sub[0]
                if best is None or total < best[0]:
                    best = (total, [(i, j)] + sub[1])
            return best

        best = match(list(range(n)))
        if best is None:
            straight = sum(a['straight'] for a in arms)
            reject(centre, 'not_all_arms_pair_up', arms=n, curved_arms=n - straight)
            continue
        pairs = best[1]
        if not any(shape[p][0] == 'line' for p in pairs):
            reject(centre, 'no_straight_line')
            continue
        dirs = [arms[i]['dir'] for i, j in pairs if shape[(i, j)][0] == 'line']
        if any(abs(float(dirs[a] @ dirs[b])) >= cos_par
               for a in range(len(dirs)) for b in range(a + 1, len(dirs))):
            reject(centre, 'parallel_lines')
            continue
        new = sk.copy()
        erase = np.zeros(sk.shape, bool)
        erase |= inside
        for arm in arms:
            k = arm['path'].index(arm['anchor'])
            for p in arm['path'][:k]:
                erase[p] = True
        new[erase] = 0
        drawn = np.zeros(sk.shape, np.uint8)
        line_pairs = [(i, j) for i, j in pairs if shape[(i, j)][0] == 'line']
        common = None
        if len(line_pairs) >= 2:
            A = np.zeros((2, 2))
            bvec = np.zeros(2)
            geo = []
            for i, j in line_pairs:
                pa = np.array(arms[i]['anchor'], float)
                pb = np.array(arms[j]['anchor'], float)
                d = (pb - pa) / max(np.linalg.norm(pb - pa), 1e-9)
                M = np.eye(2) - np.outer(d, d)
                A += M
                bvec += M @ pa
                geo.append((pa, d))
            if abs(np.linalg.det(A)) > 1e-6:
                P = np.linalg.solve(A, bvec)
                hw_here = float(np.median(dist[y0:y1, x0:x1][sk.astype(bool) & ~region]) or 1.0)
                far_line = max(abs(float((P - pa) @ np.array([-d[1], d[0]]))) for pa, d in geo)
                py, px_ = int(round(P[0])), int(round(P[1]))
                if (far_line <= max(2.5, hw_here) and 0 <= py < sk.shape[0]
                        and 0 <= px_ < sk.shape[1] and region[py, px_]):
                    common = P
        for i, j in pairs:
            (ya, xa), (yb, xb) = arms[i]['anchor'], arms[j]['anchor']
            if shape[(i, j)][0] == 'line':
                if common is not None:
                    cy_, cx_ = int(round(common[0])), int(round(common[1]))
                    cv2.line(drawn, (int(xa), int(ya)), (cx_, cy_), 1, 1, lineType=cv2.LINE_8)
                    cv2.line(drawn, (cx_, cy_), (int(xb), int(yb)), 1, 1, lineType=cv2.LINE_8)
                else:
                    cv2.line(drawn, (int(xa), int(ya)), (int(xb), int(yb)), 1, 1, lineType=cv2.LINE_8)
                continue
            _, cy, cx, r, _ = shape[(i, j)]
            ta = np.arctan2(ya - cy, xa - cx)
            tb = np.arctan2(yb - cy, xb - cx)
            dt = (tb - ta + np.pi) % (2 * np.pi) - np.pi
            t = np.linspace(0, 1, max(8, int(abs(dt) * r) + 2))
            ra, rb = np.hypot(ya - cy, xa - cx), np.hypot(yb - cy, xb - cx)
            rr, tt = ra + (rb - ra) * t, ta + dt * t
            pts = np.stack([cx + rr * np.cos(tt), cy + rr * np.sin(tt)], 1)
            cv2.polylines(drawn, [np.round(pts).astype(np.int32)], False, 1, 1,
                          lineType=cv2.LINE_8)
        on_ink = ink_ok[y0:y1, x0:x1].astype(bool)
        if (drawn.astype(bool) & ~on_ink).any():
            reject(centre, 'line_leaves_ink')
            continue
        far = cv2.distanceTransform((drawn == 0).astype(np.uint8), cv2.DIST_L2, 3)
        hw_reg = float(np.median(dist[y0:y1, x0:x1][sk.astype(bool) & ~region]) or 1.0)
        if erase.any() and far[erase].max() > hw_reg + 2:
            reject(centre, 'erased_ink_not_on_lines')
            continue
        new |= drawn
        before = cv2.connectedComponents(sk, connectivity=8)[0]
        after = cv2.connectedComponents(new, connectivity=8)[0]
        if before != after:
            reject(centre, 'connectivity_changed')
            continue
        out[y0:y1, x0:x1] = new
        rebuilt.append(dict(centre=[int(centre[0]), int(centre[1])],
                            lines=sum(shape[p][0] == 'line' for p in pairs),
                            arcs=sum(shape[p][0] == 'arc' for p in pairs),
                            junctions=len(cluster_ids),
                            angle_cost=round(best[0], 2)))
    reasons = {}
    for r in rejected:
        reasons[r['reason']] = reasons.get(r['reason'], 0) + 1
    report.update(regions=len(regions), rebuilt=len(rebuilt), rejected=len(rejected),
                  rejected_by_reason=reasons, rebuilt_details=rebuilt,
                  rejected_details=rejected)
    return out, report


def save_junction_debug(ink, raw, fixed, report, path, half_mm=1.5, max_tiles=80,
                        show_rejected=False):
    """Contact sheet: ink in grey with skeleton before (left) and after (right).
    Green frame = rebuilt; red (optional) = rejected, left unchanged.
    """
    px = report['dpi'] / 25.4
    half = max(20, int(round(half_mm * px)))
    size = 2 * half
    scale = max(1, 240 // size)
    items = [(d, f"rebuilt {d['lines']} lines {d['arcs']} arcs", (0, 160, 0))
             for d in report['rebuilt_details']]
    if show_rejected:
        items += [(d, 'UNCHANGED ' + d['reason'], (0, 0, 220)) for d in report['rejected_details']]
    items = items[:max_tiles]
    if not items:
        return None
    H, W = raw.shape
    tiles = []
    for d, label, frame in items:
        cy, cx = d['centre']
        y0 = min(max(cy - half, 0), max(0, H - size))
        x0 = min(max(cx - half, 0), max(0, W - size))
        pair = []
        for img in (raw, fixed):
            t = np.full((size, size, 3), 255, np.uint8)
            t[ink[y0:y0 + size, x0:x0 + size] > 0] = (205, 205, 205)
            t[img[y0:y0 + size, x0:x0 + size] > 0] = (0, 0, 0)
            pair.append(cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))
        tile = np.hstack([pair[0], np.full((pair[0].shape[0], 6, 3), 128, np.uint8), pair[1]])
        tile = cv2.copyMakeBorder(tile, 26, 6, 6, 6, cv2.BORDER_CONSTANT, value=frame)
        cv2.putText(tile, f"{label} @({cy},{cx})", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    width = max(t.shape[1] for t in tiles)
    height = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, width - t.shape[1],
                                cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    rows = []
    for k in range(0, len(tiles), 4):
        row = tiles[k:k + 4]
        row += [np.full_like(tiles[0], 255)] * (4 - len(row))
        rows.append(np.hstack(row))
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(f'Could not save: {path}')
    return str(path)
