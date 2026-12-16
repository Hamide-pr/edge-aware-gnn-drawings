"""Crossing resolution: splits traces at their intersections, so that crossing
lines become separate traces that share an end point.
"""
from collections import defaultdict
import numpy as np


def _cross(a, b):
    return float(a[0]*b[1]-a[1]*b[0])


def _components(mask):
    """Small local 8-connected patches; no image-processing dependency."""
    labels=np.zeros(mask.shape,np.int32);label=0
    for row,col in zip(*np.nonzero(mask)):
        if labels[row,col]:continue
        label+=1;labels[row,col]=label;stack=[(row,col)]
        while stack:
            r,c=stack.pop()
            for rr in range(max(0,r-1),min(mask.shape[0],r+2)):
                for cc in range(max(0,c-1),min(mask.shape[1],c+2)):
                    if mask[rr,cc] and not labels[rr,cc]:
                        labels[rr,cc]=label;stack.append((rr,cc))
    return labels


def _skeleton_junction(skeleton, endpoint, foot, branch_probe):
    """Require connected original ink plus at least three separate local arms."""
    centre=np.rint(foot).astype(int);radius=5
    lo=np.maximum(centre-radius,0);hi=np.minimum(centre+radius+1,skeleton.shape)
    patch=skeleton[lo[0]:hi[0],lo[1]:hi[1]]
    points=np.column_stack(np.nonzero(patch))
    if len(points)<6:return False
    labels=_components(patch)
    def component_at(point):
        distance=np.linalg.norm(points+lo-point,axis=1)
        j=int(distance.argmin())
        if distance[j]>1.25:return 0
        return int(labels[tuple(points[j])])
    label=component_at(endpoint)
    if not label or component_at(foot)!=label or component_at(branch_probe)!=label:return False
    ink=labels==label
    centres=[]
    for point in points:
        r,c=point
        if labels[r,c]!=label or np.linalg.norm(point+lo-foot)>2.:continue
        degree=int(ink[max(0,r-1):r+2,max(0,c-1):c+2].sum())-1
        if degree>=3:centres.append(point)
    centres.sort(key=lambda point:np.linalg.norm(point+lo-foot))
    rr,cc=np.indices(patch.shape)
    for point in centres:
        distance=np.hypot(rr-point[0],cc-point[1])
        outside=_components(ink&(distance>1.5))
        inner=set(outside[(distance>1.5)&(distance<=2.5)])-{0}
        outer=set(outside[distance>=4.])-{0}
        if len(inner&outer)>=3:return True
    return False


def split_at_intersections(traces, cell_size=8.0, tolerance=1e-7,
                           skeleton=None, contact_distance=2.0):
    """Return (split_traces, report), preserving source IDs in report."""
    if cell_size <= 0 or tolerance <= 0 or contact_distance<0:
        raise ValueError('cell_size/tolerance must be positive and contact_distance nonnegative')
    if skeleton is not None:
        skeleton=np.asarray(skeleton)
        if (skeleton.ndim!=2 or skeleton.dtype.kind not in 'biu' or not skeleton.size
                or skeleton.min()<0 or skeleton.max()>1):
            raise ValueError('skeleton must be a 2D binary array: foreground=1, background=0')
    cleaned = []
    source_ids = []
    for original_id, tr in enumerate(traces):
        t = np.asarray(tr, dtype=np.float64)
        if t.size == 0:
            continue
        if t.ndim != 2 or t.shape[1] != 2 or not np.isfinite(t).all():
            raise ValueError(f'Trace {original_id} must contain finite (row, column) points')
        t = t[np.r_[True, np.any(np.diff(t, axis=0) != 0, axis=1)]]
        cleaned.append(t.copy()); source_ids.append(original_id)

    owners, indices, starts, ends = [], [], [], []
    for tid, t in enumerate(cleaned):
        for k in range(len(t)-1):
            owners.append(tid); indices.append(k)
            starts.append(t[k]); ends.append(t[k+1])
    cuts = [dict() for _ in cleaned]
    junctions = {}
    pair_checks = 0
    contacts=[]
    if starts:
        a = np.asarray(starts); b = np.asarray(ends)
        owner = np.asarray(owners); index = np.asarray(indices)
        low = np.minimum(a,b)-tolerance
        high = np.maximum(a,b)+tolerance
        bins = defaultdict(list)

        def register(i, j, u, v, point):
            key = tuple(np.rint(point/tolerance).astype(np.int64))
            if key not in junctions:
                junctions[key] = {'point': np.asarray(point,float), 'source_trace_ids':set()}
            record = junctions[key]
            for seg, fraction in ((i,u),(j,v)):
                tid = int(owner[seg]); position = float(index[seg]+np.clip(fraction,0.,1.))
                if abs(position-round(position)) < tolerance:
                    position = float(round(position))
                cuts[tid][position] = record['point']
                record['source_trace_ids'].add(source_ids[tid])

        for i in range(len(a)):
            lo = np.floor(low[i]/cell_size).astype(int)
            hi = np.floor(high[i]/cell_size).astype(int)
            cells = [(r,c) for r in range(lo[0],hi[0]+1)
                     for c in range(lo[1],hi[1]+1)]
            possible = set()
            for cell in cells:
                possible.update(bins.get(cell,()))
            if possible:
                candidates = np.fromiter(possible,dtype=int)
                overlap = np.all(high[candidates]>=low[i],axis=1)&np.all(low[candidates]<=high[i],axis=1)
                candidates = candidates[overlap]
                for j in candidates:
                    j = int(j)
                    if owner[i] == owner[j]:
                        if abs(index[i]-index[j])<=1:
                            continue
                        t = cleaned[int(owner[i])]
                        if np.array_equal(t[0],t[-1]) and {int(index[i]),int(index[j])}=={0,len(t)-2}:
                            continue
                    pair_checks += 1
                    p,q = a[i],a[j]; r,s = b[i]-p,b[j]-q
                    rr,ss = float(r@r),float(s@s)
                    if rr == 0 or ss == 0:
                        continue
                    denom = _cross(r,s)
                    if abs(denom) > tolerance*np.sqrt(rr*ss):
                        u = _cross(q-p,s)/denom
                        v = _cross(q-p,r)/denom
                        eps_u = tolerance/np.sqrt(rr)
                        eps_v = tolerance/np.sqrt(ss)
                        if -eps_u<=u<=1+eps_u and -eps_v<=v<=1+eps_v:
                            u=float(np.clip(u,0,1));v=float(np.clip(v,0,1))
                            register(i,j,u,v,0.5*((p+u*r)+(q+v*s)))
                    elif abs(_cross(q-p,r)) <= tolerance*np.sqrt(rr):
                        for seg,other,start,vec,length2 in ((i,j,q,s,ss),(j,i,p,r,rr)):
                            for fraction,pt in ((0.,a[seg]),(1.,b[seg])):
                                position = index[seg]+fraction
                                if position not in (0,len(cleaned[int(owner[seg])])-1):
                                    continue
                                v = float((pt-start)@vec/length2)
                                if 0<=v<=1 and np.linalg.norm(pt-(start+v*vec))<=tolerance:
                                    register(seg,other,fraction,v,pt)
            for cell in cells:
                bins[cell].append(i)

        if skeleton is not None and contact_distance>0:
            end_segments={}
            for seg,(tid,k) in enumerate(zip(owner,index)):
                if k==0:end_segments[(int(tid),0)]=(seg,0.)
                if k==len(cleaned[int(tid)])-2:end_segments[(int(tid),-1)]=(seg,1.)
            for (tid,end),(endpoint_seg,fraction) in sorted(end_segments.items()):
                trace=cleaned[tid]
                if np.array_equal(trace[0],trace[-1]):continue
                position=0. if end==0 else float(len(trace)-1)
                if position in cuts[tid]:continue
                endpoint=trace[end]
                inside=trace[min(3,len(trace)-1)] if end==0 else trace[max(0,len(trace)-4)]
                direction=endpoint-inside;norm=np.linalg.norm(direction)
                if norm<=tolerance:continue
                direction/=norm
                low_cell=np.floor((endpoint-contact_distance)/cell_size).astype(int)
                high_cell=np.floor((endpoint+contact_distance)/cell_size).astype(int)
                nearby=set()
                for r in range(low_cell[0],high_cell[0]+1):
                    for c in range(low_cell[1],high_cell[1]+1):nearby.update(bins.get((r,c),()))
                best_by_trace={}
                for seg in sorted(nearby):
                    target=int(owner[seg])
                    if target==tid:continue
                    delta=b[seg]-a[seg];length2=float(delta@delta)
                    if length2<=tolerance*tolerance:continue
                    unit=delta/np.sqrt(length2)
                    if abs(float(direction@unit))>np.cos(np.deg2rad(15.)):continue
                    along=float(np.clip((endpoint-a[seg])@delta/length2,0,1))
                    target_position=float(index[seg]+along)
                    if not tolerance<target_position<len(cleaned[target])-1-tolerance:continue
                    foot=a[seg]+along*delta;gap=float(np.linalg.norm(foot-endpoint))
                    if not tolerance<gap<=contact_distance:continue
                    if float((foot-endpoint)@direction)<-.25*gap:continue
                    candidate=(gap,seg,along,foot)
                    if target not in best_by_trace or gap<best_by_trace[target][0]:best_by_trace[target]=candidate
                candidates=sorted(best_by_trace.values(),key=lambda item:(item[0],item[1]))
                if not candidates:continue
                gap,seg,along,foot=candidates[0]
                if any(d<=gap+.25 and np.linalg.norm(q-foot)>tolerance for d,_,_,q in candidates[1:]):continue
                branch_probe=endpoint-direction*min(3.,norm)
                if not _skeleton_junction(skeleton,endpoint,foot,branch_probe):continue
                register(endpoint_seg,seg,fraction,along,foot)
                for _,other,v,q in candidates[1:]:
                    if np.linalg.norm(q-foot)<=tolerance:register(endpoint_seg,other,fraction,v,foot)
                contacts.append(dict(source_trace_id=source_ids[tid],target_trace_id=source_ids[int(owner[seg])],
                    endpoint='start' if end==0 else 'end',original_endpoint_rc=endpoint.tolist(),
                    junction_rc=foot.tolist(),displacement_pixels=gap))

    output, parents = [], []
    traces_split = 0
    for tid,t in enumerate(cleaned):
        if len(t)<2 or not cuts[tid]:
            output.append(t.copy()); parents.append(source_ids[tid]); continue
        n = len(t)-1
        entries = sorted(cuts[tid].items())
        unique = []
        for pos,pt in entries:
            if unique and abs(pos-unique[-1][0])<=tolerance:
                continue
            unique.append((pos,pt))
        mapping = dict(unique)
        interior = [(pos,pt) for pos,pt in unique if tolerance<pos<n-tolerance]
        bounds = [(0.,mapping.get(0.,t[0]))]+interior+[(float(n),mapping.get(float(n),t[-1]))]
        pieces = []
        for (start,p),(end,q) in zip(bounds,bounds[1:]):
            middle = t[int(np.floor(start))+1:int(np.ceil(end))]
            piece = np.vstack([p,middle,q])
            piece = piece[np.r_[True,np.any(np.diff(piece,axis=0)!=0,axis=1)]]
            if len(piece):
                pieces.append(piece)
        closed = np.array_equal(t[0],t[-1])
        seam_is_junction = any(pos<=tolerance or pos>=n-tolerance for pos,_ in unique)
        if closed and len(pieces)>1 and not seam_is_junction:
            wrapped = np.vstack([pieces[-1],pieces[0][1:]])
            pieces = [wrapped]+pieces[1:-1]
        traces_split += int(len(pieces)>1)
        output.extend(pieces); parents.extend([source_ids[tid]]*len(pieces))

    report = {
        'input_traces':len(traces), 'output_traces':len(output),
        'input_traces_split':traces_split, 'intersection_count':len(junctions),
        'segment_pairs_checked':pair_checks, 'coordinate_tolerance':tolerance,
        'parent_trace_ids':parents,
        'skeleton_contacts_recovered':len(contacts),'skeleton_contacts':contacts,
        'maximum_contact_distance_pixels':contact_distance if skeleton is not None else 0.,
        'intersections':[{'point_rc':v['point'].tolist(),
                          'source_trace_ids':sorted(v['source_trace_ids'])}
                         for v in junctions.values()],
        'note':'Exact intersections plus optional skeleton-confirmed endpoint contacts. Only validated branch endpoints move; target traces are split at their projections. Existing shared endpoints are also reported.'
    }
    return output,report


def merge_close_junctions(traces, tolerance_px=4.0):
    """Merge crossing points that lie a few pixels apart into ONE junction."""
    work = [np.asarray(t, dtype=np.float64).copy() for t in traces]
    n = len(work)
    tol = float(tolerance_px)

    def length(t):
        return float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum()) if len(t) > 1 else 0.0

    point_id, points, ends = {}, [], []
    for i, t in enumerate(work):
        if len(t) < 2:
            ends.append((None, None))
            continue
        ids = []
        for p in (t[0], t[-1]):
            key = (round(float(p[0]), 6), round(float(p[1]), 6))
            if key not in point_id:
                point_id[key] = len(points)
                points.append(np.array(key))
            ids.append(point_id[key])
        ends.append(tuple(ids))
    degree = np.zeros(len(points), int)
    for a, b in ends:
        if a is not None:
            degree[a] += 1
            degree[b] += 1

    tiny = []
    for i, (a, b) in enumerate(ends):
        if a is None or a == b:
            continue
        if length(work[i]) > tol or degree[a] < 3 or degree[b] < 3:
            continue
        tiny.append((i, a, b))

    parent = list(range(len(points)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    removed, skipped = set(), 0
    for i, a, b in sorted(tiny, key=lambda r: length(work[r[0]])):
        ra, rb = find(a), find(b)
        if ra == rb:
            removed.add(i)
            continue
        members = [p for p in range(len(points)) if find(p) in (ra, rb)]
        pts = np.array([points[p] for p in members])
        if float(np.ptp(pts, axis=0).max()) > 2 * tol:
            skipped += 1
            continue
        parent[rb] = ra
        removed.add(i)

    groups = {}
    for p in range(len(points)):
        groups.setdefault(find(p), []).append(p)
    target = {}
    for members in groups.values():
        if len(members) > 1:
            c = np.mean([points[p] for p in members], axis=0)
            for p in members:
                target[p] = c

    max_shift = 0.0
    for i, (a, b) in enumerate(ends):
        if i in removed or a is None:
            continue
        t = work[i]
        for idx, pid in ((0, a), (-1, b)):
            if pid in target:
                max_shift = max(max_shift, float(np.linalg.norm(t[idx] - target[pid])))
                t[idx] = target[pid]
        keep = np.r_[True, np.any(np.diff(t, axis=0) != 0, axis=1)]
        work[i] = t[keep] if keep.sum() >= 2 else t[[0, -1]]

    kept = [i for i in range(n) if i not in removed]
    report = dict(tolerance_px=tol, input_traces=n, output_traces=len(kept),
                  tiny_pieces_found=len(tiny), tiny_pieces_removed=len(removed),
                  merged_crossings=sum(len(m) > 1 for m in groups.values()),
                  skipped_too_large=skipped, max_endpoint_shift_px=round(max_shift, 2),
                  kept_input_indices=kept)
    return [work[i] for i in kept], report
