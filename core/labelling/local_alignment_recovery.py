"""Local refinement of the registration and labels for traces on which several
DXF paths coincide.
"""
from collections import Counter
import numpy as np
import cv2
from scipy.spatial import cKDTree
from .geometry_label_recovery import SegmentIndex, trace_samples, _entity_samples, labelling_gpu
from ..label_schema import COINCIDENT_PRIORITY

def _sample(field, xy):
    x = np.clip(xy[:, 0], 0, field.shape[1]-1)
    y = np.clip(xy[:, 1], 0, field.shape[0]-1)
    x0 = x.astype(int); y0 = y.astype(int)
    x1 = np.minimum(x0+1, field.shape[1]-1)
    y1 = np.minimum(y0+1, field.shape[0]-1)
    fx = x-x0; fy = y-y0
    return ((1-fx)*(1-fy)*field[y0,x0] + fx*(1-fy)*field[y0,x1]
            + (1-fx)*fy*field[y1,x0] + fx*fy*field[y1,x1])


def estimate_local_shifts(source, target, traces, unresolved, max_shift=4.0):
    """Fit on alternating spatial cells, validate on the other cells."""
    shifts = np.zeros((len(traces), 2), np.float32)
    records = []
    height, width = target.shape
    for i in np.flatnonzero(unresolved):
        xy = np.asarray(traces[i])[:, ::-1]
        lo = xy.min(0); hi = xy.max(0)
        record = dict(trace_id=int(i), accepted=False, reason='patch_too_large')
        records.append(record)
        if np.max(hi-lo) > 320:
            continue
        centre = (lo+hi)/2
        half = np.maximum((hi-lo)/2+24, 48)
        left, top = np.maximum(np.floor(centre-half), 0).astype(int)
        right, bottom = np.minimum(np.ceil(centre+half)+1, [width,height]).astype(int)
        a = source[top:bottom,left:right] > 32
        b = target[top:bottom,left:right] > 40
        pad = int(np.ceil(max_shift))+3
        if min(a.shape) <= 2*pad:
            record['reason'] = 'patch_too_small'; continue
        da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
        db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
        def points(mask):
            y,x = np.nonzero(mask)
            inside = (x>=pad)&(x<mask.shape[1]-pad)&(y>=pad)&(y<mask.shape[0]-pad)
            p = np.column_stack([x[inside],y[inside]]).astype(float)
            fold = ((p[:,0]//16+p[:,1]//16).astype(int)%2)
            groups = [p[fold==j] for j in (0,1)]
            return [g[np.linspace(0,len(g)-1,min(len(g),1200)).astype(int)] if len(g) else g for g in groups]
        ap = points(a); bp = points(b)
        if min(map(len,ap+bp)) < 40:
            record['reason'] = 'insufficient_surrounding_ink'; continue
        grid=np.array([(dx,dy) for dy in np.arange(-max_shift,max_shift+.01,.5)
                       for dx in np.arange(-max_shift,max_shift+.01,.5)
                       if dx*dx+dy*dy<=max_shift*max_shift],float)
        gpu=labelling_gpu()
        evaluation_grid=np.vstack((grid,np.zeros((1,2))))
        accelerated=(gpu.shift_metrics(da,db,ap,bp,evaluation_grid) if gpu is not None else None)
        lookup={tuple(delta):j for j,delta in enumerate(evaluation_grid)}
        def metrics(shift, fold):
            if accelerated is not None:
                return tuple(float(v) for v in accelerated[lookup[tuple(shift)],fold])
            forward = _sample(db, ap[fold]+shift)
            reverse = _sample(da, bp[fold]-shift)
            loss = .5*(np.minimum(forward,6).mean()+np.minimum(reverse,6).mean())
            support = min(np.mean(forward<=1.5), np.mean(reverse<=1.5))
            return float(loss),float(support)
        candidates = []
        for dx,dy in grid:
            loss,_ = metrics(np.array([dx,dy]),0)
            candidates.append((loss,dx,dy))
        candidates.sort()
        loss,dx,dy = candidates[0]
        delta = np.array([dx,dy])
        before,bs = metrics(np.zeros(2),1)
        after,ss = metrics(delta,1)
        train_before,_ = metrics(np.zeros(2),0)
        alternatives = [c[0] for c in candidates if np.hypot(c[1]-dx,c[2]-dy)>=1.5]
        unique_gap = min(alternatives)-loss if alternatives else 0.
        record.update(dx=float(dx),dy=float(dy),before_loss=before,after_loss=after,
                      before_support=bs,after_support=ss,alternative_loss_gap=float(unique_gap))
        improved=(loss<=.8*train_before and train_before-loss>=.2 and
                  after<=.8*before and before-after>=.2 and ss>=.75 and ss-bs>=.03)
        if np.linalg.norm(delta)<.5:
            record['reason']='no_local_shift_needed'
        elif not improved:
            record['reason']='insufficient_independent_improvement'
        else:
            plausible=[delta.tolist()]
            if unique_gap<.08:
                for candidate_loss,cx,cy in candidates:
                    if candidate_loss>loss+.08: break
                    if cx==dx and cy==dy: continue
                    ca,cs=metrics(np.array([cx,cy]),1)
                    if (candidate_loss<=.8*train_before and train_before-candidate_loss>=.2 and
                        ca<=.8*before and before-ca>=.2 and cs>=.75 and cs-bs>=.03):
                        plausible.append([float(cx),float(cy)])
            shifts[i]=delta
            record.update(accepted=True,candidate_shifts_xy=plausible,
                          reason='multiple_plausible_shifts' if len(plausible)>1 else 'validated_local_shift')
    return shifts,records


MAX_SHIFT = 6.0
NEIGHBOUR_RADIUS = 180.0
COINCIDENCE_EPS = 0.001
TRACE_TOLERANCE = 1.5


def nearest(index, points, tangent, cls, radius, angle=8., exclude_owner=None):
    """Return projections, normal vectors, owners and finite-segment distances."""
    count=len(points)
    distance=np.full(count,np.inf); projected=np.zeros_like(points)
    normals=np.zeros_like(points); owners=np.full(count,-1,int)
    for j,(p,t) in enumerate(zip(points,tangent)):
        ids=index.grid.get(tuple(np.floor(p/index.cell).astype(int)))
        if ids is None: continue
        ids=ids[(index.classes[ids]==cls)&(np.abs(index.unit[ids]@t)>=np.cos(np.deg2rad(angle)))]
        if exclude_owner is not None:ids=ids[index.owners[ids]!=exclude_owner]
        if not len(ids):continue
        u=np.clip(np.sum((p-index.a[ids])*index.delta[ids],axis=1)/index.length2[ids],0,1)
        q=index.a[ids]+u[:,None]*index.delta[ids]
        ds=np.linalg.norm(q-p,axis=1);k=int(ds.argmin());s=ids[k]
        if ds[k]>radius:continue
        distance[j]=ds[k];projected[j]=q[k];owners[j]=index.owners[s]
        normals[j]=[-index.unit[s,1],index.unit[s,0]]
    return distance,projected,normals,owners


def refine_local_alignment(collector,limits,matrix,side,traces,result,class_names):
    """Fit bounded translations from frozen, independent neighbouring anchors."""
    k=len(class_names); lines=collector.work_polylines(limits,matrix,side)
    index=SegmentIndex(lines,MAX_SHIFT,k)
    baseline=result['baseline_labels'].copy(); observations=[];samples={}
    geometric={2,5,6,8,10,11,12,19,20,21}
    for i,trace in enumerate(traces):
        lab=int(baseline[i]);sample=trace_samples(trace)
        if sample is None:continue
        samples[i]=sample
        if lab not in geometric:continue
        cov=np.r_[result['coverage'][i],result['unknown_coverage'][i]]
        if cov[lab]<.9 or cov[lab]-np.max(np.delete(cov,lab))<.2:continue
        p,t=sample
        if np.linalg.norm(np.ptp(p,axis=0))<8:continue
        take=np.linspace(0,len(p)-1,min(24,len(p))).astype(int);p=p[take];t=t[take]
        d,q,n,owners=nearest(index,p,t,lab,MAX_SHIFT)
        if not np.isfinite(d).all() or np.percentile(d,90)>MAX_SHIFT:continue
        owner,hits=Counter(owners.tolist()).most_common(1)[0]
        if hits/len(p)<.9:continue
        alt,_,_,_=nearest(index,p,t,lab,MAX_SHIFT,exclude_owner=owner)
        if np.mean(alt<=d+1.)>.1:continue
        b=np.sum(n*(p-q),axis=1)
        normal=n.mean(0);norm=np.linalg.norm(normal)
        if norm<.9:continue
        normal/=norm;b=np.sum(normal*(p-q),axis=1)
        if np.percentile(b,90)-np.percentile(b,10)>.6:continue
        observations.append((i,owner,p.mean(0),normal,float(np.median(b))))
    shifts=np.zeros((len(traces),2),np.float32);valid=np.zeros(len(traces),bool);records=[]
    if observations:
        centres=np.array([r[2] for r in observations]);tree=cKDTree(centres)
        for i,(p,t) in samples.items():
            ids=[j for j in tree.query_ball_point(p.mean(0),NEIGHBOUR_RADIUS) if observations[j][0]!=i]
            record=dict(trace_id=i,accepted=False,reason='insufficient_independent_anchors');records.append(record)
            if len(ids)<4:continue
            a=np.array([observations[j][3] for j in ids]);b=np.array([observations[j][4] for j in ids])
            if len({observations[j][1] for j in ids})<3:continue
            eig=np.linalg.eigvalsh(a.T@a)
            if eig[0]<.1*eig[-1]:record['reason']='unconstrained_translation';continue
            delta=np.linalg.lstsq(a,b,rcond=None)[0]
            residual=np.abs(a@delta-b)
            if np.percentile(residual,90)>.5 or np.max(residual)>1.:
                record['reason']='neighbouring_anchors_disagree';continue
            stable=True
            for j in range(len(ids)):
                aa=np.delete(a,j,0);bb=np.delete(b,j)
                if np.linalg.matrix_rank(aa)<2 or np.linalg.norm(np.linalg.lstsq(aa,bb,rcond=None)[0]-delta)>.5:
                    stable=False;break
            if not stable:record['reason']='unstable_translation';continue
            if not .4<=np.linalg.norm(delta)<=MAX_SHIFT:
                record['reason']='no_shift_needed_or_shift_too_large';continue
            if np.max(np.linalg.norm(p-p.mean(0),axis=1))>NEIGHBOUR_RADIUS/2:
                record['reason']='trace_spans_multiple_local_regions';continue
            shifts[i]=delta;valid[i]=True
            record.update(accepted=True,reason='independent_anchor_translation',shift_xy=delta.tolist(),
                          anchor_trace_ids=[observations[j][0] for j in ids],residual_p90=float(np.percentile(residual,90)))
            if result['labels'][i]>=0:continue
            d,_=index.distances(p-delta,t,k,TRACE_TOLERANCE,8.)
            cov=np.mean(d<=TRACE_TOLERANCE,axis=0);lab=int(cov[:k].argmax())
            competing=max(np.max(np.delete(cov,lab)),np.max(np.delete(result['coverage'][i],lab)),result['unknown_coverage'][i])
            if cov[lab]>=.98 and competing<.5 and np.mean(d[:,lab])<=.75:
                result['labels'][i]=lab;result['suggested_labels'][i]=lab
                result['scores'][i]=cov[lab];result['margin'][i]=cov[lab]-competing
                result['routes'][i]='anchor_alignment_recovery'
                result['reasons'][i]='Recovered with independent neighbouring vector anchors; review'
                record['label_recovered']=True
    result['anchor_shift_xy']=shifts;result['anchor_shift_validated']=valid
    result['anchor_alignment_diagnostics']=dict(anchor_count=len(observations),traces=records,
        recovered=sum(r.get('label_recovered',False) for r in records),max_shift=MAX_SHIFT,
        neighbourhood_radius=NEIGHBOUR_RADIUS)
    return result


def _centreline_bridges(lines, class_names, max_gap=12.):
    """Join only bounded gaps between exactly collinear centreline primitives."""
    centre=class_names.index('centre_lines');groups={};bridges=[]
    for cls,xy in lines:
        if cls!=centre or len(xy)<2:continue
        delta=xy[-1]-xy[0];length=np.linalg.norm(delta)
        if length<1.:continue
        u=delta/length
        if u[np.argmax(np.abs(u))]<0:u=-u
        normal=np.array([-u[1],u[0]])
        offset=float(xy[0]@normal)
        if np.max(np.abs(xy@normal-offset))>1e-6:continue
        projection=xy@u;lo=int(projection.argmin());hi=int(projection.argmax())
        key=tuple(np.round(np.r_[u,offset],6))
        groups.setdefault(key,[]).append((float(projection[lo]),float(projection[hi]),xy[lo],xy[hi]))
    for pieces in groups.values():
        pieces.sort(key=lambda piece:(piece[0],piece[1]))
        previous=pieces[0]
        for current in pieces[1:]:
            gap=current[0]-previous[1]
            if 1e-6<gap<=max_gap:
                vector=current[2]-previous[3]
                direction=previous[3]-previous[2];direction/=np.linalg.norm(direction)
                perpendicular=abs(vector[0]*direction[1]-vector[1]*direction[0])
                if perpendicular<=COINCIDENCE_EPS/8:
                    bridges.append((centre,np.array([previous[3],current[2]])))
            if current[1]>previous[1]:previous=current
    return list(lines)+bridges,len(bridges)


def _coincidence_samples(trace):
    """Use entity-matching directions without reducing spatial sample density."""
    entity=_entity_samples(trace)
    if entity is None:
        xy=np.asarray(trace,float)[:,::-1]
        if len(xy)<2:return None,25.
        delta=xy[-1]-xy[0];length=np.linalg.norm(delta)
        if length<.05:return None,25.
        points=xy
        tangent=np.tile(delta/length,(len(points),1))
        return (points,tangent),25.
    points,tangent,length=entity
    if length<4.:
        chord=points[-1]-points[0];span=np.linalg.norm(chord)
        if span>=.8*length:tangent=np.tile(chord/span,(len(points),1))
        return (points,tangent),45.
    window=min(4.,max(.5,length/3.))
    return trace_samples(trace,tangent_window=window),25.


def _finite_exact_support(eq, points):
    """Numerical equality, allowing only tiny unmatched endpoint tails."""
    hit=eq<=COINCIDENCE_EPS
    if hit.all():return True
    ids=np.flatnonzero(hit)
    if len(ids)<2 or not hit[ids[0]:ids[-1]+1].all():return False
    arc=np.r_[0.,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
    length=arc[-1]
    if length<.5:return False
    allowance=min(.5,.02*length)
    first,last=ids[0],ids[-1]
    left_step=arc[first]-arc[first-1] if first else 0.
    right_step=arc[last+1]-arc[last] if last+1<len(arc) else 0.
    return (arc[first]<=allowance+left_step and length-arc[last]<=allowance+right_step
            and np.all(eq[:first]<=allowance) and np.all(eq[last+1:]<=allowance))


def _single_label_policy(result, class_count):
    """Choose a draft label from existing finite-entity evidence."""
    n=len(result['labels']);selected=np.full(n,-1,int)
    cov=result.get('entity_coverage');distance=result.get('entity_mean_distance')
    if cov is None or distance is None:return selected
    line_classes={2,5,6,8,10,11,12,19,20,21}
    for i in range(n):
        accepted=int(result['labels'][i])
        if accepted>=0 and accepted!=10:continue
        raster=result['coverage'][i]
        if result['unknown_coverage'][i]>=.1:continue
        if any(raster[c]>=.5 for c in range(class_count) if c not in line_classes):continue
        strong={c for c in line_classes if cov[i,c]>=.98 and distance[i,c]<=.75 and raster[c]>=.85}
        if not strong:continue
        candidates=strong-set().union(*(COINCIDENT_PRIORITY.get(c,set()) for c in strong))
        if candidates.issubset({2,19}):
            ranked=sorted(candidates,key=lambda c:(distance[i,c],c))
            winner=ranked[0]
            if len(ranked)>1 and distance[i,ranked[1]]-distance[i,winner]<.25:continue
        elif len(candidates)==1:winner=next(iter(candidates))
        else:continue
        if accepted==10 and winner not in (2,5):continue
        rivals=[c for c in range(class_count) if c!=winner and not (c==10 and winner in (2,5))
                and cov[i,c]>=.5 and distance[i,c]<=distance[i,winner]+.25]
        if rivals:continue
        if cov.shape[1]>class_count and cov[i,class_count]>=.5:continue
        selected[i]=winner
    return selected


def _short_geometry_context(index, traces, result):
    """Use two frozen endpoint continuations for a tiny ambiguous fragment."""
    ends=[];owners=[];classes=[]
    for j,trace in enumerate(traces):
        lab=int(result['labels'][j])
        if lab not in (2,19):continue
        xy=np.asarray(trace,float)[:,::-1]
        if len(xy)<2 or np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()<4.:continue
        for endpoint in (xy[0],xy[-1]):ends.append(endpoint);owners.append(j);classes.append(lab)
    selected=np.full(len(traces),-1,int)
    if not ends:return selected
    tree=cKDTree(np.asarray(ends));classes=np.asarray(classes);owners=np.asarray(owners)
    for i,trace in enumerate(traces):
        if result['labels'][i]>=0:continue
        xy=np.asarray(trace,float)[:,::-1]
        if len(xy)<2:continue
        length=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
        if not .05<=length<=2.:continue
        if result['unknown_coverage'][i]>=.1:continue
        raster=result['coverage'][i]
        if max((v for c,v in enumerate(raster) if c not in (2,19)),default=0)>=.5:continue
        contacts=[tree.query_ball_point(endpoint,.6) for endpoint in (xy[0],xy[-1])]
        if not all(contacts):continue
        labels=[set(classes[ids].tolist()) for ids in contacts]
        if len(labels[0])!=1 or labels[0]!=labels[1]:continue
        lab=next(iter(labels[0]))
        if raster[lab]<.85:continue
        if len(set(owners[contacts[0]+contacts[1]].tolist()))<2:continue
        tangent=np.tile([1.,0.],(len(xy),1))
        d,_=index.distances(xy,tangent,len(raster),TRACE_TOLERANCE,180.)
        if np.max(d[:,lab])>TRACE_TOLERANCE:continue
        selected[i]=lab
    return selected


def recover_coincident_labels(collector,limits,matrix,side,traces,result,class_names):
    """Resolve exact overlap groups, then recover unambiguous single entities."""
    k=len(class_names);lines=collector.work_polylines(limits,matrix,side)
    lines,bridge_count=_centreline_bridges(lines,class_names)
    index=SegmentIndex(lines,MAX_SHIFT,k);precise_index=None
    policy_selection=_single_label_policy(result,k)
    context_selection=_short_geometry_context(index,traces,result)
    policy_selection=np.where(policy_selection>=0,policy_selection,context_selection)
    selection_reason=np.where(context_selection>=0,'frozen_endpoint_context','finite_entity_policy_selection')
    for i in np.flatnonzero(policy_selection>=0):
        chosen=int(policy_selection[i]);old=int(result['labels'][i])
        result['labels'][i]=chosen;result['suggested_labels'][i]=chosen
        result['routes'][i]=str(selection_reason[i])
        result['scores'][i]=float(result['coverage'][i,chosen]);result['margin'][i]=0.
        result['reasons'][i]+='; selected supported single class independently of multi-label equality'
        if old==10:result['reasons'][i]+='; hatching superseded by geometry/dimension policy'
    targets=np.zeros((len(traces),k),np.uint8);records=[];priority_ids=[]
    rejection=np.full(len(traces),'not_checked',dtype='<U64')
    line_classes={2,5,6,8,10,11,12,19,20,21}
    for i,lab in enumerate(result['labels']):
        if lab>=0:targets[i,lab]=1
    for i,trace in enumerate(traces):
        sample,angle=_coincidence_samples(trace)
        if sample is None:rejection[i]='insufficient_trace_geometry';continue
        original,t=sample
        queries=[original]
        if result['routes'][i]=='local_alignment_recovery' and result['local_shift_validated'][i]:
            queries=[original-result['local_shift_xy'][i]]
        elif result['anchor_shift_validated'][i]:
            queries.append(original-result['anchor_shift_xy'][i])
        verified=None
        for query_id,p in enumerate(queries):
            d,_=index.distances(p,t,k,TRACE_TOLERANCE,angle)
            cov=np.mean(d<=TRACE_TOLERANCE,axis=0)
            candidates=[int(c) for c in np.flatnonzero(cov[:k]>=.98)]
            if not candidates:rejection[i]='insufficient_full_trace_class_support';continue
            accepted=int(result['labels'][i])
            if accepted>=0 and accepted not in candidates:
                rejection[i]='accepted_label_not_supported_by_vectors';continue
            means=d[:,:k].mean(0)
            ordered=sorted(candidates,key=lambda c:(means[c],c))
            references=[accepted] if accepted>=0 else ordered
            groups=[]
            if len(candidates)>1:
                if precise_index is None:
                    fine=collector.work_polylines(limits,matrix,side,COINCIDENCE_EPS/8)
                    fine,_=_centreline_bridges(fine,class_names)
                    precise_index=SegmentIndex(fine,TRACE_TOLERANCE,k)
                for primary in references:
                    dist,q,n,_=nearest(precise_index,p,t,primary,TRACE_TOLERANCE,angle)
                    if not np.isfinite(dist).all():continue
                    reference_t=np.column_stack((n[:,1],-n[:,0]))
                    eq,_=precise_index.distances(q,reference_t,k,.5,.1)
                    group=[c for c in candidates if _finite_exact_support(eq[:,c],q)]
                    if primary in group:groups.append((primary,group))
            primary=references[0]
            group=next((g for ref,g in groups if ref==primary),[primary])
            geometry_family=set(candidates).issubset({2,19})
            if geometry_family:
                primary=accepted if accepted>=0 else ordered[0]
                group=[primary]
            outside=[c for c in candidates if c not in group and not geometry_family]
            if accepted<0 and outside and min(means[c] for c in outside)-means[primary]<.25:
                rejection[i]='DXF_paths_not_coincident_over_whole_trace';continue
            if cov[k]>.1:
                rejection[i]='unknown_vector_competitor';continue
            if accepted<0:
                raster=np.asarray(result['coverage'][i])
                blockers=[c for c in range(k) if c not in group and raster[c]>=.5 and c not in line_classes]
                if blockers or result['unknown_coverage'][i]>=.5:
                    rejection[i]='competing_raster_class';continue
                if means[primary]>.75:
                    rejection[i]='reference_too_distant';continue
                if len(group)==1 and any(cov[c]>=.5 and means[c]-means[primary]<.35 for c in range(k) if c!=primary and not (geometry_family and c in {2,19})):
                    rejection[i]='ambiguous_single_entity';continue
                if np.linalg.norm(np.ptp(p,axis=0))<.5 and len(group)>1:
                    rejection[i]='ambiguous_subpixel_fragment';continue
            verified=(primary,group,query_id);break
        if verified is None:
            if policy_selection[i]>=0:rejection[i]=str(selection_reason[i])
            continue
        primary,group,query_id=verified
        was_unknown=int(result['labels'][i])<0
        if was_unknown:
            result['labels'][i]=primary;result['suggested_labels'][i]=primary
            result['scores'][i]=1.;result['margin'][i]=0.
            result['routes'][i]='coincident_vector_recovery' if len(group)>1 else 'finite_entity_recovery'
        dropped=set().union(*(COINCIDENT_PRIORITY.get(c,set()) for c in group))&set(group)
        if dropped:
            group=[c for c in group if c not in dropped]
            targets[i,list(dropped)]=0
            if int(result['labels'][i]) in dropped:
                primary=min(group);result['labels'][i]=primary;result['suggested_labels'][i]=primary
            applied={c for c in group if COINCIDENT_PRIORITY.get(c,set())&dropped}
            priority_name=('geometry' if 2 in applied else 'dimension' if 5 in applied
                           else 'thread_symbol' if 12 in applied else 'overlap')
            result['routes'][i]='coincident_'+priority_name+'_priority'
            result['reasons'][i]+='; exact-overlap priority removes '+', '.join(class_names[c] for c in sorted(dropped))
            if 2 in applied:priority_ids.append(i)
        targets[i,group]=1
        rejection[i]=(priority_name+'_priority') if dropped else (
            'coincident_labels_assigned' if len(group)>1 else 'single_entity_supported')
        result['reasons'][i]+='; supported finite DXF classes: '+', '.join(class_names[c] for c in group)
        records.append(dict(trace_id=i,class_ids=group,reference_class=primary,query_id=query_id))
    targets=targets.astype(np.int8);targets[~targets.any(1)]=-1
    result['multilabel_targets']=targets
    result['coincident_rejection_reason']=rejection
    result['coincident_label_diagnostics']=dict(multiple_label_traces=int(((targets==1).sum(1)>1).sum()),traces=records,
        geometry_priority_count=len(priority_ids),geometry_priority_trace_ids=priority_ids,
        centreline_gap_bridges=bridge_count,rejection_counts=dict(Counter(rejection.tolist())),
        coincidence_epsilon_work_pixels=COINCIDENCE_EPS,minimum_trace_coverage=.98,
        note='Existing single-label hatching policy is independent of numerical coincidence. Geometry/format and thread/generic symbol priority require exact aligned DXF support. Multiple labels require numerical finite-vector coincidence.')
    return result
