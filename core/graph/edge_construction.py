"""Junction, continuation and context edges and the 14 edge features (sizes in mm)."""
from dataclasses import dataclass, asdict
from itertools import combinations
from collections import Counter
import math
import numpy as np
from scipy.spatial import cKDTree
from .graph_core import sample, curvatures, length, unit, EDGE_FEATURE_COUNT

EDGE_NAMES=['shared_junction','possible_continuation','nearby_context',
    'contact_distance_mm','delta_row_mm','delta_col_mm','perpendicular_offset_mm',
    'continuation_cos','continuation_sin','curvature_log_difference',
    'log_length_ratio','is_collinear','tangents_valid','stroke_width_difference_mm']
assert len(EDGE_NAMES)==EDGE_FEATURE_COUNT
POLICY='strict_continuations_v2'

@dataclass
class EdgeConfig:
    junction_tolerance_px:float=1e-5
    continuation_radius:float=.005
    continuation_max_gap_px:float=64.
    continuation_length_ratio:float=1.25
    continuation_angle_deg:float=10.
    continuation_offset_ratio:float=.12
    continuation_offset_px:float=1.5
    tangent_lookback_px:float=8.
    tangent_min_support_px:float=2.
    tangent_turn_deg:float=15.
    ambiguity_margin:float=.15
    obstacle_clearance_px:float=.75
    max_continuation_neighbors:int=2
    context_radius:float=.03
    max_context_neighbors:int=4
    context_samples:int=12
    context_sample_neighbors:int=64


def _validate(c):
    values=asdict(c)
    if not all(np.isfinite(v) for v in values.values()):raise ValueError('Nonfinite edge settings')
    positive=['junction_tolerance_px','continuation_max_gap_px','continuation_length_ratio',
        'continuation_angle_deg','continuation_offset_ratio','continuation_offset_px',
        'tangent_lookback_px','tangent_min_support_px']
    if any(values[k]<=0 for k in positive):raise ValueError('Positive geometric limits required')
    if c.junction_tolerance_px>1e-3:raise ValueError('Junction tolerance is for numerical coincidence, not proximity snapping')
    if min(c.continuation_radius,c.context_radius,c.ambiguity_margin,c.obstacle_clearance_px)<0:
        raise ValueError('Radii, margin and clearance must be nonnegative')
    if not 0<c.continuation_angle_deg<90 or not 0<c.tangent_turn_deg<90:
        raise ValueError('Direction angles must be between 0 and 90 degrees')
    if c.tangent_lookback_px<c.tangent_min_support_px:raise ValueError('Tangent lookback is too short')
    for name in ['max_continuation_neighbors','max_context_neighbors','context_samples','context_sample_neighbors']:
        if not isinstance(values[name],int) or values[name]<0:raise ValueError('Counts must be nonnegative integers')
    if c.context_samples<3 or c.context_sample_neighbors<1:raise ValueError('Invalid context sampling')


def _local_tangent(trace,side,c):
    t=trace if side==0 else trace[::-1]
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(t,axis=0),axis=1))]
    support=min(c.tangent_lookback_px,float(arc[-1]))
    if support<c.tangent_min_support_px:return None
    distances=np.array([0.,support*.5,support])
    pts=np.column_stack([np.interp(distances,arc,t[:,k]) for k in [0,1]])
    first=unit(pts[0]-pts[1]);second=unit(pts[1]-pts[2])
    if min(np.linalg.norm(first),np.linalg.norm(second))<.5:return None
    if first@second<math.cos(math.radians(c.tangent_turn_deg)):return None
    return unit(pts[0]-pts[2])


class _Obstacles:
    """Spatially indexed polyline segments; test the open proposed gap only."""
    def __init__(self,traces):
        starts=[];ends=[];owners=[]
        for i,t in enumerate(traces):
            a,b=(t[:-1],t[1:]) if len(t)>1 else (t,t)
            starts.extend(a);ends.extend(b);owners.extend([i]*len(a))
        self.a=np.asarray(starts);self.b=np.asarray(ends);self.owners=np.asarray(owners)
        self.mid=(self.a+self.b)/2;self.half=np.linalg.norm(self.b-self.a,axis=1)/2
        self.tree=cKDTree(self.mid);self.maxhalf=float(self.half.max(initial=0))

    def blocked(self,p,q,i,j,clearance):
        delta=q-p;dist=float(np.linalg.norm(delta));direction=delta/dist
        trim=min(.05,dist*.1);a=p+direction*trim;b=q-direction*trim
        ids=np.asarray(self.tree.query_ball_point((a+b)/2,dist/2+self.maxhalf+clearance),dtype=int)
        ids=ids[(self.owners[ids]!=i)&(self.owners[ids]!=j)]
        if not len(ids):return False
        x,y=self.a[ids],self.b[ids]
        keep=np.all(np.maximum(x,y)>=np.minimum(a,b)-clearance,axis=1)&np.all(np.minimum(x,y)<=np.maximum(a,b)+clearance,axis=1)
        x,y=x[keep],y[keep]
        if not len(x):return False
        r=b-a;s=y-x
        cross=lambda v,w:v[...,0]*w[...,1]-v[...,1]*w[...,0]
        den=cross(r,s);valid=np.abs(den)>1e-12
        t=np.divide(cross(x-a,s),den,out=np.zeros(len(x)),where=valid)
        u=np.divide(cross(x-a,r),den,out=np.zeros(len(x)),where=valid)
        if np.any(valid&(t>=0)&(t<=1)&(u>=0)&(u<=1)):return True
        def point_segment_distance(p,a,b):
            v=b-a;vv=np.sum(v*v,axis=-1)
            numerator=np.sum((p-a)*v,axis=-1)
            t=np.clip(np.divide(numerator,vv,out=np.zeros_like(numerator,dtype=float),where=vv>1e-15),0,1)
            return np.linalg.norm(p-(a+t[...,None]*v),axis=-1)
        distances=np.minimum.reduce([point_segment_distance(x,a,b),point_segment_distance(y,a,b),
            point_segment_distance(a,x,y),point_segment_distance(b,x,y)])
        return bool(np.any(distances<=clearance))


def edge_attribute_inputs(rows,centers,lengths,widths):
    """Directed (both ways) CPU arrays for the shared attribute formulas."""
    directed=[(et,a,b) for et,a,b,_ in rows for a,b in ((a,b),(b,a))]
    get=lambda f,dt=float:np.asarray([f(et,a,b) for et,a,b in directed],dt)
    return dict(types=get(lambda et,a,b:et,np.int64),ii=get(lambda et,a,b:a['trace'],np.int64),
        jj=get(lambda et,a,b:b['trace'],np.int64),
        pa=get(lambda et,a,b:a['point']).reshape(-1,2),pb=get(lambda et,a,b:b['point']).reshape(-1,2),
        ta=get(lambda et,a,b:a['tangent']).reshape(-1,2),tb=get(lambda et,a,b:b['tangent']).reshape(-1,2),
        ka=get(lambda et,a,b:a['curvature']),kb=get(lambda et,a,b:b['curvature']),
        centers=np.asarray(centers,float),lengths=np.asarray(lengths,float),widths=np.asarray(widths,float))


def edge_attribute_math(g,mm_per_px,xp=np):
    """14 edge features; xp = numpy (CPU) or cupy (CUDA)."""
    g={k:xp.asarray(v) for k,v in g.items()}
    if not len(g['types']):return xp.empty((0,EDGE_FEATURE_COUNT),dtype=xp.float32)
    ii,jj,ta,tb=g['ii'],g['jj'],g['ta'],g['tb']
    delta=(g['pb']-g['pa'])*mm_per_px
    displacement=(g['centers'][jj]-g['centers'][ii])*mm_per_px
    valid=(xp.linalg.norm(ta,axis=1)>.5)&(xp.linalg.norm(tb,axis=1)>.5)
    cosine=xp.where(valid,xp.clip(-xp.sum(ta*tb,axis=1),-1,1),0)
    sine=xp.where(valid,xp.sqrt(xp.maximum(0,1-cosine*cosine)),0)
    perp=xp.where(valid,.5*(xp.abs(ta[:,0]*delta[:,1]-ta[:,1]*delta[:,0])+
                            xp.abs(tb[:,0]*delta[:,1]-tb[:,1]*delta[:,0])),0)
    distance=xp.linalg.norm(delta,axis=1)
    curvature=xp.abs(xp.log1p(g['ka']/mm_per_px)-xp.log1p(g['kb']/mm_per_px))
    L=g['lengths']*mm_per_px
    ratio=xp.log((L[jj]+1e-8)/(L[ii]+1e-8))
    aligned=valid&(cosine>=math.cos(math.radians(15)))&(perp<=xp.maximum(1e-8,.25*distance))
    width=xp.abs(g['widths'][jj]-g['widths'][ii])
    t=g['types']
    return xp.column_stack((t==0,t==1,t==2,distance,displacement,perp,cosine,sine,
                            curvature,ratio,aligned,valid,width)).astype(xp.float32)


def build_edges(traces,endpoints,clusters,scale,config=None,*,mm_per_px,widths_mm,use_gpu=False):
    """scale: page normalisation (search radii only). mm_per_px, widths_mm: features."""
    c=config or EdgeConfig();_validate(c)
    if not traces or scale<=0 or not np.isfinite(scale):raise ValueError('Nonempty traces and positive scale required')
    if not np.isfinite(mm_per_px) or mm_per_px<=0:raise ValueError('Positive mm_per_px required')
    if len(widths_mm)!=len(traces):raise ValueError('One stroke width per trace required')
    n=len(traces);centers=np.array([sample(t,16).mean(axis=0) for t in traces])
    lengths=np.array([length(t) for t in traces]);closed=np.array([len(t)>2 and np.array_equal(t[0],t[-1]) for t in traces])
    rows=[];used=set();diag=Counter({key:0 for key in [
        'continuation_pairs_within_global_cap','skipped_same_trace','skipped_existing_junction',
        'rejected_closed_loop','rejected_nonterminal_endpoint','rejected_short_or_unstable_tangent',
        'rejected_local_gap_limit','rejected_direction_or_offset','rejected_obstructed_gap',
        'pairs_after_terminal_filter','pairs_after_stable_tangent_filter',
        'pairs_after_local_gap_filter','pairs_after_direction_filter','pairs_after_obstacle_filter',
        'rejected_ambiguous_match','rejected_not_mutual_best','rejected_trace_neighbor_limit']})
    for cid,members in enumerate(clusters):
        selected={}
        for u,v in combinations(members,2):
            a,b=endpoints[u],endpoints[v]
            if a['trace']==b['trace']:continue
            d=float(np.linalg.norm(a['point']-b['point']))
            if d>c.junction_tolerance_px:diag['junction_pair_outside_tolerance']+=1;continue
            if a['trace']>b['trace']:a,b=b,a
            key=(a['trace'],b['trace'])
            if key not in selected or d<selected[key][0]:selected[key]=(d,a,b)
        for key,(_,a,b) in sorted(selected.items()):rows.append((0,a,b,cid));used.add(key)
    records=[]
    for e in endpoints:
        local=_local_tangent(traces[e['trace']],e['side'],c)
        records.append({**e,'local_tangent':local})
    radius=min(c.continuation_radius/scale,c.continuation_max_gap_px)
    pairs=sorted(cKDTree(np.asarray([e['point'] for e in records])).query_pairs(radius)) if radius and c.max_continuation_neighbors else []
    obstacles=_Obstacles(traces) if pairs else None
    diag['effective_search_radius_px']=float(radius)
    diag['eligible_terminal_endpoints']=sum(not closed[r['trace']] and len(clusters[r['cluster']])==1 and r['local_tangent'] is not None for r in records)
    candidates=[];incident={};terminal_gaps=[]
    for u,v in pairs:
        diag['continuation_pairs_within_global_cap']+=1
        a,b=records[u],records[v];i,j=a['trace'],b['trace']
        if i==j:diag['skipped_same_trace']+=1;continue
        if (min(i,j),max(i,j)) in used:diag['skipped_existing_junction']+=1;continue
        if closed[i] or closed[j]:diag['rejected_closed_loop']+=1;continue
        if len(clusters[a['cluster']])!=1 or len(clusters[b['cluster']])!=1:
            diag['rejected_nonterminal_endpoint']+=1;continue
        diag['pairs_after_terminal_filter']+=1
        if a['local_tangent'] is None or b['local_tangent'] is None:
            diag['rejected_short_or_unstable_tangent']+=1;continue
        diag['pairs_after_stable_tangent_filter']+=1
        delta=b['point']-a['point'];d=float(np.linalg.norm(delta));terminal_gaps.append(d)
        limit=min(radius,c.continuation_length_ratio*min(lengths[i],lengths[j]))
        if d<=c.junction_tolerance_px or d>limit:diag['rejected_local_gap_limit']+=1;continue
        diag['pairs_after_local_gap_filter']+=1
        ta,tb=a['local_tangent'],b['local_tangent'];direction=delta/d
        angle=max(math.degrees(math.acos(float(np.clip(ta@direction,-1,1)))),
                  math.degrees(math.acos(float(np.clip(tb@(-direction),-1,1)))))
        perp=max(abs(ta[0]*delta[1]-ta[1]*delta[0]),abs(tb[0]*delta[1]-tb[1]*delta[0]))
        if angle>c.continuation_angle_deg or perp>min(c.continuation_offset_px,c.continuation_offset_ratio*d):
            diag['rejected_direction_or_offset']+=1;continue
        diag['pairs_after_direction_filter']+=1
        if obstacles.blocked(a['point'],b['point'],i,j,c.obstacle_clearance_px):
            diag['rejected_obstructed_gap']+=1;continue
        diag['pairs_after_obstacle_filter']+=1
        score=d/limit+angle/c.continuation_angle_deg+perp/max(c.continuation_offset_px,1e-12)
        index=len(candidates);candidates.append((score,u,v))
        incident.setdefault(u,[]).append(index);incident.setdefault(v,[]).append(index)
    best={};ambiguous=set()
    for u,indices in incident.items():
        ordered=sorted(indices,key=lambda k:(candidates[k][0],candidates[k][1:]))
        best[u]=ordered[0]
        if len(ordered)>1 and candidates[ordered[1]][0]-candidates[ordered[0]][0]<=c.ambiguity_margin:
            ambiguous.add(u)
    degree=np.zeros(n,int)
    for k,(score,u,v) in sorted(enumerate(candidates),key=lambda item:(item[1][0],item[1][1:])):
        if u in ambiguous or v in ambiguous:diag['rejected_ambiguous_match']+=1;continue
        if best[u]!=k or best[v]!=k:diag['rejected_not_mutual_best']+=1;continue
        a,b=records[u],records[v];i,j=a['trace'],b['trace'];pair=(min(i,j),max(i,j))
        if pair in used or degree[i]>=c.max_continuation_neighbors or degree[j]>=c.max_continuation_neighbors:
            diag['rejected_trace_neighbor_limit']+=1;continue
        a={**a,'tangent':a['local_tangent']};b={**b,'tangent':b['local_tangent']}
        if i>j:a,b=b,a
        rows.append((1,a,b,-1));used.add(pair);degree[i]+=1;degree[j]+=1
    if c.context_radius>0 and c.max_context_neighbors:
        cloud=[];context_records=[]
        for i,t in enumerate(traces):
            p=sample(t,c.context_samples);ks=curvatures(p)
            for k,pt in enumerate(p):
                tan=unit(p[0]-p[1]) if k==0 else unit(p[-1]-p[-2]) if k==len(p)-1 else unit(p[k+1]-p[k-1])
                cloud.append(pt);context_records.append(dict(trace=i,point=pt,tangent=tan,curvature=ks[k],side=-1))
        cloud=np.asarray(cloud);tree=cKDTree(cloud);context={};neighbors=min(len(cloud),c.context_sample_neighbors)
        for start in range(0,len(cloud),2048):
            dist,idx=tree.query(cloud[start:start+2048],k=neighbors,distance_upper_bound=c.context_radius/scale)
            if neighbors==1:dist=dist[:,None];idx=idx[:,None]
            for local in range(len(dist)):
                a=context_records[start+local]
                for d,v in zip(dist[local],idx[local]):
                    if not np.isfinite(d) or v>=len(context_records):continue
                    b=context_records[int(v)]
                    if a['trace']==b['trace']:continue
                    aa,bb=(a,b) if a['trace']<b['trace'] else (b,a);pair=(aa['trace'],bb['trace'])
                    if pair in used:continue
                    if pair not in context or d<context[pair][0]:context[pair]=(float(d),aa,bb)
        degree=np.zeros(n,int)
        for _,a,b in sorted(context.values(),key=lambda x:(x[0],x[1]['trace'],x[2]['trace'])):
            i,j=a['trace'],b['trace']
            if degree[i]>=c.max_context_neighbors or degree[j]>=c.max_context_neighbors:continue
            rows.append((2,a,b,-1));degree[i]+=1;degree[j]+=1
    directed=[(et,a,b,cid) for et,a,b,cid in rows for a,b in ((a,b),(b,a))]
    inputs=edge_attribute_inputs(rows,centers,lengths,widths_mm)
    if use_gpu:
        from .graph_gpu import edge_attributes_cuda
        attrs=edge_attributes_cuda(inputs,mm_per_px)
    else:
        attrs=edge_attribute_math(inputs,mm_per_px,np)
    attrs=np.asarray(attrs,np.float32).reshape(-1,EDGE_FEATURE_COUNT)
    diag['stable_terminal_gap_px_min']=min(terminal_gaps) if terminal_gaps else None
    diag['stable_terminal_gap_px_max']=max(terminal_gaps) if terminal_gaps else None
    accepted_gaps=[float(np.linalg.norm(a['point']-b['point'])) for et,a,b,_ in rows if et==1]
    diag['accepted_gap_px_min']=min(accepted_gaps) if accepted_gaps else None
    diag['accepted_gap_px_max']=max(accepted_gaps) if accepted_gaps else None
    diag['accepted_junctions']=sum(et==0 for et,_,_,_ in rows)
    diag['accepted_continuations']=sum(et==1 for et,_,_,_ in rows)
    diag['accepted_context']=sum(et==2 for et,_,_,_ in rows)
    if not np.isfinite(attrs).all():raise ValueError('Nonfinite edge attributes')
    return dict(edge_index=np.asarray([[a['trace'],b['trace']] for _,a,b,_ in directed],np.int64).reshape(-1,2).T,
        edge_attr=attrs,edge_type=np.asarray([et for et,_,_,_ in directed],np.int64),
        junction_id=np.asarray([cid for _,_,_,cid in directed],np.int64),
        edge_anchor_start=np.asarray([a['point'] for _,a,_,_ in directed],float).reshape(-1,2),
        edge_anchor_end=np.asarray([b['point'] for _,_,b,_ in directed],float).reshape(-1,2),
        edge_feature_names=EDGE_NAMES,config=asdict(c),policy=POLICY,diagnostics=dict(diag))
