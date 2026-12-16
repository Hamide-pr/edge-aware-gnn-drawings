"""Label transfer by matching the DXF vector geometry to the traces."""
from collections import Counter, defaultdict, deque
import numpy as np
from ezdxf.path import make_path
from ezdxf.xclip import XClip
from ezdxf.disassemble import make_primitive


_GPU_NUMERICS = None


def configure_labelling_gpu(enabled=True):
    """Enable CUDA explicitly. Never silently substitute CPU for requested GPU."""
    global _GPU_NUMERICS
    if not enabled:
        _GPU_NUMERICS=None
        return 'CPU'
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU labelling requested, but PyTorch cannot access CUDA. '
                           'Use a CUDA-enabled PyTorch environment, or explicitly set '
                           'USE_GPU=False in run_label_pair.py for CPU processing.')
    if _GPU_NUMERICS is None:
        _GPU_NUMERICS=_TorchLabellingNumerics('cuda')
    return 'CUDA: '+torch.cuda.get_device_name()


def labelling_gpu():
    return _GPU_NUMERICS


class _TorchLabellingNumerics:
    """Bounded tensor batches; float64 coordinates retain subpixel thresholds."""
    def __init__(self,device):
        import torch
        self.torch=torch
        self.device=torch.device(device)

    def _tensor(self,array,dtype=None):
        return self.torch.as_tensor(array,device=self.device,dtype=dtype)

    def _sample(self,field,xy):
        torch=self.torch
        x=xy[...,0].clamp(0,field.shape[1]-1)
        y=xy[...,1].clamp(0,field.shape[0]-1)
        x0=x.long();y0=y.long()
        x1=(x0+1).clamp(max=field.shape[1]-1)
        y1=(y0+1).clamp(max=field.shape[0]-1)
        fx=x-x0;fy=y-y0
        return ((1-fx)*(1-fy)*field[y0,x0]+fx*(1-fy)*field[y0,x1]+
                (1-fx)*fy*field[y1,x0]+fx*fy*field[y1,x1])

    def layer_statistics(self,distance,coords,sizes,factor,tolerance,relaxed,cap):
        """Bilinear distances, coverages, clipped means and 90th percentiles."""
        torch=self.torch
        with torch.no_grad():
            field=self._tensor(distance)
            points=self._tensor(coords,torch.float64)
            values=self._sample(field,points)/factor
            lengths=self._tensor(sizes,torch.long)
            offsets=torch.cat((lengths.new_zeros(1),lengths.cumsum(0)))
            output=[]
            for start in range(0,len(sizes),128):
                counts=lengths[start:start+128]
                width=int(np.max(sizes[start:start+128]))
                columns=torch.arange(width,device=self.device)[None,:]
                valid=columns<counts[:,None]
                rows=offsets[start:start+len(counts),None]+columns
                sampled=values[rows.clamp(max=len(values)-1)]
                count=counts.to(torch.float64)
                coverage=((sampled<=tolerance)&valid).sum(1)/count
                recovery=((sampled<=relaxed)&valid).sum(1)/count
                mean=torch.where(valid,sampled.clamp(max=cap),0.).sum(1)/count
                ordered=torch.where(valid,sampled,float('inf')).sort(dim=1).values
                q=(count-1)*.9;low=q.long();high=torch.ceil(q).long()
                row=torch.arange(len(counts),device=self.device)
                p90=ordered[row,low]+(ordered[row,high]-ordered[row,low])*(q-low)
                output.append(torch.stack((coverage,recovery,mean,p90),1))
            return torch.cat(output).cpu().numpy()

    def shift_metrics(self,source_distance,target_distance,source_points,target_points,shifts):
        """Evaluate both independent folds for all local shift candidates."""
        torch=self.torch
        with torch.no_grad():
            da=self._tensor(source_distance);db=self._tensor(target_distance)
            ap=[self._tensor(p,torch.float64) for p in source_points]
            bp=[self._tensor(p,torch.float64) for p in target_points]
            shifts=self._tensor(shifts,torch.float64)
            output=[]
            for start in range(0,len(shifts),64):
                delta=shifts[start:start+64,None,:]
                folds=[]
                for fold in (0,1):
                    forward=self._sample(db,ap[fold][None,:,:]+delta)
                    reverse=self._sample(da,bp[fold][None,:,:]-delta)
                    loss=.5*(forward.clamp(max=6).mean(1)+reverse.clamp(max=6).mean(1))
                    support=torch.minimum((forward<=1.5).to(torch.float64).mean(1),
                                          (reverse<=1.5).to(torch.float64).mean(1))
                    folds.append(torch.stack((loss,support),1))
                output.append(torch.stack(folds,1))
            return torch.cat(output).cpu().numpy()

class GeometryCollector:
    """Collect visible, transformed entities during the existing frontend walk."""
    TYPES = {'LINE','ARC','CIRCLE','ELLIPSE','SPLINE','LWPOLYLINE','POLYLINE'}

    def __init__(self):
        self.paths = []
        self._work_cache = None
        self.text_areas = []
        self.rendered_text_areas = []
        self.types = Counter()
        self.skipped = Counter()

    def clipped_insert(self, entity):
        if entity.dxftype() != 'INSERT':
            return False
        clip = XClip(entity)
        active = bool(clip.has_clipping_path and clip.is_clipping_enabled)
        if active:
            self.skipped['clipped_INSERT_left_to_raster'] += 1
        return active

    def add(self, entity, cls):
        self._work_cache = None
        kind = entity.dxftype()
        if kind in ('TEXT','MTEXT','ATTRIB','ATTDEF'):
            try:
                vertices = list(make_primitive(entity).vertices())
                if len(vertices)>=4:
                    self.text_areas.append((int(cls),np.array([[v.x,v.y] for v in vertices],float)))
            except (TypeError,ValueError,ArithmeticError) as exc:
                self.skipped['text_area:'+type(exc).__name__] += 1
            return
        if kind not in self.TYPES:
            self.skipped[kind+'_not_collected_directly'] += 1
            return
        if kind == 'POLYLINE' and (entity.is_polygon_mesh or entity.is_poly_face_mesh):
            self.skipped['POLYLINE_mesh'] += 1
            return
        try:
            path = make_path(entity)
            for subpath in path.sub_paths():
                if len(subpath):
                    self.paths.append((int(cls), subpath))
                    self.types[kind] += 1
        except (TypeError, ValueError, ArithmeticError) as exc:
            self.skipped[kind+':'+type(exc).__name__] += 1

    def work_polylines(self, limits, matrix, side, tolerance_work=.15):
        key=(tuple(limits), np.asarray(matrix,dtype=float).tobytes(), float(side), len(self.paths), float(tolerance_work))
        if self._work_cache is not None and self._work_cache[0]==key:
            return self._work_cache[1]
        x0,x1,y0,y1 = limits
        scale = max(side/(x1-x0),side/(y1-y0))
        stretch = np.linalg.svd(matrix[:,:2],compute_uv=False)[0]
        tolerance = tolerance_work/max(scale*stretch,1e-12)
        lines = []
        for cls,path in self.paths:
            try:
                vertices = list(path.flattening(tolerance,segments=4))
            except (TypeError, ValueError, ArithmeticError) as exc:
                self.skipped['flattening:'+type(exc).__name__] += 1
                continue
            if len(vertices)<2:
                continue
            xy = np.array([[v.x,v.y] for v in vertices],float)
            xy[:,0] = (xy[:,0]-x0)*side/(x1-x0)-.5
            xy[:,1] = (y1-xy[:,1])*side/(y1-y0)-.5
            xy = xy@matrix[:,:2].T+matrix[:,2]
            if np.isfinite(xy).all():
                lines.append((cls,xy))
        self._work_cache=(key,lines)
        return lines


class SegmentIndex:
    """Spatial grid over finite segments. No extrapolation past DXF endpoints."""
    def __init__(self, polylines, tolerance, class_count, cell=16.):
        self.cell = cell
        self.grid = defaultdict(list)
        starts=[];ends=[];classes=[];owners=[]
        for owner,(cls,xy) in enumerate(polylines):
            cls = class_count if cls<0 else cls
            for a,b in zip(xy[:-1],xy[1:]):
                length = np.linalg.norm(b-a)
                if length<1e-8:
                    continue
                pieces = max(1,int(np.ceil(length/32.)))
                vertices = a+(b-a)*np.linspace(0,1,pieces+1)[:,None]
                for c,d in zip(vertices[:-1],vertices[1:]):
                    index = len(starts)
                    starts.append(c);ends.append(d);classes.append(cls);owners.append(owner)
                    low = np.floor((np.minimum(c,d)-tolerance)/cell).astype(int)
                    high = np.floor((np.maximum(c,d)+tolerance)/cell).astype(int)
                    for ix in range(low[0],high[0]+1):
                        for iy in range(low[1],high[1]+1):
                            self.grid[(ix,iy)].append(index)
        self.a = np.asarray(starts,float).reshape(-1,2)
        self.delta = np.asarray(ends,float).reshape(-1,2)-self.a
        self.length2 = np.sum(self.delta*self.delta,axis=1)
        self.unit = self.delta/np.sqrt(self.length2)[:,None]
        self.classes = np.asarray(classes,int)
        self.owners = np.asarray(owners,int)
        self.grid = {key:np.asarray(values,int) for key,values in self.grid.items()}

    def distances(self, xy, tangent, class_count, tolerance, angle):
        count = len(xy)
        distances = np.full((count,class_count+1),12.,float)
        owners = np.full((count,class_count+1),-1,int)
        cos_min = np.cos(np.deg2rad(angle))
        cells = np.floor(xy/self.cell).astype(int)
        for j,(point,direction,key) in enumerate(zip(xy,tangent,cells)):
            ids = self.grid.get(tuple(key))
            if ids is None:
                continue
            projected = np.sum((point-self.a[ids])*self.delta[ids],axis=1)/self.length2[ids]
            nearest = self.a[ids]+np.clip(projected,0,1)[:,None]*self.delta[ids]
            distance = np.linalg.norm(nearest-point,axis=1)
            aligned = np.abs(self.unit[ids]@direction)>=cos_min
            valid = (distance<=tolerance)&aligned
            for cls in np.unique(self.classes[ids[valid]]):
                choices = np.flatnonzero(valid&(self.classes[ids]==cls))
                best = choices[np.argmin(distance[choices])]
                distances[j,cls] = distance[best]
                owners[j,cls] = self.owners[ids[best]]
        return distances,owners


def trace_samples(trace, tangent_window=1.):
    xy = np.asarray(trace,float)[:,::-1]
    xy = xy[np.r_[True,np.any(np.diff(xy,axis=0)!=0,axis=1)]]
    arc = np.r_[0.,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
    length = float(arc[-1])
    if length<4.:
        return None
    s = np.linspace(0,length,min(4096,max(5,int(np.ceil(length))+1)))
    def at(values):
        return np.column_stack([np.interp(values,arc,xy[:,j]) for j in (0,1)])
    points = at(s)
    if np.linalg.norm(xy[0]-xy[-1])<1e-6:
        tangent = at(np.mod(s+tangent_window,length))-at(np.mod(s-tangent_window,length))
    else:
        tangent = at(np.minimum(s+tangent_window,length))-at(np.maximum(s-tangent_window,0.))
    norms = np.linalg.norm(tangent,axis=1)
    tangent = tangent/np.maximum(norms[:,None],1e-12)
    return points,tangent


def recover_geometry(collector, limits, matrix, side, traces, result, class_names,
                     tolerance=3., angle=20.):
    """Use layer competition + point/segment distance + local direction overlap."""
    before = result['labels'].copy()
    count = len(traces); classes = len(class_names)
    polylines = collector.work_polylines(limits,matrix,side)
    index = SegmentIndex(polylines,tolerance,classes)
    coverage = np.zeros((count,classes+1),np.float32)
    distances = np.full_like(coverage,12.)
    dominant = np.full((count,classes+1),-1,int)
    path_share = np.zeros((count,classes+1),float)
    records=[];anchors=defaultdict(set)
    print('Geometry matching: DXF paths:',len(polylines),'| finite segments:',len(index.a),flush=True)
    for i,trace in enumerate(traces):
        sample = trace_samples(trace)
        if sample is None:
            if before[i]<0: records.append(dict(trace_id=i,accepted=False,reason='too_short_for_geometry_direction'))
            continue
        xy,tangent = sample
        d,owners = index.distances(xy,tangent,classes,tolerance,angle)
        coverage[i] = np.mean(d<=tolerance,axis=0)
        distances[i] = np.mean(d,axis=0)
        for cls in range(classes+1):
            ids = owners[:,cls]; ids=ids[ids>=0]
            if len(ids):
                owner,hits=Counter(ids.tolist()).most_common(1)[0]
                dominant[i,cls]=owner
                path_share[i,cls]=hits/len(xy)
        lab = int(np.argmax(coverage[i,:classes]))
        runner = float(np.max(np.delete(coverage[i],lab)))
        lead = float(coverage[i,lab]-runner)
        distance_gap = float(np.min(np.delete(distances[i],lab))-distances[i,lab])
        strong = bool(coverage[i,lab]>=.90 and lead>=.20 and
                      distances[i,lab]<=1.5 and distance_gap>=.75)
        if before[i]>=0:
            if strong and lab==before[i] and dominant[i,lab]>=0:
                anchors[int(dominant[i,lab])].add(i)
            elif strong and lab!=before[i]:
                result['reasons'][i] += '; DXF geometry suggests '+class_names[lab]+'; existing label retained for review'
                records.append(dict(trace_id=i,accepted=False,reason='existing_label_geometry_conflict_review',
                                    existing_class=class_names[int(before[i])],candidate_class=class_names[lab],
                                    coverage=float(coverage[i,lab]),margin=lead))
            continue
        raster = np.r_[result['coverage'][i],result['unknown_coverage'][i]]
        raster_competitor = float(np.max(np.delete(raster,lab)))
        record = dict(trace_id=i,accepted=False,candidate_class=class_names[lab] if coverage[i,lab]>0 else None,
                      coverage=float(coverage[i,lab]),margin=lead,
                      mean_distance=float(distances[i,lab]),distance_gap=distance_gap,
                      competing_raster_coverage=raster_competitor,
                      dxf_path_id=int(dominant[i,lab]))
        records.append(record)
        if not strong:
            record['reason']='insufficient_or_competing_geometry'
            result['reasons'][i] += f'; geometry: coverage={coverage[i,lab]:.2f}, lead={lead:.2f}'
        elif raster_competitor>=.85:
            record['reason']='strong_competing_raster_layer'
            result['reasons'][i] += '; geometry conflicts with a strongly supported raster layer'
        else:
            record.update(accepted=True,reason='direct_geometry_recovery')
            result['labels'][i]=lab
            result['suggested_labels'][i]=lab
            result['scores'][i]=coverage[i,lab]
            result['margin'][i]=lead
            result['routes'][i]='geometry_recovery'
            result['reasons'][i]='Recovered by DXF path distance, direction and overlap (dash pattern ignored); review'
    for record in records:
        path_id=record.get('dxf_path_id',-1)
        record['supporting_labelled_traces_on_same_dxf_path']=len(anchors.get(path_id,()))
        i=record['trace_id']
        if before[i]<0 and result['labels'][i]<0 and path_id>=0:
            lab=int(np.argmax(coverage[i,:classes]))
            runner_distance=float(np.min(np.delete(distances[i],lab)))
            supported = (
                coverage[i,lab]>=.95 and path_share[i,lab]>=.90 and record.get('margin',0)>=.05
                and distances[i,lab]<=.75
                and runner_distance-distances[i,lab]>=1.0
                and distances[i,lab]<=.5*runner_distance
                and coverage[i,classes]<=.10
                and result['unknown_coverage'][i]<=.10
                and len(anchors.get(path_id,()))>=2
            )
            if supported:
                record.update(accepted=True,reason='same_dxf_path_recovery')
                result['labels'][i]=lab
                result['suggested_labels'][i]=lab
                result['scores'][i]=coverage[i,lab]
                result['margin'][i]=record['margin']
                result['routes'][i]='geometry_context_recovery'
                result['reasons'][i]='Recovered by closer DXF geometry and agreeing labelled traces on the same path; review'
        if record.get('accepted'):
            result['reasons'][record['trace_id']] += '; agreeing labelled traces on this DXF path: '+str(record['supporting_labelled_traces_on_same_dxf_path'])
    assert np.array_equal(result['labels'][before>=0],before[before>=0])
    result['geometry_coverage']=coverage
    result['geometry_mean_distance']=distances
    result['geometry_dominant_path']=dominant
    result['geometry_diagnostics']=dict(
        collected_entity_types=dict(collector.types),collector_notes=dict(collector.skipped),
        dxf_paths=len(polylines),segments=len(index.a),
        tolerance_work_pixels=tolerance,maximum_angle_degrees=angle,
        recovered=int(np.sum((before<0)&(result['labels']>=0))),
        existing_label_conflicts=sum(r['reason']=='existing_label_geometry_conflict_review' for r in records),
        traces=records,
        note='Geometry coverage requires both distance and tangent agreement. Existing labels preserved. Coverage ties can use a large distance advantage and frozen same-path anchors; no iterative propagation.')
    print('Additional labels from direct DXF geometry:',result['geometry_diagnostics']['recovered'],flush=True)
    return result


def _entity_samples(trace):
    xy=np.asarray(trace,float)[:,::-1]
    xy=xy[np.r_[True,np.any(np.diff(xy,axis=0)!=0,axis=1)]]
    arc=np.r_[0.,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
    length=float(arc[-1])
    if length<.5:return None
    s=np.linspace(0,length,min(512,max(8,int(np.ceil(length))+1)))
    def at(q):return np.column_stack([np.interp(q,arc,xy[:,k]) for k in (0,1)])
    window=min(4.,max(.5,length/3.))
    closed=np.linalg.norm(xy[0]-xy[-1])<1e-6
    tangent=(at(np.mod(s+window,length))-at(np.mod(s-window,length)) if closed
             else at(np.minimum(s+window,length))-at(np.maximum(s-window,0.)))
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-12)
    return at(s),tangent,length


def _path_profile(points,tangents,xy,max_offset,angle):
    """Closest finite-path projection, with direction and traversal checks."""
    delta=np.diff(xy,axis=0);length=np.linalg.norm(delta,axis=1)
    keep=length>1e-8
    a=xy[:-1][keep];v=delta[keep];length=length[keep]
    if not len(a):return None
    units=v/length[:,None];arc=np.r_[0.,length.cumsum()]
    distance=np.full(len(points),np.inf);owner=np.zeros(len(points),int);projection=np.zeros(len(points))
    for start in range(0,len(a),256):
        aa=a[start:start+256];vv=v[start:start+256];ll=length[start:start+256]
        t=np.sum((points[:,None]-aa)*vv,axis=2)/(ll*ll)
        near=aa+np.clip(t,0,1)[:,:,None]*vv
        d=np.linalg.norm(points[:,None]-near,axis=2)
        selected=d.argmin(axis=1);best=d[np.arange(len(points)),selected]
        better=best<distance
        distance[better]=best[better];owner[better]=start+selected[better]
        projection[better]=t[np.arange(len(points)),selected][better]
    tangent=units[owner]
    agreement=np.abs(np.sum(tangent*tangents,axis=1))>=np.cos(np.radians(angle))
    closed=np.linalg.norm(xy[0]-xy[-1])<1e-6
    outside=np.zeros(len(points),bool)
    if not closed:
        outside=((owner==0)&(projection*length[owner]<-1.))|((owner==len(a)-1)&((projection-1)*length[owner]>1.))
    supported=(distance<=max_offset)&agreement&~outside
    progress=arc[owner]+np.clip(projection,0,1)*length[owner]
    steps=np.diff(progress)
    if closed:steps=(steps+arc[-1]/2)%arc[-1]-arc[-1]/2
    forward=np.maximum(steps,0).sum();backward=np.maximum(-steps,0).sum()
    monotonic=float(max(forward,backward)/max(forward+backward,1e-12))
    nearest=a[owner]+np.clip(projection,0,1)[:,None]*v[owner]
    offset=points-nearest
    signed=tangent[:,0]*offset[:,1]-tangent[:,1]*offset[:,0]
    return dict(coverage=float(np.mean(supported)),direction_fraction=float(np.mean(agreement)),
        mean_distance=float(np.mean(distance)),p90_distance=float(np.percentile(distance,90)),
        finite_extent_fraction=float(np.mean(~outside)),monotonic_fraction=monotonic,
        offset_spread=float(np.percentile(signed,90)-np.percentile(signed,10)))


def connected_paths(polylines, join_tolerance=.25):
    """Add nonbranching same-class chains; preserve original path identities."""
    endpoints=[];grid=defaultdict(list)
    for owner,(cls,xy) in enumerate(polylines):
        if cls<0 or np.linalg.norm(xy[0]-xy[-1])<=join_tolerance:continue
        for end in (0,-1):
            point=xy[end];key=tuple(np.floor(point/join_tolerance).astype(int))
            idx=len(endpoints);endpoints.append((owner,end,cls,point,key));grid[key].append(idx)
    neighbours=defaultdict(list)
    for idx,(owner,end,cls,point,key) in enumerate(endpoints):
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for other in grid.get((key[0]+dx,key[1]+dy),()):
                    oo,ee,cc,pp,_=endpoints[other]
                    if oo!=owner and cc==cls and np.linalg.norm(pp-point)<=join_tolerance:
                        neighbours[idx].append(other)
    links={}
    for idx,near in neighbours.items():
        if len(near)==1 and len(neighbours[near[0]])==1:
            a,b=endpoints[idx],endpoints[near[0]]
            links[(a[0],a[1])]=(b[0],b[1])
    expanded=list(polylines);members=[(i,) for i in range(len(polylines))];visited=set()
    for owner in range(len(polylines)):
        if owner in visited:continue
        component={owner};stack=[owner]
        while stack:
            current=stack.pop()
            for end in (0,-1):
                nxt=links.get((current,end))
                if nxt and nxt[0] not in component:component.add(nxt[0]);stack.append(nxt[0])
        visited.update(component)
        if len(component)<2:continue
        starts=[(i,end) for i in sorted(component) for end in (0,-1) if (i,end) not in links]
        current,entry=starts[0] if starts else (min(component),0)
        pieces=[];ordered=[]
        while current not in ordered:
            xy=polylines[current][1]
            pieces.append(xy if entry==0 else xy[::-1]);ordered.append(current)
            nxt=links.get((current,-1 if entry==0 else 0))
            if nxt is None:break
            current,entry=nxt
        if len(ordered)==len(component):
            joined=np.concatenate(pieces)
            if not starts:joined=np.vstack((joined,joined[0]))
            expanded.append((polylines[owner][0],joined));members.append(tuple(ordered))
    return expanded,members


def recover_entities(collector,limits,matrix,side,traces,result,class_names,max_offset=12.,angle=25.,
                     connected=True, short_context=True):
    """Associate displaced PDF contours with anchored DXF paths, not a free nearest layer."""
    before=result['labels'].copy();n=len(traces);classes=len(class_names)
    polylines=collector.work_polylines(limits,matrix,side)
    original_count=len(polylines)
    polylines,members=(connected_paths(polylines) if connected else
                       (polylines,[(i,) for i in range(len(polylines))]))
    index=SegmentIndex(polylines,max_offset,classes)
    anchors=defaultdict(set)
    for i in np.flatnonzero(before>=0):
        lab=int(before[i]);owner=int(result['geometry_dominant_path'][i,lab])
        if owner>=0 and result['geometry_coverage'][i,lab]>=.90 and result['geometry_mean_distance'][i,lab]<=1.5:
            anchors[owner].add(int(i))
    for owner in range(original_count,len(polylines)):
        anchors[owner].update(j for member in members[owner] for j in anchors[member])
    coverage=np.zeros((n,classes+1),np.float32)
    mean_distance=np.full((n,classes+1),max_offset+1,np.float32)
    path_ids=np.full(n,-1,np.int64);records=[]
    for i in np.flatnonzero(before<0):
        rec=dict(trace_id=int(i),accepted=False);records.append(rec)
        sampled=_entity_samples(traces[i])
        if sampled is None:rec['reason']='insufficient_trace_geometry';continue
        points,tangent,total_length=sampled
        angle_limit=45. if total_length<4 else angle
        _,owners=index.distances(points,tangent,classes,max_offset,angle_limit)
        candidates=np.unique(owners[owners>=0])
        candidate_set=set(candidates.tolist())
        candidates=sorted(candidate_set|{j for j in range(original_count,len(polylines))
                                        if candidate_set.intersection(members[j])})
        profiles=[]
        for owner in candidates:
            cls,xy=polylines[int(owner)];cls=classes if cls<0 else cls
            profile=_path_profile(points,tangent,xy,max_offset,angle_limit)
            if profile is None:continue
            profile.update(path_id=int(owner),label=int(cls),anchor_ids=sorted(anchors.get(int(owner),())),
                           source_path_ids=list(members[int(owner)]))
            profiles.append(profile)
            if profile['coverage']>coverage[i,cls] or (profile['coverage']==coverage[i,cls] and profile['mean_distance']<mean_distance[i,cls]):
                coverage[i,cls]=profile['coverage'];mean_distance[i,cls]=profile['mean_distance']
        profiles.sort(key=lambda p:(-p['coverage'],p['mean_distance'],p['path_id']))
        if not profiles:rec['reason']='no_direction_compatible_finite_path';continue
        winner=profiles[0];lab=winner['label'];rec.update(winner)
        if lab==classes:rec['reason']='unknown_layer_best_match';continue
        if winner['coverage']<.95 or winner['direction_fraction']<.90 or winner['finite_extent_fraction']<.95:
            rec['reason']='insufficient_shape_or_finite_extent_support';continue
        if winner['monotonic_fraction']<.85 or winner['offset_spread']>6.:
            rec['reason']='inconsistent_curve_traversal_or_offset';continue
        if not winner['anchor_ids']:rec['reason']='no_frozen_anchor_on_same_dxf_path';continue
        raster=np.r_[result['coverage'][i],result['unknown_coverage'][i]]
        if np.max(np.delete(raster,lab))>=.50:
            rec['reason']='competing_raster_layer';continue
        competitors=[p for p in profiles if p['label']!=lab and p['coverage']>=.50]
        if competitors:
            other=min(competitors,key=lambda p:p['mean_distance'])
            rec.update(competing_label=other['label'],competing_mean_distance=other['mean_distance'])
            if (other['mean_distance']-winner['mean_distance']<2.
                    or winner['mean_distance']>.65*other['mean_distance']):
                rec['reason']='competing_direction_compatible_entity';continue
        if total_length<4:
            ends=np.asarray(traces[i])[[0,-1]]
            near=[]
            for end in ends:
                near.append({j for j in winner['anchor_ids']
                             if np.linalg.norm(np.asarray(traces[j])[[0,-1]]-end,axis=1).min()<=2.5})
            endpoint_supported=any(a!=b for a in near[0] for b in near[1])
            contextual=[]
            if short_context and not endpoint_supported and total_length>=1.5:
                strict=_path_profile(points,tangent,polylines[winner['path_id']][1],max_offset,angle)
                if strict['coverage']>=.99 and strict['direction_fraction']>=.99 and strict['offset_spread']<=1.5:
                    for j in winner['anchor_ids']:
                        anchor=_entity_samples(traces[j])
                        if anchor is not None and anchor[2]>=4.:
                            distance=np.linalg.norm(points[:,None]-anchor[0][None,:],axis=2).min()
                            if distance<=max_offset+4.:contextual.append(j)
            rec['short_context_anchor_ids']=contextual
            if not endpoint_supported and not contextual:
                rec['reason']='short_trace_without_endpoint_or_strong_local_support';continue
        result['labels'][i]=lab;result['suggested_labels'][i]=lab
        route=('short_context_entity_recovery' if rec.get('short_context_anchor_ids') else
               'connected_entity_recovery' if len(winner['source_path_ids'])>1 else 'anchored_entity_recovery')
        result['routes'][i]=route
        result['reasons'][i]='Recovered by direction, finite DXF path/chain and frozen labelled anchors; review'
        path_ids[i]=winner['path_id'];rec.update(accepted=True,reason=route)
    assert np.array_equal(result['labels'][before>=0],before[before>=0])
    result['entity_coverage']=coverage;result['entity_mean_distance']=mean_distance;result['entity_path_id']=path_ids
    result['entity_diagnostics']=dict(recovered=int(np.sum((before<0)&(result['labels']>=0))),
        maximum_offset_work_pixels=max_offset,maximum_angle_degrees=angle,
        anchored_dxf_paths=len(anchors),connected_matching_enabled=connected,short_context_enabled=short_context,
        original_dxf_paths=original_count,connected_chains=len(polylines)-original_count,
        recovery_counts=dict(Counter(r['reason'] for r in records if r['accepted'])),
        rejection_counts=dict(Counter(r['reason'] for r in records if not r['accepted'])),
        traces=records,note='Frozen anchors; no iterative propagation or trace movement. Original evidence retained separately.')
    print('Additional labels from anchored DXF entities:',result['entity_diagnostics']['recovered'],flush=True)
    return result


def recover_dimension_fragments(traces,result,class_names,reach=12.,join=.75,width=2.,angle=25.):
    dim=class_names.index('dimensions');before=result['labels'].copy()
    samples=[_entity_samples(t) for t in traces]
    grid=defaultdict(list);ends=[]
    for i,trace in enumerate(traces):
        xy=np.asarray(trace,float)[:,::-1]
        ends.append(xy[[0,-1]])
        for end,point in enumerate(ends[-1]):
            grid[tuple(np.floor(point/join).astype(int))].append((i,end))
    def neighbours(point):
        key=np.floor(point/join).astype(int);found=[]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for i,end in grid.get((key[0]+dx,key[1]+dy),()):
                    if np.linalg.norm(ends[i][end]-point)<=join:found.append((i,end))
        return found
    records={};accepted=defaultdict(list);cosine=np.cos(np.radians(angle))
    anchors=[]
    for i in np.flatnonzero(before==dim):
        sample=samples[i]
        if sample is None or sample[2]<12.:continue
        if result['geometry_coverage'][i,dim]<.90 or result['geometry_mean_distance'][i,dim]>1.5:continue
        anchors.append(int(i))
        points,tangents,_=sample
        for endpoint in (0,1):
            origin=points[0 if endpoint==0 else -1]
            direction=(-tangents[0] if endpoint==0 else tangents[-1])
            local=points[np.linalg.norm(points-origin,axis=1)<=min(8.,sample[2]/2)]-origin
            if len(local)<3 or np.max(np.abs(local[:,0]*direction[1]-local[:,1]*direction[0]))>1.:continue
            queue=deque([(int(i),endpoint)]);visited={(int(i),endpoint)}
            while queue:
                current,end=queue.popleft();point=ends[current][end];choices=[]
                for j,entry in neighbours(point):
                    if j==current or j==i or (j,entry) in visited:continue
                    candidate=samples[j]
                    if candidate is None or not .5<=candidate[2]<=8.:continue
                    if before[j] not in (-1,dim):continue
                    pp,tt,length=candidate;offset=pp-origin
                    progress=offset@direction
                    lateral=np.abs(offset[:,0]*direction[1]-offset[:,1]*direction[0])
                    aligned=float(np.mean(np.abs(tt@direction)>=cosine))
                    rec=dict(trace_id=int(j),accepted=False,anchor_trace_id=int(i),
                             maximum_extension_work_pixels=round(float(progress.max()),4),
                             maximum_lateral_work_pixels=round(float(lateral.max()),4),
                             direction_fraction=round(aligned,4))
                    if before[j]<0:records.setdefault(int(j),rec)
                    reason=None
                    if progress.min()<-join or progress.max()>reach or lateral.max()>width:
                        reason='outside_bounded_endpoint_region'
                    elif aligned<.90:reason='direction_mismatch'
                    else:
                        competing=np.r_[result['coverage'][j],result['unknown_coverage'][j]]
                        geometry=result['geometry_coverage'][j]
                        if np.max(np.delete(competing,dim))>=.50 or np.max(np.delete(geometry,dim))>=.50:
                            reason='competing_class_support'
                    if reason:
                        rec['reason']=reason
                        if before[j]<0 and not records[j].get('accepted'):records[j]=rec
                        continue
                    ambiguity=False
                    for k,ke in neighbours(ends[j][1-entry]):
                        if k in (j,current,i) or before[k]<0 or before[k]==dim:continue
                        ks=samples[k]
                        if ks is not None and abs(ks[1][0 if ke==0 else -1]@direction)>=cosine:
                            ambiguity=True;break
                    if ambiguity:
                        rec['reason']='accepted_other_class_continuation'
                        if before[j]<0:records[j]=rec
                        continue
                    choices.append((j,entry,rec))
                if len(choices)>1:
                    for j,entry,rec in choices:
                        if before[j]<0:
                            rec['reason']='branching_fragment_chain';records[j]=rec
                    continue
                for j,entry,rec in choices:
                    visited.add((j,entry));visited.add((j,1-entry));queue.append((j,1-entry))
                    if before[j]<0:
                        accepted[j].append(int(i));rec.update(accepted=True,reason='dimension_endpoint_fragment_recovery')
                        records[j]=rec
    for j,ids in accepted.items():
        result['labels'][j]=dim;result['suggested_labels'][j]=dim
        result['routes'][j]='dimension_endpoint_fragment_recovery'
        result['reasons'][j]='Recovered by bounded connected fragments following a frozen matched dimension endpoint; review'
        records[j].update(accepted=True,reason='dimension_endpoint_fragment_recovery',anchor_trace_ids=sorted(set(ids)))
    assert np.array_equal(result['labels'][before>=0],before[before>=0])
    result['dimension_fragment_diagnostics']=dict(recovered=len(accepted),frozen_anchor_count=len(anchors),
        maximum_extension_work_pixels=reach,endpoint_join_work_pixels=join,
        maximum_lateral_work_pixels=width,maximum_angle_degrees=angle,
        rejection_counts=dict(Counter(r['reason'] for r in records.values() if not r['accepted'])),
        traces=[records[i] for i in sorted(records)],
        note='Dimension-only endpoint recovery. Connectivity is bounded by the original frozen anchor; no free label propagation.')
    print('Additional dimension endpoint fragments:',len(accepted),flush=True)
    return result
