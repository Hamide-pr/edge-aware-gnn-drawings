"""Step 4: transfer the DXF layer labels to the traces of one drawing page.

Run from the project folder:
    python -m core.labelling.run_label_pair
"""
from pathlib import Path
import hashlib
from ..pdf_fill_cleanup import cleaned_pdf, ink_grayscale, filter_signature
import json
from collections import Counter
from .local_alignment_recovery import (
    estimate_local_shifts, refine_local_alignment, recover_coincident_labels,
)
from .geometry_label_recovery import (
    GeometryCollector, recover_geometry, recover_entities, recover_dimension_fragments,
    configure_labelling_gpu, labelling_gpu,
)
from .text_area_recovery import (
    TextBoundsBackend, recover_text_areas, recover_scaled_text,
    recover_restricted_text, recover_remaining_regions,
)
from copy import copy
import numpy as np
import cv2
import fitz
import ezdxf
from PIL import Image

Image.MAX_IMAGE_PIXELS = 250_000_000

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.addons.drawing.config import Configuration, BackgroundPolicy

ROOT = Path(__file__).resolve().parents[2]
# Single page; run_label_batch.py labels all pages
PDF_PATH = ROOT / 'data/PDFs/example.pdf'
DXF_PATH = ROOT / 'data/DXFs/example.DXF'
PAGE_NUMBER = 1
DXF_LAYOUT = 'Model'
SKELETON_PATH = ROOT / 'output/skeletons/example/example_page1_MJ_dpi1000.png'
TRACES_PATH = ROOT / 'output/traces/example/example_page1_02_tracing/traces_intersection_split.npy'
GRAPH_DIR = ROOT / 'output/graphs/example/example_page1_03_graph'
OUT_DIR = ROOT / 'output/labels/example/example_page1_05_labelling'

SOURCE_DPI = 1000
USE_GPU = True
WORK_MAX_SIDE = 3600
MATCH_TOLERANCE_PX = 3.0
MIN_COVERAGE = 0.85
MIN_MARGIN = 0.20
MAX_SAMPLES_PER_TRACE = 4096
LABEL_RENDER_SCALE = 2
RECOVERY_TOLERANCE_PX = 4.5
MIN_DISTANCE_GAP_PX = 0.75
DISTANCE_CAP_PX = 12.0
LOCAL_RECOVERY = True
LOCAL_SEARCH_RADII_PX = (4.0, 6.0)
ENTITY_MAX_OFFSET_PX = 12.0
ENTITY_MAX_ANGLE_DEG = 25.0
ENTITY_CONNECTED_PATHS = True
ENTITY_SHORT_CONTEXT = True
GEOMETRY_TOLERANCE_PX = 3.0
GEOMETRY_MAX_ANGLE_DEG = 20.0
REUSE_ALIGNMENT = True
MIN_ALIGNMENT_SUPPORT = 0.60

from ..label_schema import CLASS_NAMES, LAYER_CLASS, COLORS, LABEL_SCHEMA_VERSION, COINCIDENT_PRIORITY


def digest(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


class LayerFrontend(Frontend):
    """Resolve INSERT layer 0 inheritance; keep DIMENSION graphics together."""
    def __init__(self, ctx, backend, target, geometry_collector=None):
        super().__init__(ctx, backend, config=Configuration(background_policy=BackgroundPolicy.BLACK))
        self.target = target
        self.geometry_collector = geometry_collector
        self.capture_backend = backend
        self.geometry_suppressed = 0
        self.stack = []
        self.skipped = Counter()
        self.encountered = Counter()

    def skip_entity(self, entity, reason):
        self.skipped[entity.dxftype()+': '+reason] += 1

    def draw_entity(self, entity, properties):
        parent_layer, forced = self.stack[-1] if self.stack else ('0',False)
        layer = str(properties.layer).upper()
        if forced or layer == '0': layer = parent_layer if self.stack else layer
        kind = entity.dxftype()
        cls = LAYER_CLASS.get(layer,-1)
        self.encountered[layer] += 1
        composite = kind in ('INSERT','DIMENSION')
        if self.target is not None and cls != self.target and not composite:
            return
        p = copy(properties)
        p.color = '#ffffff'
        p.layer = layer
        self.stack.append((layer,forced or kind in ('DIMENSION','LEADER','MLEADER','MULTILEADER')))
        suppress_geometry = False
        capture = None
        previous_capture = getattr(self.capture_backend, 'text_capture', None)
        try:
            if self.geometry_collector is not None:
                suppress_geometry = self.geometry_collector.clipped_insert(entity)
                if suppress_geometry:
                    self.geometry_suppressed += 1
                if not self.geometry_suppressed:
                    self.geometry_collector.add(entity,cls)
                    if kind in ('TEXT','MTEXT','ATTRIB','ATTDEF'):
                        capture = []
                        self.capture_backend.text_capture = capture
            super().draw_entity(entity,p)
            if capture:
                self.geometry_collector.rendered_text_areas.append(
                    (cls,entity.plain_text(),np.asarray(capture,float)))
        finally:
            self.capture_backend.text_capture = previous_capture
            if suppress_geometry:
                self.geometry_suppressed -= 1
            self.stack.pop()


def render_dxf(doc, layout, target=None, limits=None, side=WORK_MAX_SIDE, geometry_collector=None):
    fig = Figure(figsize=(side/100,side/100),dpi=100,facecolor='black')
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0,0,1,1])
    front = LayerFrontend(RenderContext(doc),TextBoundsBackend(ax,geometry_collector),target,geometry_collector)
    front.draw_layout(layout,finalize=True)
    if limits is None:
        x0,x1 = ax.get_xlim(); y0,y1 = ax.get_ylim()
        extent = max(x1-x0,y1-y0)
        if not np.isfinite(extent) or extent <= 0:
            raise ValueError('DXF layout has no renderable extent.')
        cx,cy = (x0+x1)/2,(y0+y1)/2
        limits = (cx-extent/2,cx+extent/2,cy-extent/2,cy+extent/2)
    ax.set_xlim(limits[:2]); ax.set_ylim(limits[2:]); ax.set_aspect('equal', adjustable='box')
    ax.set_axis_off(); ax.set_facecolor('black')
    canvas.draw()
    image = np.asarray(canvas.buffer_rgba())[:,:,:3].max(axis=2).copy()
    if image.shape != (side,side):
        raise RuntimeError(f'DXF canvas changed size: {image.shape}; expected {(side,side)}')
    fig.clear()
    return image,limits,front


def homogeneous(matrix):
    return np.vstack([matrix,[0.,0.,1.]])


def registration_mask(image):
    mask=(image>40).astype(np.uint8)
    n,cc,stats,_=cv2.connectedComponentsWithStats(mask,8)
    keep=stats[:,cv2.CC_STAT_AREA]>=3
    keep[0]=False
    return keep[cc].astype(np.uint8)


def content_box(mask):
    y,x=np.nonzero(mask)
    if len(x)<50: raise ValueError('Too little visible content for automatic alignment.')
    return np.array([x.min(),y.min(),x.max(),y.max()],float)


def alignment_quality(source_mask, target_mask, matrix, tolerance):
    h,w=target_mask.shape
    if matrix.shape!=(2,3) or not np.isfinite(matrix).all():return {'score':0.}
    sv=np.linalg.svd(matrix[:,:2],compute_uv=False)
    if sv[-1]<1e-4 or sv[0]/sv[-1]>1.4 or np.linalg.det(matrix[:,:2])<=0:
        return {'score':0.}
    warped=cv2.warpAffine(source_mask,matrix,(w,h),flags=cv2.INTER_NEAREST)>0
    if warped.sum()<50:return {'score':0.}
    td=cv2.distanceTransform((target_mask==0).astype(np.uint8),cv2.DIST_L2,5)
    sd=cv2.distanceTransform((~warped).astype(np.uint8),cv2.DIST_L2,5)
    forward=float(np.mean(td[warped]<=tolerance))
    reverse=float(np.mean(sd[target_mask>0]<=tolerance))
    expected=float(source_mask.sum()*abs(np.linalg.det(matrix[:,:2])))
    retained=min(1.,float(warped.sum())/max(expected,1.))
    score=2*forward*reverse/max(forward+reverse,1e-9)*min(1.,retained/.9)
    tiles=[]
    for yy in np.array_split(np.arange(h),4):
        for xx in np.array_split(np.arange(w),4):
            ys=slice(int(yy[0]),int(yy[-1])+1);xs=slice(int(xx[0]),int(xx[-1])+1)
            ink=target_mask[ys,xs]>0
            if ink.sum()>=30:tiles.append(float(np.mean(sd[ys,xs][ink]<=tolerance)))
    covered=float(np.mean(np.array(tiles)>=.4)) if tiles else 0.
    return dict(score=float(score),dxf_supported=forward,pdf_supported=reverse,
                retained_fraction=retained,covered_tile_fraction=covered)


def automatic_alignment(full, pdf_ink):
    """Feature matching + extent seeds + coarse-to-fine ECC; no user input."""
    cv2.setRNGSeed(42)
    source=registration_mask(full);target=registration_mask(pdf_ink)
    hs,ws=source.shape;ht,wt=target.shape
    factor=min(1.,1500/max(hs,ws,ht,wt))
    sw,sh=max(1,round(ws*factor)),max(1,round(hs*factor))
    tw,th=max(1,round(wt*factor)),max(1,round(ht*factor))
    S=np.diag([sw/ws,sh/hs,1.]);T=np.diag([tw/wt,th/ht,1.])
    a=cv2.resize(full,(sw,sh),interpolation=cv2.INTER_AREA)
    b=cv2.resize(pdf_ink,(tw,th),interpolation=cv2.INTER_AREA)
    am=registration_mask(a);bm=registration_mask(b)
    candidates=[]
    def add(name,matrix):
        if matrix is None:return
        matrix=np.asarray(matrix,float)
        q=alignment_quality(am,bm,matrix,max(2.,MATCH_TOLERANCE_PX*factor))
        if q['score']>0:candidates.append((q['score'],name,matrix,q))

    print('Automatic alignment: matching drawing features...',flush=True)
    sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.015,edgeThreshold=15)
    ka,da=sift.detectAndCompute(a,None);kb,db=sift.detectAndCompute(b,None)
    match_count=0
    if da is not None and db is not None and len(da)>3 and len(db)>3:
        matcher=cv2.BFMatcher(cv2.NORM_L2)
        ab=matcher.knnMatch(da,db,k=2);ba=matcher.knnMatch(db,da,k=2)
        reverse={m[0].queryIdx:m[0].trainIdx for m in ba if len(m)==2 and m[0].distance<.75*m[1].distance}
        matches=[m[0] for m in ab if len(m)==2 and m[0].distance<.75*m[1].distance and reverse.get(m[0].trainIdx)==m[0].queryIdx]
        match_count=len(matches)
        if match_count>=8:
            src=np.float32([ka[m.queryIdx].pt for m in matches])
            dst=np.float32([kb[m.trainIdx].pt for m in matches])
            for name,estimator in [('features_similarity',cv2.estimateAffinePartial2D),('features_affine',cv2.estimateAffine2D)]:
                matrix,inliers=estimator(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=6000,confidence=.999,refineIters=30)
                if inliers is not None and int(inliers.sum())>=8:add(name,matrix)
    print('Mutual feature matches:',match_count,flush=True)
    tb=content_box(bm)
    for angle in (0,90,180,270):
        R=cv2.getRotationMatrix2D(((sw-1)/2,(sh-1)/2),angle,1.)
        rotated=cv2.warpAffine(am,R,(sw,sh),flags=cv2.INTER_NEAREST)
        sb=content_box(rotated)
        sx=(tb[2]-tb[0])/max(sb[2]-sb[0],1.)
        sy=(tb[3]-tb[1])/max(sb[3]-sb[1],1.)
        for label,xx,yy in [('uniform',np.sqrt(sx*sy),np.sqrt(sx*sy)),('affine',sx,sy)]:
            C=np.array([[xx,0,(tb[0]+tb[2])/2-xx*(sb[0]+sb[2])/2],
                        [0,yy,(tb[1]+tb[3])/2-yy*(sb[1]+sb[3])/2]])
            add(f'extent_{angle}_{label}',(homogeneous(C)@homogeneous(R))[:2])
    if not candidates:raise ValueError('No automatic alignment candidates. Check DXF_LAYOUT and source page.')
    seeds=sorted(candidates,key=lambda x:x[0],reverse=True)[:3]
    def soft(mask):
        dist=cv2.distanceTransform((mask==0).astype(np.uint8),cv2.DIST_L2,5)
        return np.exp(-dist*dist/8.).astype(np.float32)
    template=soft(bm)
    for _,name,matrix,_ in seeds:
        initial=cv2.warpAffine(am,matrix,(tw,th),flags=cv2.INTER_NEAREST)
        try:
            _,inverse_correction=cv2.findTransformECC(template,soft(initial),np.eye(2,3,dtype=np.float32),
                cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,120,1e-6),None,5)
            correction=cv2.invertAffineTransform(inverse_correction)
            add(name+'_ecc',(homogeneous(correction)@homogeneous(matrix))[:2])
        except cv2.error:
            pass
    finalists=sorted(candidates,key=lambda x:x[0],reverse=True)[:3]
    results=[]
    print('Automatic alignment: checking full-resolution overlap...',flush=True)
    for _,name,matrix,_ in finalists:
        M=(np.linalg.inv(T)@homogeneous(matrix)@S)[:2]
        q=alignment_quality(source,target,M,MATCH_TOLERANCE_PX)
        results.append((q['score'],name,M,q))
    _,name,M,q=max(results,key=lambda x:x[0])
    try:
        initial=cv2.warpAffine(source,M,(wt,ht),flags=cv2.INTER_NEAREST)
        _,inv=cv2.findTransformECC(soft(target),soft(initial),np.eye(2,3,dtype=np.float32),
            cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,1e-6),None,5)
        refined=(homogeneous(cv2.invertAffineTransform(inv))@homogeneous(M))[:2]
        rq=alignment_quality(source,target,refined,MATCH_TOLERANCE_PX)
        if rq['score']>q['score']:M,q,name=refined,rq,name+'_fine'
    except cv2.error:
        pass
    accepted=(q.get('dxf_supported',0)>=MIN_ALIGNMENT_SUPPORT and
              q.get('pdf_supported',0)>=MIN_ALIGNMENT_SUPPORT and
              q.get('retained_fraction',0)>=.85 and
              q.get('covered_tile_fraction',0)>=.75)
    return dict(algorithm='automatic_v1',method=name,matrix=M.tolist(),quality=q,
                mutual_feature_matches=match_count,accepted=bool(accepted),
                support_threshold=MIN_ALIGNMENT_SUPPORT,
                note='Geometric overlap score, not a calibrated probability.')


def points_on_trace(trace):
    t = np.asarray(trace,dtype=float)
    t = t[np.r_[True,np.any(np.diff(t,axis=0)!=0,axis=1)]]
    d = np.r_[0,np.linalg.norm(np.diff(t,axis=0),axis=1).cumsum()]
    if d[-1]==0: return t[:1]
    n = min(MAX_SAMPLES_PER_TRACE,max(2,int(np.ceil(d[-1]))+1))
    s = np.linspace(0,d[-1],n)
    return np.column_stack([np.interp(s,d,t[:,k]) for k in (0,1)])


def match_layers(doc, layout, limits, matrix, scaled, w, h):
    """Render at 2x; measure subpixel distances in the ORIGINAL working pixels."""
    factor=LABEL_RENDER_SCALE
    source_side=int(round(WORK_MAX_SIDE*factor))
    hw,hh=int(round(w*factor)),int(round(h*factor))
    up=np.array([[factor,0,(factor-1)/2],[0,factor,(factor-1)/2],[0,0,1.]])
    hi_matrix=(up@homogeneous(matrix)@np.linalg.inv(up))[:2]
    samples=[points_on_trace(t) for t in scaled]
    sizes=np.array([len(p) for p in samples],int)
    offsets=np.r_[0,sizes.cumsum()]
    coords=np.concatenate(samples)[:,::-1]*factor+(factor-1)/2
    coords[:,0]=np.clip(coords[:,0],0,hw-1);coords[:,1]=np.clip(coords[:,1],0,hh-1)
    x0=np.floor(coords[:,0]).astype(int);y0=np.floor(coords[:,1]).astype(int)
    x1=np.minimum(x0+1,hw-1);y1=np.minimum(y0+1,hh-1)
    fx=coords[:,0]-x0;fy=coords[:,1]-y0
    n=len(scaled);k=len(CLASS_NAMES)
    coverage=np.zeros((n,k+1),np.float32)
    relaxed=np.zeros_like(coverage)
    mean_distance=np.full_like(coverage,DISTANCE_CAP_PX)
    p90_distance=np.full_like(coverage,DISTANCE_CAP_PX)
    for cls in list(range(k))+[-1]:
        col=k if cls==-1 else cls
        print('High-resolution matching:',CLASS_NAMES[cls] if cls>=0 else 'unknown / layer 0',flush=True)
        img,_,_=render_dxf(doc,layout,target=cls,limits=limits,side=source_side)
        warped=cv2.warpAffine(img,hi_matrix,(hw,hh),flags=cv2.INTER_LINEAR)
        mask=warped>32
        del img,warped
        if not mask.any():continue
        distance=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)
        del mask
        gpu=labelling_gpu()
        if gpu is not None:
            stats=gpu.layer_statistics(distance,coords,sizes,factor,MATCH_TOLERANCE_PX,
                                       RECOVERY_TOLERANCE_PX,DISTANCE_CAP_PX)
            coverage[:,col],relaxed[:,col],mean_distance[:,col],p90_distance[:,col]=stats.T
        else:
            values=((1-fx)*(1-fy)*distance[y0,x0]+fx*(1-fy)*distance[y0,x1]+
                    (1-fx)*fy*distance[y1,x0]+fx*fy*distance[y1,x1])/factor
            for i in range(n):
                d=values[offsets[i]:offsets[i+1]]
                coverage[i,col]=np.mean(d<=MATCH_TOLERANCE_PX)
                relaxed[i,col]=np.mean(d<=RECOVERY_TOLERANCE_PX)
                mean_distance[i,col]=np.mean(np.minimum(d,DISTANCE_CAP_PX))
                p90_distance[i,col]=np.percentile(d,90)
        del distance
    labels=np.full(n,-1,np.int64);reasons=[];routes=[]
    best=coverage[:,:k].argmax(1)
    scores=coverage[np.arange(n),best]
    margins=np.empty(n,np.float32)
    for i in range(n):
        b=best[i]
        margins[i]=scores[i]-np.max(np.delete(coverage[i],b))
        if scores[i]>=MIN_COVERAGE and margins[i]>=MIN_MARGIN:
            labels[i]=b;routes.append('coverage');reasons.append('Clear layer coverage; automatic draft')
            continue
        ranked=np.argsort(mean_distance[i])
        winner=int(ranked[0]);runner=int(ranked[1])
        gap=float(mean_distance[i,runner]-mean_distance[i,winner])
        if (winner<k and coverage[i,winner]>=MIN_COVERAGE and
            mean_distance[i,winner]<=1.5 and gap>=MIN_DISTANCE_GAP_PX and
            mean_distance[i,winner]<=.65*mean_distance[i,runner]):
            labels[i]=winner;routes.append('distance_tiebreak')
            reasons.append('Recovered by closer layer strokes; inspect competing layers')
        elif (winner<k and relaxed[i,winner]>=.95 and
              relaxed[i,winner]-np.max(np.delete(relaxed[i],winner))>=.30 and
              mean_distance[i,winner]<=2.0 and p90_distance[i,winner]<=RECOVERY_TOLERANCE_PX and
              gap>=MIN_DISTANCE_GAP_PX):
            labels[i]=winner;routes.append('bounded_recovery')
            reasons.append('Recovered within limited extra distance; inspect this label')
        elif (winner in (0,3,4,5,7) and relaxed[i,winner]>=.99 and
              np.max(np.delete(relaxed[i],winner))<=.05 and
              mean_distance[i,winner]<=3.5 and p90_distance[i,winner]<=RECOVERY_TOLERANCE_PX and gap>=2.0):
            labels[i]=winner;routes.append('complete_support_recovery')
            reasons.append('Recovered by near-complete layer support with negligible competing support; review')
        else:
            routes.append('unresolved')
            reasons.append('No nearby layer match' if scores[i]==0 else
                           'Competing layers / insufficient distance separation' if scores[i]>=MIN_COVERAGE else
                           'Insufficient layer coverage')
    chosen=np.where(labels>=0,labels,best)
    chosen_coverage=coverage[np.arange(n),chosen]
    chosen_margin=np.array([coverage[i,c]-np.max(np.delete(coverage[i],c)) for i,c in enumerate(chosen)])
    return dict(labels=labels,coverage=coverage[:,:k],unknown_coverage=coverage[:,k],
                relaxed_coverage=relaxed,mean_distance=mean_distance,p90_distance=p90_distance,
                scores=chosen_coverage,margin=chosen_margin,reasons=reasons,routes=routes,
                suggested_labels=chosen)


def recover_local_matches(doc, layout, limits, matrix, scaled, w, h, full, pdf_ink, result):
    baseline = result['labels'].copy()
    result['baseline_labels'] = baseline
    result['local_shift_xy'] = np.zeros((len(scaled),2),np.float32)
    result['local_shift_validated'] = np.zeros(len(scaled),bool)
    result['local_diagnostics'] = []
    if not LOCAL_RECOVERY or not (baseline<0).any(): return result
    print('Checking bounded local DXF/PDF alignment for unresolved traces...',flush=True)
    source = cv2.warpAffine(full,matrix,(w,h),flags=cv2.INTER_LINEAR)
    total_recovered = 0
    for radius in LOCAL_SEARCH_RADII_PX:
        unresolved = result['labels']<0
        if not unresolved.any(): break
        shifts, records = estimate_local_shifts(source,pdf_ink,scaled,unresolved,radius)
        for record in records:
            record['search_radius_work_pixels'] = float(radius)
            record['label_recovered'] = False
        result['local_diagnostics'].extend(records)
        eligible = np.array([r['trace_id'] for r in records if r['accepted']],dtype=int)
        result['local_shift_xy'][eligible] = shifts[eligible]
        result['local_shift_validated'][eligible] = True
        print(f'Validated local shifts at radius {radius}: {len(eligible)}',flush=True)
        if not len(eligible): continue
        record_by_id={r['trace_id']:r for r in records}
        shifted=[];query_rows={}
        for i in eligible:
            candidates=record_by_id[int(i)].get('candidate_shifts_xy',[shifts[i].tolist()])
            query_rows[int(i)]=[]
            for delta_xy in candidates:
                query_rows[int(i)].append(len(shifted))
                shifted.append(scaled[i]-np.asarray(delta_xy,float)[::-1])
        fixed=match_layers(doc,layout,limits,matrix,shifted,w,h)
        def clearly_supported(row,lab):
            cov=np.r_[fixed['coverage'][row],fixed['unknown_coverage'][row]]
            distances=fixed['mean_distance'][row]
            return (cov[lab]>=.95 and cov[lab]-np.max(np.delete(cov,lab))>=.25 and
                    distances[lab]<=1.5 and fixed['p90_distance'][row,lab]<=MATCH_TOLERANCE_PX and
                    np.min(np.delete(distances,lab))-distances[lab]>=MIN_DISTANCE_GAP_PX)
        recovered=0
        for i in eligible:
            rows=query_rows[int(i)];j=rows[0];lab=int(fixed['labels'][j])
            agreed=lab>=0 and all(int(fixed['labels'][row])==lab and clearly_supported(row,lab) for row in rows)
            record_by_id[int(i)]['layer_consensus_passed']=bool(agreed)
            if not agreed: continue
            for key in ('labels','coverage','unknown_coverage','relaxed_coverage',
                        'mean_distance','p90_distance','scores','margin','suggested_labels'):
                result[key][i] = fixed[key][j]
            result['routes'][i] = 'local_alignment_recovery'
            dx,dy=shifts[i]
            result['reasons'][i] = f'Recovered by local alignment (radius={radius}, dx={dx:.1f}, dy={dy:.1f} work px); review'
            recovered += 1
        for record in records:
            record['label_recovered'] = bool(result['routes'][record['trace_id']]=='local_alignment_recovery')
        print(f'Additional labels at radius {radius}: {recovered}',flush=True)
        total_recovered += recovered
    print('Additional labels from staged local alignment:',total_recovered,flush=True)
    assert np.array_equal(result['labels'][baseline>=0],baseline[baseline>=0])
    return result


def write_viewer(traces, result, w, h, out, sha):
    data=dict(traces=[np.round(t,2).tolist() for t in traces],
        labels=result['labels'].tolist(),targets=result['multilabel_targets'].tolist(),scores=np.round(result['scores'],3).tolist(),
        margins=np.round(result['margin'],3).tolist(),reasons=result['reasons'],routes=result['routes'],
        suggested=result['suggested_labels'].tolist(),names=CLASS_NAMES,colors=COLORS,
        w=w,h=h,source_sha256=sha,algorithm='layer_matching_v27_format_thread_priority')
    template=Path(__file__).with_name('annotation_viewer.html').read_text(encoding='utf-8')
    (out/'annotations.html').write_text(template.replace('__PAYLOAD__',
        json.dumps(data,separators=(',',':')).replace('<','\\u003c')),encoding='utf-8')


def main(pdf_path=None, dxf_path=None, page_number=None, skeleton_path=None,
         traces_path=None, graph_dir=None, out_dir=None, dxf_layout=None,
         source_dpi=None):
    pdf_path = Path(PDF_PATH if pdf_path is None else pdf_path)
    dxf_path = Path(DXF_PATH if dxf_path is None else dxf_path)
    page_number = PAGE_NUMBER if page_number is None else int(page_number)
    skeleton_path = Path(SKELETON_PATH if skeleton_path is None else skeleton_path)
    traces_path = Path(TRACES_PATH if traces_path is None else traces_path)
    graph_dir = Path(GRAPH_DIR if graph_dir is None else graph_dir)
    out_dir = Path(OUT_DIR if out_dir is None else out_dir)
    dxf_layout = DXF_LAYOUT if dxf_layout is None else dxf_layout
    source_dpi = SOURCE_DPI if source_dpi is None else source_dpi
    for path in (pdf_path,dxf_path,skeleton_path,traces_path,graph_dir/'node_features.npz'):
        if not path.is_file(): raise FileNotFoundError(f'Edit the hardcoded path: {path}')
    numeric_backend=configure_labelling_gpu(USE_GPU)
    print('Labelling numeric backend:',numeric_backend,flush=True)
    print('PDF/DXF rendering, distance maps and geometry searches: CPU',flush=True)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'labelling_status.json').write_text(json.dumps(dict(status='processing',note='Only completed outputs are current.')),encoding='utf-8')
    sha=digest(traces_path)
    raw=np.load(traces_path,allow_pickle=True)
    traces=[np.asarray(t,float) for t in raw]
    if not traces or any(t.ndim!=2 or t.shape[1]!=2 or not len(t) or not np.isfinite(t).all() for t in traces):
        raise ValueError('Invalid traces; no IDs may be dropped.')
    with np.load(graph_dir/'node_features.npz',allow_pickle=False) as f:
        if str(f['source_sha256'].item())!=sha or len(f['features'])!=len(traces) or not np.array_equal(f['trace_ids'],np.arange(len(traces))):
            raise ValueError(f'Graph and traces do not match: graph nodes={len(f["features"])}, traces={len(traces)}; '
                             f'source hash matches={str(f["source_sha256"].item())==sha}. '
                             'Use the same traces_path in run_build_graph.py, rebuild into graph_dir, then rerun.')
    with Image.open(skeleton_path) as im: native_w,native_h=im.size
    factor=min(1.,WORK_MAX_SIDE/max(native_w,native_h))
    w,h=max(1,round(native_w*factor)),max(1,round(native_h*factor))
    with fitz.open(pdf_path) as pdf:
        if not 1<=page_number<=len(pdf): raise ValueError('Invalid page_number')
        page=pdf[page_number-1]
        expected=(page.rect.width*source_dpi/72,page.rect.height*source_dpi/72)
        if max(abs(expected[0]-native_w),abs(expected[1]-native_h))>2:
            raise ValueError('Skeleton size differs from PDF at SOURCE_DPI. Check page/DPI/cropping.')
        with cleaned_pdf(pdf_path) as (clean_doc,cleanup_report):
            clean_page=clean_doc[page_number-1]
            pix=clean_page.get_pixmap(matrix=fitz.Matrix(w/page.rect.width,h/page.rect.height),
                                     colorspace=fitz.csRGB,alpha=False)
        pdf_rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)
        pdf_gray=ink_grayscale(pdf_rgb)
        pdf_gray=cv2.resize(pdf_gray,(w,h),interpolation=cv2.INTER_AREA)
        del pdf_rgb,pix
    scaled=[t*np.array([h/native_h,w/native_w]) for t in traces]
    if any((t[:,0]<-1).any() or (t[:,0]>native_h).any() or (t[:,1]<-1).any() or (t[:,1]>native_w).any() for t in traces):
        raise ValueError('Trace coordinates lie outside the source image.')
    doc=ezdxf.readfile(dxf_path)
    print('DXF layouts:',list(doc.layouts.names()))
    print('DXF layers:',[l.dxf.name for l in doc.layers])
    layout=doc.layouts.get(dxf_layout)
    print('Rendering DXF preview...')
    geometry_collector=GeometryCollector()
    full,limits,front=render_dxf(doc,layout,geometry_collector=geometry_collector)
    if full.max()<32: raise ValueError('DXF preview is empty; check dxf_layout and visibility.')
    signature=dict(dxf=digest(dxf_path),pdf=digest(pdf_path),page=page_number,
                   layout=dxf_layout,limits=list(limits),native_size=[native_w,native_h],work_size=[w,h],dxf_size=list(full.shape),colour_filter=filter_signature())
    cache=out/'annotation_report.json';alignment=None
    if REUSE_ALIGNMENT and cache.exists():
        try:
            saved=json.loads(cache.read_text(encoding='utf-8')).get('alignment',{})
        except (ValueError,OSError):
            saved={}
        if saved.get('algorithm')=='automatic_v1' and saved.get('signature')==signature and saved.get('accepted'):
            quality=alignment_quality(registration_mask(full),registration_mask(255-pdf_gray),
                                      np.asarray(saved['matrix'],float),MATCH_TOLERANCE_PX)
            if (quality.get('dxf_supported',0)>=MIN_ALIGNMENT_SUPPORT and
                quality.get('pdf_supported',0)>=MIN_ALIGNMENT_SUPPORT and
                quality.get('retained_fraction',0)>=.85 and quality.get('covered_tile_fraction',0)>=.75):
                alignment=saved;alignment['quality']=quality
    if alignment is None:
        alignment=automatic_alignment(full,255-pdf_gray)
        alignment['signature']=signature
    M=np.asarray(alignment['matrix'],float)
    if not alignment['accepted']:
        (out/'annotation_report.json').write_text(json.dumps(dict(status='alignment_failed',
            message='No new labels generated. Any old label files in this folder are from a previous run.',
            alignment=alignment),indent=2),encoding='utf-8')
        raise RuntimeError('Automatic alignment is too weak. Inspect alignment in annotation_report.json. '
                           'Check dxf_layout and matching PDF page; no point selection is requested.')
    result=match_layers(doc,layout,limits,M,scaled,w,h)
    result=recover_local_matches(doc,layout,limits,M,scaled,w,h,full,255-pdf_gray,result)
    result=refine_local_alignment(geometry_collector,limits,M,WORK_MAX_SIDE,scaled,result,CLASS_NAMES)
    result=recover_geometry(geometry_collector,limits,M,WORK_MAX_SIDE,scaled,result,CLASS_NAMES,
                            tolerance=GEOMETRY_TOLERANCE_PX,angle=GEOMETRY_MAX_ANGLE_DEG)
    result=recover_entities(geometry_collector,limits,M,WORK_MAX_SIDE,scaled,result,CLASS_NAMES,
        max_offset=ENTITY_MAX_OFFSET_PX,angle=ENTITY_MAX_ANGLE_DEG,
        connected=ENTITY_CONNECTED_PATHS,short_context=ENTITY_SHORT_CONTEXT)
    result=recover_dimension_fragments(scaled,result,CLASS_NAMES)
    result=recover_text_areas(geometry_collector,limits,M,WORK_MAX_SIDE,scaled,result,CLASS_NAMES,points_on_trace)
    result=recover_scaled_text(geometry_collector,limits,M,WORK_MAX_SIDE,scaled,result,
                               CLASS_NAMES,points_on_trace,pdf_path,page_number,w,h)
    result=recover_restricted_text(geometry_collector,limits,M,WORK_MAX_SIDE,scaled,result,
                                  CLASS_NAMES,points_on_trace,pdf_path,page_number,w,h)
    result=recover_remaining_regions(scaled,result,w,h,points_on_trace)
    result['suggested_labels'][(result['labels']<0)&(result['scores']<=0)]=-1
    result=recover_coincident_labels(geometry_collector,limits,M,WORK_MAX_SIDE,scaled,result,CLASS_NAMES)
    labels=result['labels']
    np.savez_compressed(out/'label_evidence.npz',labels=labels,
        multilabel_targets=result['multilabel_targets'],
        coincident_rejection_reason=result['coincident_rejection_reason'],anchor_shift_xy=result['anchor_shift_xy'],
        anchor_shift_validated=result['anchor_shift_validated'],trace_ids=np.arange(len(traces)),
        text_area_coverage=result['text_area_coverage'],
        geometry_coverage=result['geometry_coverage'],geometry_mean_distance=result['geometry_mean_distance'],
        geometry_dominant_path=result['geometry_dominant_path'],
        entity_coverage=result['entity_coverage'],entity_mean_distance=result['entity_mean_distance'],
        entity_path_id=result['entity_path_id'],
        baseline_labels=result['baseline_labels'],local_shift_xy=result['local_shift_xy'],
        local_shift_validated=result['local_shift_validated'],
        coverage=result['coverage'],unknown_coverage=result['unknown_coverage'],
        relaxed_coverage=result['relaxed_coverage'],mean_distance=result['mean_distance'],
        p90_distance=result['p90_distance'],margin=result['margin'],
        suggested_labels=result['suggested_labels'],routes=np.asarray(result['routes']),
        source_sha256=sha,class_names=np.asarray(CLASS_NAMES),label_schema_version=LABEL_SCHEMA_VERSION,algorithm='layer_matching_v27_format_thread_priority')
    summary=dict(status='draft_not_manually_verified',source_sha256=sha,algorithm='layer_matching_v27_format_thread_priority',
        label_schema_version=LABEL_SCHEMA_VERSION,
        class_names={str(i):name for i,name in enumerate(CLASS_NAMES)},layer_class=LAYER_CLASS,
        coincident_priority={CLASS_NAMES[c]:[CLASS_NAMES[v] for v in sorted(values)] for c,values in COINCIDENT_PRIORITY.items()},
        geometry_priority_trace_ids=result['coincident_label_diagnostics']['geometry_priority_trace_ids'],
        geometry_priority_count=result['coincident_label_diagnostics']['geometry_priority_count'],
        coincidence_checks=result['coincident_label_diagnostics']['rejection_counts'],
        centreline_gap_bridges=result['coincident_label_diagnostics']['centreline_gap_bridges'],
        pdf_path=str(pdf_path.resolve()),dxf_path=str(dxf_path.resolve()),page_number=page_number,
        skeleton_path=str(skeleton_path.resolve()),source_dpi=int(source_dpi),
        traces_path=str(traces_path.resolve()),graph_dir=str(graph_dir.resolve()),
        numeric_backend=numeric_backend,
        multiple_label_traces=int((np.sum(result['multilabel_targets']==1,axis=1)>1).sum()),
        multilabel_counts={name:int((result['multilabel_targets'][:,i]==1).sum()) for i,name in enumerate(CLASS_NAMES)},
        anchor_alignment_labels_recovered=result['anchor_alignment_diagnostics']['recovered'],
        counts={name:int((labels==i).sum()) for i,name in enumerate(CLASS_NAMES)},
        unlabelled=int((labels<0).sum()),assignment_routes=dict(Counter(result['routes'])),
        min_coverage=MIN_COVERAGE,min_margin=MIN_MARGIN,tolerance_work_pixels=MATCH_TOLERANCE_PX,
        label_render_scale=LABEL_RENDER_SCALE,recovery_tolerance_work_pixels=RECOVERY_TOLERANCE_PX,
        minimum_distance_gap=MIN_DISTANCE_GAP_PX,
        local_recovery_enabled=LOCAL_RECOVERY,local_search_radii_work_pixels=list(LOCAL_SEARCH_RADII_PX),
        geometry_tolerance_work_pixels=GEOMETRY_TOLERANCE_PX,geometry_max_angle_degrees=GEOMETRY_MAX_ANGLE_DEG,
        text_area_labels_recovered=result['text_area_diagnostics']['recovered'],
        scaled_text_labels_recovered=result['scaled_text_diagnostics']['recovered'],
        page_margin_labels_recovered=result['restricted_text_diagnostics']['page_margin_recovered'],
        title_table_labels_recovered=result['residual_region_diagnostics']['title_table_recovered'],
        centreline_dash_labels_recovered=result['residual_region_diagnostics']['centreline_dashes_recovered'],
        restricted_text_labels_recovered=result['restricted_text_diagnostics']['recovered'],
        geometry_labels_recovered=result['geometry_diagnostics']['recovered'],
        entity_labels_recovered=result['entity_diagnostics']['recovered'],
        dimension_fragments_recovered=result['dimension_fragment_diagnostics']['recovered'],
        entity_max_offset_work_pixels=ENTITY_MAX_OFFSET_PX,entity_max_angle_degrees=ENTITY_MAX_ANGLE_DEG,
        pillow_max_image_pixels=Image.MAX_IMAGE_PIXELS,
        geometry_existing_label_conflicts=result['geometry_diagnostics']['existing_label_conflicts'],
        baseline_labelled=int((result['baseline_labels']>=0).sum()),
        local_shifts_validated=int(result['local_shift_validated'].sum()),
        local_labels_recovered=int(sum(r=='local_alignment_recovery' for r in result['routes'])),
        unknown_layers=[k for k in front.encountered if k not in LAYER_CLASS],
        skipped_entities=dict(front.skipped),alignment=alignment,
        note='Automatic drafts; review in annotations.html. Train with multilabel_targets in label_evidence.npz. No graph files changed.')
    (out/'annotation_report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    write_viewer(scaled,result,w,h,out,sha)
    for name in (
        'labels_draft.npy',
        'labels_multilabel_draft.npy',
        'alignment.json',
        'run_status.json',
        'pdf_fill_cleanup.json',
        'pdf_cleaned_alignment.png',
        'pdf_removed_colour.png',
        'dxf_preview.png',
        'alignment_overlay.png',
        'labelled_traces.png',
        'local_alignment_diagnostics.json',
        'anchor_alignment_diagnostics.json',
        'geometry_matching_diagnostics.json',
        'entity_matching_diagnostics.json',
        'dimension_fragment_diagnostics.json',
        'text_area_diagnostics.json',
        'scaled_text_diagnostics.json',
        'restricted_text_diagnostics.json',
        'residual_region_diagnostics.json',
        'coincident_label_diagnostics.json',
        'error.txt',
    ):
        (out/name).unlink(missing_ok=True)
    (out/'labelling_status.json').write_text(json.dumps(dict(status='completed',source_sha256=sha),indent=2),encoding='utf-8')
    print('Labelled:',int((labels>=0).sum()),'/',len(labels),'| Unlabelled:',summary['unlabelled'])
    print('Hidden geometry:',summary['multilabel_counts']['hidden_geometry'],
          '| Bend up:',summary['multilabel_counts']['bend_lines_up'],
          '| Bend down:',summary['multilabel_counts']['bend_lines_down'])
    print('Geometry overlap priority:',summary['geometry_priority_count'],
          '| Multiple-label traces:',summary['multiple_label_traces'])
    print('Inspect:',out/'annotations.html')
    print('Original traces and graphs were not modified. Review draft labels before training.')
    return summary


if __name__=='__main__':
    main()
