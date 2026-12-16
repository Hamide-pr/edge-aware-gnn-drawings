"""Label transfer for text and other annotation areas."""
import re
import unicodedata
from collections import Counter
import cv2
import fitz
import numpy as np
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ..label_schema import CLASS_NAMES, TEXT_AREA_CLASSES


def _text_samples(traces, sampler, result):
    """Reuse samples and bounds during this immutable trace-list labelling run."""
    cached=result.get('_text_sample_cache')
    key=(id(traces),id(sampler),len(traces))
    if cached is None or cached[0]!=key:
        samples=[sampler(trace)[:,::-1] for trace in traces]
        bounds=[(xy.min(0),xy.max(0)) if len(xy) else (None,None) for xy in samples]
        cached=(key,samples,bounds)
        result['_text_sample_cache']=cached
    return cached[1],cached[2]

class TextBoundsBackend(MatplotlibBackend):
    """Capture actual rendered glyph coordinates, after INSERT/text transforms."""
    def __init__(self, ax, collector):
        super().__init__(ax, adjust_figure=False)
        self.collector = collector
        self.text_capture = None

    def _capture(self, paths):
        if self.text_capture is not None:
            for path in paths:
                self.text_capture.extend((v.x, v.y) for v in path.control_vertices())

    def draw_path(self, path, properties):
        self._capture([path])
        super().draw_path(path, properties)

    def draw_filled_paths(self, paths, properties):
        paths = list(paths)
        self._capture(paths)
        super().draw_filled_paths(paths, properties)

    def draw_line(self, start, end, properties):
        if self.text_capture is not None:
            self.text_capture.extend(((start.x,start.y),(end.x,end.y)))
        super().draw_line(start,end,properties)

    def draw_solid_lines(self, lines, properties):
        lines=list(lines)
        if self.text_capture is not None:
            self.text_capture.extend((v.x,v.y) for pair in lines for v in pair)
        super().draw_solid_lines(lines,properties)


def normalized(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def transform_xy(vertices, limits, matrix, side):
    x0, x1, y0, y1 = limits
    xy = np.asarray(vertices, float).copy()
    xy[:, 0] = (xy[:, 0]-x0)*side/(x1-x0)-.5
    xy[:, 1] = (y1-xy[:, 1])*side/(y1-y0)-.5
    return xy@matrix[:, :2].T+matrix[:, 2]


def box_polygon(box):
    x0, y0, x1, y1 = box
    return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]], np.float32)


def inside(points, polygon, padding=0.):
    return np.array([cv2.pointPolygonTest(polygon, tuple(map(float,p)), True)
                     >= -padding for p in points])


def supported_frame(polylines, cls, w, h):
    """Identify a real frame from long line segments on the named DXF layer."""
    horizontal=[]; vertical=[]
    for layer, xy in polylines:
        if layer != cls: continue
        for a,b in zip(xy[:-1],xy[1:]):
            if abs(a[1]-b[1])<=1 and abs(a[0]-b[0])>=10:
                horizontal.append((min(a[0],b[0]),max(a[0],b[0]),(a[1]+b[1])/2))
            if abs(a[0]-b[0])<=1 and abs(a[1]-b[1])>=10:
                vertical.append((min(a[1],b[1]),max(a[1],b[1]),(a[0]+b[0])/2))
    def support(lines, lo, hi, position):
        intervals=sorted((max(lo,a),min(hi,b)) for a,b,p in lines
                         if abs(p-position)<=2 and b>lo and a<hi)
        total=0.; end=lo
        for a,b in intervals:
            total+=max(0.,b-max(a,end));end=max(end,b)
        return total/max(hi-lo,1.)
    candidates=[]
    if horizontal and vertical:
        candidates.append((min(a for a,b,y in horizontal),min(a for a,b,x in vertical),
                           max(b for a,b,y in horizontal),max(b for a,b,x in vertical)))
    if cls==4:
        long_h=[e for e in horizontal if e[1]-e[0]>=.45*w]
        long_v=[e for e in vertical if e[1]-e[0]>=.45*h]
        if len(long_h)>=2 and len(long_v)>=2:
            candidates.append((min(e[2] for e in long_v),min(e[2] for e in long_h),
                               max(e[2] for e in long_v),max(e[2] for e in long_h)))
    for j,(left,right,top) in enumerate(horizontal):
        for left2,right2,bottom in horizontal[j+1:]:
            if abs(left-left2)<=12 and abs(right-right2)<=12:
                candidates.append((left,min(top,bottom),right,max(top,bottom)))
    valid=[]
    for x0,y0,x1,y1 in candidates:
        if x1-x0<40 or y1-y0<20: continue
        if cls==4 and (x1-x0)*(y1-y0)<.4*w*h: continue
        sides=[support(horizontal,x0,x1,y0),support(horizontal,x0,x1,y1),
               support(vertical,y0,y1,x0),support(vertical,y0,y1,x1)]
        if (min(sides)>=.85 if cls==1 else sum(s>=.65 for s in sides)>=3):
            valid.append((x0,y0,x1,y1))
    return box_polygon(max(valid,key=lambda b:(b[2]-b[0])*(b[3]-b[1]))) if valid else None


def pdf_text_lines(path, page_number, w, h):
    regions=[]
    with fitz.open(path) as doc:
        page=doc[page_number-1]
        scale=np.array([w/page.rect.width,h/page.rect.height])
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                text=normalized(''.join(s['text'] for s in line['spans']))
                if len(text)<3: continue
                quad=fitz.recover_line_quad(line)
                points=[quad.ul,quad.ur,quad.lr,quad.ll]
                xy=np.array([tuple(p*page.rotation_matrix) for p in points])*scale
                regions.append((text,xy.astype(np.float32)))
    return regions


def text_padding(poly):
    edges=np.linalg.norm(poly-np.roll(poly,1,axis=0),axis=1)
    return min(6.,max(2.,.35*float(edges.min())))


def nearby_dxf_text(poly, dpoly):
    overlap,_=cv2.intersectConvexConvex(poly,dpoly)
    if overlap/max(1.,min(cv2.contourArea(poly),cv2.contourArea(dpoly)))>=.15:
        return True
    a=poly.mean(0);b=dpoly.mean(0)
    edges=np.r_[np.linalg.norm(poly-np.roll(poly,1,axis=0),axis=1),
                np.linalg.norm(dpoly-np.roll(dpoly,1,axis=0),axis=1)]
    span=float(edges.max());height=float(edges.min())
    return np.linalg.norm(a-b)<=max(8.,.3*span+2*height)


def recover_restricted_text(collector, limits, matrix, side, traces, result,
                            names, sampler, pdf_path, page_number, w, h):
    before=result['labels'].copy()
    lines=collector.work_polylines(limits,matrix,side)
    border=supported_frame(lines,4,w,h)
    title=supported_frame(lines,1,w,h)
    pdf_regions=pdf_text_lines(pdf_path,page_number,w,h)
    dxf_regions=[]
    for cls,text,vertices in collector.rendered_text_areas:
        if cls not in (0,4): continue
        xy=transform_xy(vertices,limits,matrix,side)
        if len(xy)<3 or not np.isfinite(xy).all(): continue
        polygon=cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32)))
        if cv2.contourArea(polygon)<1: continue
        dxf_regions.append((cls,normalized(text),polygon))
    samples,sample_bounds=_text_samples(traces,sampler,result)
    margin_ids=[]
    if border is not None:
        for i in np.flatnonzero(before<0):
            xy=samples[i]
            if not len(xy) or inside(xy,border,1.).any(): continue
            if (xy[:,0]<0).any() or (xy[:,0]>=w).any() or (xy[:,1]<0).any() or (xy[:,1]>=h).any():
                continue
            result['labels'][i]=4
            result['suggested_labels'][i]=4
            result['scores'][i]=1.
            result['margin'][i]=0.
            result['routes'][i]='page_margin_recovery'
            result['reasons'][i]='Recovered in PDF margin outside DXF FORMAT frame; review'
            margin_ids.append(int(i))
    accepted_regions=[]
    region_checks=[]
    for pdf_id,(text,poly) in enumerate(pdf_regions):
        region=dict(pdf_region_id=pdf_id,text_length=len(text),reason='')
        region_checks.append(region)
        padding=text_padding(poly)
        lo=poly.min(0)-padding;hi=poly.max(0)+padding
        contain=np.array([
            inside(xy,poly,padding).mean() if len(xy) and
            not ((high<lo).any() or (low>hi).any()) else 0.
            for xy,(low,high) in zip(samples,sample_bounds)])
        region['unresolved_inside']=int(((before<0)&(contain>=.95)).sum())
        if not region['unresolved_inside']:
            region['reason']='no_unresolved_trace_inside_pdf_text';continue
        if title is None or not inside(poly,title).all():
            region['reason']='outside_title_table';continue
        cls=0
        region['candidate_class']=names[cls]
        known=(contain>=.95)&(before>=0)
        anchors=int((known&(before==cls)).sum())
        purity=anchors/max(1,int(known.sum()))
        region.update(same_class_anchors=anchors,anchor_purity=purity)
        if anchors<2 or purity<.90:
            region['reason']='insufficient_same_line_label_support';continue
        candidates=[]
        for cls,word,dpoly in dxf_regions:
            if cls!=0 or not nearby_dxf_text(poly,dpoly): continue
            if not inside(dpoly,title,2).all(): continue
            candidates.append((' '+text+' ') in (' '+word+' '))
        if not candidates:
            region['reason']='no_nearby_dxf_text_on_expected_layer';continue
        region.update(reason='supported',nearby_dxf_objects=len(candidates),
                      wording_matches=any(candidates),padding_work_pixels=padding)
        accepted_regions.append((pdf_id,0,contain,anchors))
    records=[]
    for i in np.flatnonzero(before<0):
        if result['labels'][i]>=0:
            records.append(dict(trace_id=int(i),accepted=True,
                                candidate_class='page_format',reason='page_margin_recovery'))
            continue
        hits=[r for r in accepted_regions if r[2][i]>=.95]
        record=dict(trace_id=int(i),accepted=False)
        records.append(record)
        if len(hits)!=1:
            nearest=sorted([(r['pdf_region_id'],float(inside(samples[i],pdf_regions[r['pdf_region_id']][1],
                                                            text_padding(pdf_regions[r['pdf_region_id']][1])).mean()),r['reason'])
                            for r in region_checks if r['unresolved_inside']],key=lambda x:-x[1])[:2]
            record.update(reason='no_unique_supported_restricted_text_region',
                          candidate_regions=len(hits),nearest_pdf_regions=nearest)
            continue
        pdf_id,cls,contain,anchors=hits[0]
        record.update(pdf_region_id=pdf_id,candidate_class=names[cls],
                      containment=float(contain[i]),same_layer_anchors=anchors)
        raster=np.r_[result['coverage'][i],result['unknown_coverage'][i]]
        geometry=result['geometry_coverage'][i]
        if np.max(geometry)>=.50 or np.max(np.delete(raster,cls))>=.50:
            record['reason']='nontext_geometry_or_competing_layer';continue
        result['labels'][i]=cls
        result['suggested_labels'][i]=cls
        result['scores'][i]=contain[i]
        result['margin'][i]=0.
        result['routes'][i]='restricted_text_recovery'
        result['reasons'][i]='Recovered from matching PDF/DXF text in permitted region; review'
        record.update(accepted=True,reason='restricted_text_recovery')
    result['restricted_text_diagnostics']=dict(
        format_frame_detected=border is not None,title_frame_detected=title is not None,
        page_margin_recovered=len(margin_ids),page_margin_trace_ids=margin_ids,
        pdf_text_lines=len(pdf_regions),rendered_dxf_text_objects=len(dxf_regions),
        supported_regions=len(accepted_regions),recovered=int(((before<0)&(result['labels']>=0)).sum()),
        pdf_region_checks=region_checks,traces=records,note='Any wholly exterior trace between '
        'the DXF FORMAT frame and the PDF page edge is page_format. The frame is a location '
        'boundary, not a separate detected semantic class. TITLE_TEXT recovery requires PDF '
        'text, nearby DXF text, two frozen anchors and 95% containment. Missing evidence '
        'leaves a trace unresolved.')
    assert np.array_equal(result['labels'][before>=0],before[before>=0])
    print('Restricted text recovery:',result['restricted_text_diagnostics']['recovered'],flush=True)
    print('Text region checks:',{k:result['restricted_text_diagnostics'][k] for k in
          ('format_frame_detected','page_margin_recovered','title_frame_detected','supported_regions')},flush=True)
    return result


def recover_remaining_regions(traces, result, w, h, sampler):
    """Use existing TITLE table strokes and neighbouring centreline dashes."""
    before=result['labels'].copy()
    samples,_=_text_samples(traces,sampler,result)
    title_structure=[xy for xy,cls in zip(samples,before) if cls==1 and len(xy)]
    title_frame=None
    title_anchors=0
    if title_structure:
        strokes=np.concatenate(title_structure)
        lo=strokes.min(0);hi=strokes.max(0)
        width,height=hi-lo
        if width>=30 and height>=20 and width*height<=.3*w*h:
            frame=box_polygon((lo[0],lo[1],hi[0],hi[1]))
            title_anchors=sum(len(xy)>0 and inside(xy,frame,1.).all()
                              for xy,cls in zip(samples,before) if cls==0)
            if title_anchors>=5:
                title_frame=frame
    title_ids=[]
    if title_frame is not None:
        for i in np.flatnonzero(before<0):
            xy=samples[i]
            if not len(xy) or not inside(xy,title_frame,1.).all(): continue
            result['labels'][i]=0
            result['suggested_labels'][i]=0
            result['scores'][i]=1.
            result['margin'][i]=0.
            result['routes'][i]='title_table_interior_recovery'
            result['reasons'][i]='Recovered inside TITLE structure with existing TITLE_TEXT anchors; review'
            title_ids.append(int(i))

    def segment(xy):
        if len(xy)<2: return None
        a,b=xy[0],xy[-1]
        length=float(np.linalg.norm(b-a))
        if length<2: return None
        return a,b,(b-a)/length,length

    known=[]
    for j in np.flatnonzero(before==6):
        s=segment(samples[j])
        if s is not None: known.append((int(j),s))
    dash_ids=[];dash_checks=[]
    for i in np.flatnonzero(before<0):
        if result['labels'][i]>=0: continue
        s=segment(samples[i]);record=dict(trace_id=int(i),accepted=False)
        dash_checks.append(record)
        if s is None:record['reason']='too_short_or_closed';continue
        a,b,d,length=s
        if length>35 or np.max(result['geometry_coverage'][i])>=.50:
            record['reason']='not_an_isolated_short_dash';continue
        anchors=[]
        for j,(p,q,e,n) in known:
            if abs(float(np.dot(d,e)))<.985: continue
            perpendicular=np.max(np.abs(np.cross(d,np.stack((p-a,q-a)))))
            if perpendicular>2.: continue
            t0,t1=sorted((float(np.dot(p-a,d)),float(np.dot(q-a,d))))
            gap=max(0.,t0-length,-t1)
            if gap>max(12.,2.*length): continue
            anchors.append((gap,j))
        record['centreline_neighbours']=[j for _,j in sorted(anchors)[:3]]
        if len(anchors)<2:
            record['reason']='fewer_than_two_collinear_centreline_dashes';continue
        raster=np.r_[result['coverage'][i],result['unknown_coverage'][i]]
        record['competing_raster_support']=float(np.max(np.delete(raster,6)))
        record['raster_conflict_overridden_by_two_neighbours']=(
            record['competing_raster_support']>=.50)
        result['labels'][i]=6
        result['suggested_labels'][i]=6
        result['scores'][i]=1.
        result['margin'][i]=0.
        result['routes'][i]='centreline_dash_recovery'
        result['reasons'][i]='Recovered from two collinear labelled centreline dashes; review'
        dash_ids.append(int(i));record.update(accepted=True,reason='centreline_dash_recovery')
    result['residual_region_diagnostics']=dict(
        title_structure_envelope_valid=title_frame is not None,
        title_text_anchors_inside=int(title_anchors),
        title_table_recovered=len(title_ids),title_table_trace_ids=title_ids,
        centreline_dashes_recovered=len(dash_ids),centreline_dash_trace_ids=dash_ids,
        centreline_checks=dash_checks,
        note='Existing labels never changed. TITLE interior requires a compact TITLE '
        'structure envelope and five existing TITLE_TEXT anchors. Centreline dash '
        'requires two frozen collinear centreline neighbours and no competing '
        'raster/geometry evidence. Review new labels before training.')
    assert np.array_equal(before[before>=0],result['labels'][before>=0])
    print('TITLE interior recovery:',len(title_ids),'| centreline dashes:',len(dash_ids),flush=True)
    return result


def recover_text_areas(collector, limits, matrix, side, traces, result, names, sampler):
    areas=[]
    for cls,vertices in collector.text_areas:
        xy=transform_xy(vertices,limits,matrix,side)
        if not np.isfinite(xy).all(): continue
        polygon=cv2.convexHull(xy.astype(np.float32)).reshape(-1,2)
        if len(polygon)<3 or cv2.contourArea(polygon)<1: continue
        areas.append((cls,polygon))
    before=result['labels'].copy()
    n=len(traces);k=len(names)
    coverage=np.zeros((n,len(areas)),np.float32)
    samples,_=_text_samples(traces,sampler,result)
    for j,(_,polygon) in enumerate(areas):
        low=polygon.min(0)-2.; high=polygon.max(0)+2.
        for i,xy in enumerate(samples):
            if (xy.max(0)<low).any() or (xy.min(0)>high).any(): continue
            coverage[i,j]=np.mean([
                cv2.pointPolygonTest(polygon,(float(p[0]),float(p[1])),True)>=-2.
                for p in xy
            ])
    anchors=[];purities=[]
    for j,(cls,_) in enumerate(areas):
        contained=(coverage[:,j]>=.95)&(before>=0)
        same=contained&(before==cls)
        anchors.append(int(same.sum()))
        purities.append(float(same.sum()/max(1,contained.sum())))
    records=[]
    for i in np.flatnonzero(before<0):
        record=dict(trace_id=int(i),accepted=False)
        records.append(record)
        if not len(areas) or coverage[i].max()==0:
            record['reason']='no_DXF_text_area_support';continue
        j=int(coverage[i].argmax());cls=areas[j][0]
        other=float(np.max(np.delete(coverage[i],j))) if len(areas)>1 else 0.
        record.update(text_area_id=j,candidate_class=names[cls] if cls>=0 else 'unknown',
                      containment=float(coverage[i,j]),other_area_support=other,
                      same_layer_anchors=anchors[j],anchor_purity=purities[j])
        if cls not in TEXT_AREA_CLASSES:
            record['reason']='unsupported_or_unknown_text_layer';continue
        raster=np.r_[result['coverage'][i],result['unknown_coverage'][i]]
        geometry=result['geometry_coverage'][i]
        if coverage[i,j]<.95 or other>.25:
            record['reason']='partial_or_overlapping_text_areas'
        elif anchors[j]<2 or purities[j]<.90:
            record['reason']='insufficient_same_object_label_support'
        elif np.max(np.delete(raster,cls))>=.50 or np.max(np.delete(geometry,cls))>=.50:
            record['reason']='competing_raster_or_geometry_layer'
        else:
            record.update(accepted=True,reason='text_area_recovery')
            result['labels'][i]=cls
            result['suggested_labels'][i]=cls
            result['scores'][i]=coverage[i,j]
            result['margin'][i]=coverage[i,j]-other
            result['routes'][i]='text_area_recovery'
            result['reasons'][i]=f'Recovered inside one DXF text area with {anchors[j]} agreeing labelled traces; review'
    result['text_area_diagnostics']=dict(
        text_areas=len(areas),padding_work_pixels=2.,minimum_containment=.95,
        minimum_anchors=2,minimum_anchor_purity=.90,
        recovered=int(((before<0)&(result['labels']>=0)).sum()),traces=records,
        note='DXF text bounds are approximate, especially MTEXT. Require unique area and same-object anchors; no outside-page class rule, no OCR, no iterative propagation.')
    result['text_area_coverage']=coverage
    assert np.array_equal(result['labels'][before>=0],before[before>=0])
    print('Additional labels from DXF text areas:',result['text_area_diagnostics']['recovered'],flush=True)
    return result


TEXT_CLASSES = TEXT_AREA_CLASSES | {9, 11}


def text_key(text):
    return ''.join(unicodedata.normalize('NFKC',str(text)).casefold().split())


def _box(vertices):
    points=np.asarray(vertices,np.float32).reshape(-1,2)
    if len(points)<3 or not np.isfinite(points).all():return None
    poly=cv2.boxPoints(cv2.minAreaRect(points))
    return poly if cv2.contourArea(poly)>=1 else None


def _axes(poly):
    edges=np.roll(poly,-1,axis=0)-poly
    lengths=np.linalg.norm(edges,axis=1)
    j=int(lengths.argmax());length=float(lengths[j]);height=float(lengths.min())
    return length,max(height,.1),edges[j]/max(length,.1)


def _compatible(a,b):
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32)
    la,ha,ua=_axes(a);lb,hb,ub=_axes(b)
    if not .25<=la/lb<=4 or not .25<=ha/hb<=4:return False
    if min(la/ha,lb/hb)>=2 and abs(float(ua@ub))<np.cos(np.radians(15)):
        return False
    overlap,_=cv2.intersectConvexConvex(a,b)
    if overlap/max(1.,min(cv2.contourArea(a),cv2.contourArea(b)))>=.15:return True
    corner=float(np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2).min())
    center=float(np.linalg.norm(a.mean(0)-b.mean(0)))
    return corner<=max(8.,2*max(ha,hb)) and center<=.55*max(la,lb)+2*max(ha,hb)


def pdf_regions(pdf_path,page_number,w,h,wanted):
    """Native PDF line/span/word groups with rotated quadrilaterals."""
    regions=[];seen=set()
    if not wanted:return regions
    max_length=max(map(len,wanted))
    with fitz.open(pdf_path) as doc:
        page=doc[page_number-1]
        scale=np.array([w/page.rect.width,h/page.rect.height])
        def add(text,quad):
            key=text_key(text)
            if key not in wanted:return
            xy=np.array([tuple(p*page.rotation_matrix) for p in
                         (quad.ul,quad.ur,quad.lr,quad.ll)])*scale
            poly=_box(xy)
            if poly is None:return
            identity=(key,tuple(np.round(poly.mean(0),1)),tuple(np.round(np.sort(np.linalg.norm(np.roll(poly,-1,axis=0)-poly,axis=1)),1)))
            if identity in seen:return
            seen.add(identity);regions.append((key,poly))
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                spans=line.get('spans',[])
                if not spans:continue
                add(''.join(s['text'] for s in spans),fitz.recover_line_quad(line))
                for span in spans:add(span['text'],fitz.recover_quad(line['dir'],span))
                words=[]
                for span in spans:
                    words.append((span['text'],span))
                for start in range(len(words)):
                    text=''
                    for end in range(start,min(len(words),start+64)):
                        text+=words[end][0]
                        if len(text_key(text))>max_length:break
                        if end>start and text_key(text) in wanted:
                            add(text,fitz.recover_line_quad(line,spans=[x[1] for x in words[start:end+1]]))
        groups={}
        for word in page.get_text('words'):
            groups.setdefault((word[5],word[6]),[]).append(word)
        for words in groups.values():
            words.sort(key=lambda word:word[7])
            for start in range(len(words)):
                text=''
                for end in range(start,min(len(words),start+64)):
                    text+=words[end][4]
                    key=text_key(text)
                    if len(key)>max_length:break
                    if key not in wanted:continue
                    group=words[start:end+1]
                    rect=fitz.Rect(min(x[0] for x in group),min(x[1] for x in group),
                                   max(x[2] for x in group),max(x[3] for x in group))
                    add(text,fitz.Quad(rect.tl,rect.tr,rect.bl,rect.br))
    return regions


def recover_scaled_text(collector,limits,matrix,side,traces,result,names,sampler,
                        pdf_path,page_number,w,h):
    before=result['labels'].copy();objects=[]
    for cls,text,vertices in collector.rendered_text_areas:
        key=text_key(text)
        if cls not in TEXT_CLASSES or len(key)<2:continue
        poly=_box(transform_xy(vertices,limits,matrix,side))
        if poly is not None:objects.append((int(cls),key,poly))
    regions=pdf_regions(pdf_path,page_number,w,h,{key for _,key,_ in objects})
    samples,bounds=_text_samples(traces,sampler,result)
    groups=[];checks=[];conflicts=0
    for region_id,(key,poly) in enumerate(regions):
        candidates=[(cls,p) for cls,text,p in objects if text==key and _compatible(poly,p)]
        classes={cls for cls,_ in candidates}
        record=dict(pdf_region_id=region_id,text_length=len(key),nearby_exact_matches=len(candidates))
        checks.append(record)
        if len(classes)!=1:
            record['reason']='no_unique_local_class';continue
        cls=next(iter(classes));_,height,_=_axes(poly)
        pad=min(2.,max(.5,.08*height))
        lo=poly.min(0)-pad;hi=poly.max(0)+pad
        contains=np.array([float(inside(xy,poly,pad).mean()) if
                          not ((high<lo).any() or (low>hi).any()) else 0.
                          for xy,(low,high) in zip(samples,bounds)])
        known=(contains>=.98)&(before>=0)
        other=known&(before!=cls)
        if other.any():
            conflicts+=int(other.sum());record.update(reason='accepted_label_conflict',conflicting_traces=int(other.sum()));continue
        record.update(reason='supported',candidate_class=names[cls],padding_work_pixels=pad)
        groups.append((region_id,cls,contains))
    records=[]
    for i in np.flatnonzero(before<0):
        hits=[(region_id,cls) for region_id,cls,contains in groups if contains[i]>=.98]
        classes={cls for _,cls in hits}
        if not hits:continue
        rec=dict(trace_id=int(i),accepted=False,pdf_region_ids=[p for p,_ in hits]);records.append(rec)
        if len(classes)!=1:
            rec['reason']='overlapping_pdf_text_classes';continue
        cls=next(iter(classes));rec['candidate_class']=names[cls]
        raster=np.r_[result['coverage'][i],result['unknown_coverage'][i]]
        geometry=result['geometry_coverage'][i]
        if np.max(np.delete(raster,cls))>=.5 or np.max(np.delete(geometry,cls))>=.5:
            rec['reason']='competing_raster_or_geometry_class';continue
        result['labels'][i]=cls;result['suggested_labels'][i]=cls
        result['scores'][i]=1.;result['margin'][i]=0.
        result['routes'][i]='scaled_text_recovery'
        result['reasons'][i]='Recovered by exact nearby PDF/DXF text match using PDF text bounds; review'
        rec.update(accepted=True,reason='scaled_text_recovery')
    assert np.array_equal(result['labels'][before>=0],before[before>=0])
    recovered=int(((before<0)&(result['labels']>=0)).sum())
    result['scaled_text_diagnostics']=dict(recovered=recovered,dxf_text_objects=len(objects),
        matching_native_pdf_regions=len(regions),supported_regions=len(groups),
        accepted_label_conflicts=conflicts,regions=checks,traces=records,
        rejection_counts=dict(Counter(r['reason'] for r in checks if r['reason']!='supported')),
        note='No OCR or text/coordinates in diagnostics. Exact wording plus local orientation/size/proximity checks. Existing labels retained; missing native PDF text stays unresolved. Scores indicate text-region containment, not confidence.')
    print('Additional labels from scale-aware native text:',recovered,flush=True)
    return result
