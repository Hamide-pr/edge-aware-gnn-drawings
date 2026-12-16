"""Step 3: build one trace graph per drawing page.

Run from the project folder:
    python -m core.graph.run_build_graph
"""
import json
import hashlib
import re
import traceback
from time import perf_counter
from pathlib import Path
import numpy as np
from dataclasses import asdict
from .graph_core import (load_traces, endpoint_topology, normalise_traces, build_node_features,
                         load_graph_arrays, mm_per_pixel, stroke_widths_mm,
                         NODE_FEATURE_COUNT, EDGE_FEATURE_COUNT)
from .edge_construction import build_edges, EdgeConfig, POLICY

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACING_FOLDER = PROJECT_ROOT / 'output/traces'
BINARY_FOLDER = PROJECT_ROOT / 'output/skeletons'
SOURCE_DPI = 1000
GRAPH_OUTPUT_FOLDER = PROJECT_ROOT / 'output/graphs'
ACTION = 'build'  # 'build' or 'verify' (CPU/GPU check on synthetic cases)
PART_FILTER = None  # None = all parts, or a set of part names
USE_GPU = True
SKIP_COMPLETED = True
CONTINUE_ON_ERROR = True
N_SAMPLES = 4
SCHEMA = 'TGO_graph_v3'
# Radii are fractions of the drawing size
EDGE_CONFIG = EdgeConfig(
    junction_tolerance_px=1e-5,
    continuation_radius=.005,
    continuation_max_gap_px=64.,
    continuation_length_ratio=3.0,
    continuation_angle_deg=20.,
    continuation_offset_ratio=.20,
    continuation_offset_px=5.0,
    max_continuation_neighbors=2,
    context_radius=.03,
    max_context_neighbors=4)
# Single page (used only when build_one() is called without paths)
TRACES_PATH = TRACING_FOLDER/'example/example_page1_02_tracing/traces_intersection_split.npy'
OUT_DIR = GRAPH_OUTPUT_FOLDER/'example/example_page1_03_graph'
BINARY_PATH = BINARY_FOLDER/'example/example_page1_03_binary.png'


def build_one(traces_path=None, out_dir=None, binary_path=None):
    total_started=perf_counter()
    if USE_GPU:
        from .graph_gpu import require_cuda, build_node_features_cuda, cp
        print('Graph CUDA enabled:',require_cuda(),flush=True)
        node_builder=build_node_features_cuda

    else:
        node_builder=build_node_features

    traces_path = Path(TRACES_PATH) if traces_path is None else Path(traces_path)
    out_dir = Path(OUT_DIR) if out_dir is None else Path(out_dir)
    binary_path = Path(BINARY_PATH) if binary_path is None else Path(binary_path)
    if N_SAMPLES!=4:raise ValueError('Keep N_SAMPLES=4 for the 30-node-feature schema')
    mmpx=mm_per_pixel(SOURCE_DPI)
    print("Input traces:", traces_path)
    print("Binary image:", binary_path)
    print("Output folder:", out_dir)
    traces,digest=load_traces(traces_path)
    for i,t in enumerate(traces):
        closed=len(t)>2 and np.array_equal(t[0],t[-1])
        if closed:
            ring=t[:-1]
            if len(ring)>2 and tuple(ring[-1])<tuple(ring[1]):ring=np.vstack([ring[0],ring[:0:-1]])
            traces[i]=np.vstack([ring,ring[0]])
        elif tuple(t[-1])<tuple(t[0]):traces[i]=t[::-1].copy()
    out=out_dir
    out.mkdir(parents=True,exist_ok=True)
    norm=normalise_traces(traces)
    endpoints,clusters,branch_counts=endpoint_topology(traces,EDGE_CONFIG.junction_tolerance_px)
    print('Measuring stroke widths on the binary image...',flush=True)
    widths,width_info=stroke_widths_mm(traces,binary_path,mmpx)
    print('Stroke width (mm) p5/median/p95: %.3f / %.3f / %.3f'%(
        width_info['width_mm_p5'],width_info['width_mm_median'],width_info['width_mm_p95']),flush=True)
    print('Building node features...',flush=True)
    node_started=perf_counter()
    x,names=node_builder(traces,norm.traces,branch_counts,widths,mmpx)
    node_seconds=perf_counter()-node_started
    config=EDGE_CONFIG
    print('Building junction, continuation and context edges...',flush=True)
    edge_started=perf_counter()
    edge=build_edges(traces,endpoints,clusters,norm.scale,config,
                     mm_per_px=mmpx,widths_mm=widths,use_gpu=USE_GPU)
    edge_seconds=perf_counter()-edge_started
    np.savez_compressed(out/'node_features.npz',features=x,feature_names=np.asarray(names),
        trace_ids=np.arange(len(traces)),source_sha256=digest,scale=norm.scale,offset=norm.offset,
        n_samples=N_SAMPLES,source_dpi=SOURCE_DPI,schema_version=SCHEMA,graph_policy=POLICY)
    np.savez_compressed(out/'edges.npz',edge_index=edge['edge_index'],edge_attr=edge['edge_attr'],
        edge_type=edge['edge_type'],junction_id=edge['junction_id'],n_traces=len(traces),
        edge_feature_names=np.asarray(edge['edge_feature_names']),source_sha256=digest,
        edge_anchor_start=edge['edge_anchor_start'],edge_anchor_end=edge['edge_anchor_end'],graph_policy=POLICY,
        source_dpi=SOURCE_DPI,schema_version=SCHEMA)
    nodes,edges=load_graph_arrays(out/'node_features.npz',out/'edges.npz')
    if USE_GPU:
        node_degree=cp.asnumpy(cp.bincount(cp.asarray(edge['edge_index'][0]),minlength=len(traces)))
    else:
        node_degree=np.bincount(edge['edge_index'][0],minlength=len(traces))
    report={'schema_version':SCHEMA,'source':str(traces_path.resolve()),'source_sha256':digest,
        'binary_image':str(binary_path.resolve()),'source_dpi':SOURCE_DPI,'stroke_width':width_info,
        'nodes':len(traces),'node_features':len(names),'edge_features':len(edge['edge_feature_names']),
        'undirected_relations':{str(et):int((edge['edge_type']==et).sum()//2) for et in (0,1,2)},
        'relation_names':{'0':'shared_junction','1':'possible_continuation','2':'nearby_context'},
        'isolated_nodes':int((node_degree==0).sum()),'mean_incident_relations':float(node_degree.mean()),
        'max_incident_relations':int(node_degree.max()),'edge_config':edge['config'],
        'junction_tolerance_pixels':EDGE_CONFIG.junction_tolerance_px,'node_feature_names':names,
        'edge_feature_names':edge['edge_feature_names'],'graph_policy':POLICY,'relation_diagnostics':edge['diagnostics'],
        'note':'No training. Geometry relations are candidates, not semantic ground truth. NPZ arrays contain raw numeric features.'}
    report['backend']='CUDA numeric features; CPU spatial searches/topology/I/O' if USE_GPU else 'CPU'
    report['stage_seconds']={'node_features':round(node_seconds,4),
                             'edge_construction':round(edge_seconds,4),
                             'total_before_report_save':round(perf_counter()-total_started,4)}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Nodes: {len(traces)} | node features: {x.shape[1]} | edge features: {edge['edge_attr'].shape[1]}")
    print('Undirected relations:',report['undirected_relations'])
    print('Isolated nodes:',report['isolated_nodes'])
    print('Saved:',out.resolve())
    print('Raw NPZ features saved. Existing model_learning code fits its own training-only scaler.')
    print('Continuation diagnostics:',edge['diagnostics'])
    return report


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, data):
    import os, uuid, time
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
        for attempt in range(5):
            try:os.replace(temporary,path);break
            except PermissionError:
                if attempt==4:raise
                time.sleep(.05*(attempt+1))
    finally:
        if temporary.exists():temporary.unlink()


def _run_jobs(jobs, summary_path, status_name, required_outputs, code_files,
              worker, skip_completed=True, continue_on_error=True, settings=None):
    """Sequential batch with per-page input/code hashes and recoverable failures."""
    if not jobs:
        raise FileNotFoundError("No ready part/page inputs were found. Check the configured folder.")
    jobs.sort(key=lambda job: (job['part'].casefold(), job['page']))
    seen = set()
    for job in jobs:
        key = (job['part'].casefold(), job['page'])
        if key in seen:
            raise ValueError(f"Duplicate inputs for {job['part']}, page {job['page']}")
        seen.add(key)
    code_signature = {Path(p).name: _sha256(p) for p in code_files}
    summary = {'found_pages': len(jobs), 'pages': []}
    print(f"Found {len(jobs)} ready pages.", flush=True)
    for index, job in enumerate(jobs, 1):
        out = Path(job['output_folder'])
        out.mkdir(parents=True, exist_ok=True)
        status_path = out / status_name
        record = dict(job)
        start = perf_counter()
        try:
            signature = {'input_sha256': {str(p): _sha256(p) for p in job['inputs']},
                         'code_sha256': code_signature,'settings':settings}
            record['signature'] = signature
            previous = {}
            if skip_completed and status_path.is_file():
                try:
                    previous = json.loads(status_path.read_text(encoding='utf-8'))
                except (ValueError, OSError):
                    pass
            if (previous.get('status') == 'completed'
                    and previous.get('signature') == signature
                    and all((out/name).is_file() for name in required_outputs)):
                record.update(status='skipped_completed', result=previous.get('result'))
                print(f"[{index}/{len(jobs)}] Already completed: {job['part']}_page{job['page']}", flush=True)
            else:
                print(f"[{index}/{len(jobs)}] Processing: {job['part']}_page{job['page']}", flush=True)
                record['status'] = 'processing'
                _write_json(status_path, record)
                record['result'] = worker(job)
                record['status'] = 'completed'
                _write_json(status_path, record)
        except Exception as exc:
            record.update(status='failed', error=f"{type(exc).__name__}: {exc}")
            (out/'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
            _write_json(status_path, record)
            print(f"FAILED: {job['part']}_page{job['page']}: {exc}", flush=True)
        record['elapsed_seconds'] = round(perf_counter()-start, 3)
        if record['status'] != 'skipped_completed':
            _write_json(status_path, record)
        summary['pages'].append(record)
        summary['counts'] = {status: sum(p['status'] == status for p in summary['pages'])
                             for status in ('completed', 'skipped_completed', 'failed')}
        _write_json(summary_path, summary)
        if record['status'] == 'failed' and not continue_on_error:
            raise RuntimeError(f"Page failed; see {out/'error.txt'}")
    print('Batch finished:', summary['counts'], flush=True)
    print('Summary:', summary_path, flush=True)
    if summary['counts']['failed']:
        raise RuntimeError(f"Some pages failed; successful outputs are saved. Inspect {summary_path}")
    return summary


def _part_page(folder, suffix):
    match = re.fullmatch(r"(.+)_page([1-9]\d*)" + re.escape(suffix), folder.name)
    if match is None or match[1].casefold() != folder.parent.name.casefold():
        raise ValueError(f"Expected PART/PART_pageN{suffix} folder: {folder}")
    return match[1], int(match[2])


def _ready_status(folder, name):
    path = folder/name
    if not path.is_file():
        return True
    try:
        status = json.loads(path.read_text(encoding='utf-8')).get('status')
    except (ValueError, OSError):
        return False
    return status == 'completed'


def batch_main():
    root = Path(TRACING_FOLDER)
    if not root.is_dir():
        raise FileNotFoundError(f"Tracing folder does not exist: {root}")
    jobs=[]
    for source in sorted(root.rglob('traces_intersection_split.npy')):
        part,page=_part_page(source.parent, '_02_tracing')
        if PART_FILTER is not None and part not in PART_FILTER:continue
        if not _ready_status(source.parent, 'tracing_status.json'):
            print('Skipping unfinished/failed tracing:',source,flush=True)
            continue
        binary=Path(BINARY_FOLDER)/part/f'{part}_page{page}_03_binary.png'
        if not binary.is_file():
            print('Skipping (binary image missing):',binary,flush=True)
            continue
        inputs=[str(source.resolve()),str(binary.resolve())]
        jobs.append(dict(part=part,page=page,inputs=inputs,
                         traces_path=str(source.resolve()),binary_path=str(binary.resolve()),
                         output_folder=str(Path(GRAPH_OUTPUT_FOLDER)/part/f'{part}_page{page}_03_graph')))
    files=[Path(__file__).with_name(name) for name in
        ['__init__.py','run_build_graph.py','graph_core.py','edge_construction.py','graph_gpu.py']]
    required=['node_features.npz','edges.npz','report.json']
    print('CUDA numeric graph features; CPU candidate decisions.' if USE_GPU else 'Graph construction: CPU.',flush=True)
    return _run_jobs(jobs,Path(GRAPH_OUTPUT_FOLDER)/'batch_graph_summary.json',
                     'graph_status.json',required,files,
                     lambda job: build_one(job['traces_path'],job['output_folder'],job['binary_path']),
                     SKIP_COMPLETED,CONTINUE_ON_ERROR,dict(use_gpu=USE_GPU,n_samples=N_SAMPLES,source_dpi=SOURCE_DPI,
                     schema=SCHEMA,edge_config=asdict(EDGE_CONFIG),policy=POLICY))


def main(traces_path=None,out_dir=None,binary_path=None):
    if ACTION=='verify':return verify_backend()
    if ACTION!='build':raise ValueError('Set ACTION to build or verify')
    if traces_path is not None or out_dir is not None or binary_path is not None:
        return build_one(traces_path,out_dir,binary_path)
    return batch_main()


def verify_backend(check_gpu=True):
    """Checks on small synthetic cases. No drawing files are used."""
    reference=np.array([[10000.,10000.],[10001.,10000.]])
    cases=[
        ('short_dash_equal_gap',[[[0,0],[0,5]],[[0,10],[0,15]]],1,0),
        ('valid_30_pixel_gap',[[[0,0],[0,40]],[[0,70],[0,110]]],1,0),
        ('valid_short_gap',[[[0,0],[0,20]],[[0,24],[0,44]]],1,0),
        ('gap_above_pixel_cap',[[[0,0],[0,20]],[[0,85],[0,105]]],0,0),
        ('gap_too_large_for_short_trace',[[[0,0],[0,4]],[[0,10],[0,14]]],0,0),
        ('parallel_offset',[[[0,0],[0,20]],[[2,24],[2,44]]],0,0),
        ('wrong_direction',[[[0,0],[0,20]],[[0,24],[20,24]]],0,0),
        ('obstructed_gap',[[[0,0],[0,20]],[[0,24],[0,44]],[[-5,22],[5,22]]],0,0),
        ('nonterminal_endpoint',[[[0,0],[0,20]],[[0,20],[20,20]],[[0,24],[0,44]]],0,1),
        ('three_way_junction',[[[0,0],[0,20]],[[0,20],[20,20]],[[0,20],[-20,20]]],0,3),
        ('collinear_gap_obstacle',[[[0,0],[0,20]],[[0,24],[0,44]],[[0,21],[0,23]]],2,0),
        ('single_point',[[[0,0]]],0,0),
    ]
    if check_gpu:
        from .graph_gpu import require_cuda,build_node_features_cuda
        print('Verifying CUDA:',require_cuda())
    for name,raw,continuations,junctions in cases:
        traces=[np.asarray(t,float) for t in raw]+[reference.copy()]
        norm=normalise_traces(traces);ends,clusters,branches=endpoint_topology(traces)
        cfg=EdgeConfig(context_radius=0);mmpx=mm_per_pixel(1000)
        widths=np.linspace(.2,.5,len(traces))
        cpu=build_edges(traces,ends,clusters,norm.scale,cfg,mm_per_px=mmpx,widths_mm=widths)
        if name=='collinear_gap_obstacle' and np.any((cpu['edge_index'][0]==0)&(cpu['edge_index'][1]==1)&(cpu['edge_type']==1)):
            raise AssertionError('Skipped the intervening trace')
        count=lambda et:int((cpu['edge_type']==et).sum()//2)
        if (count(1),count(0))!=(continuations,junctions):raise AssertionError((name,cpu['diagnostics']))
        if not np.array_equal(cpu['edge_anchor_start'][::2],cpu['edge_anchor_end'][1::2]):raise AssertionError('Anchor directions differ')
        features,names=build_node_features(traces,norm.traces,branches,widths,mmpx)
        if features.shape!=(len(traces),NODE_FEATURE_COUNT):raise AssertionError('Node feature dimensions differ')
        if cpu['edge_attr'].shape[1]!=EDGE_FEATURE_COUNT:raise AssertionError('Edge feature dimensions differ')
        if check_gpu:
            gpu_features,gpu_names=build_node_features_cuda(traces,norm.traces,branches,widths,mmpx)
            if names!=gpu_names or not np.allclose(features,gpu_features,atol=1e-5,rtol=1e-4):raise AssertionError(name+': CPU/CUDA node features differ')
            gpu=build_edges(traces,ends,clusters,norm.scale,cfg,mm_per_px=mmpx,widths_mm=widths,use_gpu=True)
            for key in ['edge_index','edge_type','junction_id','edge_anchor_start','edge_anchor_end']:
                if not np.array_equal(cpu[key],gpu[key]):raise AssertionError(name+': CPU/CUDA topology differs')
            if not np.allclose(cpu['edge_attr'],gpu['edge_attr'],atol=1e-5,rtol=1e-4):raise AssertionError(name+': CPU/CUDA edge attributes differ')
        print('PASS:',name)
    _verify_stroke_width()
    print('Verification passed. Real-drawing visual inspection is still required.')


def _verify_stroke_width():
    """Synthetic binary: lines of known width must be measured within 1 pixel."""
    import cv2, tempfile, os
    image=np.full((400,600),255,np.uint8)
    traces=[]
    for k,w in enumerate((3,9,21)):
        y=80+k*120
        image[y-w//2:y-w//2+w,50:551]=0
        traces.append(np.array([[y,60.],[y,540.]]))
    with tempfile.TemporaryDirectory() as folder:
        path=os.path.join(folder,'synthetic_03_binary.png');cv2.imwrite(path,image)
        widths,info=stroke_widths_mm(traces,path,1.)
    for (w,measured) in zip((3,9,21),widths):
        if abs(measured-w)>1.01:raise AssertionError(f'Stroke width {w}px measured as {measured:.2f}px')
    print('PASS: stroke_width',np.round(widths,2).tolist())

if __name__=='__main__':
    main()
