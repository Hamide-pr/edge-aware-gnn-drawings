"""Optional: interactive HTML viewer for the built graphs.

Run from the project folder:
    python -m core.graph.run_inspect_graph
"""
import json
from time import perf_counter
from pathlib import Path
from .run_build_graph import _run_jobs, _part_page, _ready_status

import numpy as np

from .graph_core import load_graph_arrays
from .graph_core import load_traces, sample

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRAPH_FOLDER = PROJECT_ROOT / "output/graphs"
INSPECTION_OUTPUT_FOLDER = PROJECT_ROOT / "output/graph_inspection"
PART_FILTER = None
SKIP_COMPLETED = True
CONTINUE_ON_ERROR = True

# Single page (used only when called without paths)
TRACES_PATH = PROJECT_ROOT / "output/traces/example/example_page1_02_tracing/traces_intersection_split.npy"
GRAPH_DIR = GRAPH_FOLDER / "example/example_page1_03_graph"
OUT_DIR = INSPECTION_OUTPUT_FOLDER / "example/example_page1_04_inspection"

USE_GPU = True
TRACE_WIDTH = 2.0
LINK_WIDTH = 1.5


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>TGO-GCN graph inspection</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101318;color:#eee;font:14px Arial,sans-serif}
header{padding:12px 18px;border-bottom:1px solid #414650}h1{font-size:19px;margin:0 0 9px}
button,label{margin:3px 10px 3px 0}button{padding:5px 10px;cursor:pointer}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 340px;height:calc(100vh - 140px);min-height:400px}
#canvas{background:#000;width:100%;height:100%;touch-action:none;cursor:grab}
aside{padding:14px;overflow:auto;border-left:1px solid #414650}p{line-height:1.5}
input[type=number]{width:90px}table{width:100%;border-collapse:collapse;font-size:12px}
td{padding:5px 2px;border-bottom:1px solid #303741;overflow-wrap:anywhere}
.trace{fill:none;stroke:#b6bac3;stroke-width:var(--tw);vector-effect:non-scaling-stroke;pointer-events:stroke}
.link{fill:none;stroke-width:var(--lw);vector-effect:non-scaling-stroke;opacity:.75;pointer-events:stroke;cursor:pointer}
.highlight{fill:none;stroke-width:4;vector-effect:non-scaling-stroke;pointer-events:none}
.mark{fill:#ff63dc;stroke:#000;stroke-width:1;vector-effect:non-scaling-stroke}
small{color:#bbc3cf}#status{color:#bbc3cf;margin-top:8px}strong{color:#fff}
</style></head><body>
<header><h1>TGO-GCN · inspect saved graph relationships</h1>
<div id="controls">
<label><input id="type0" type="checkbox" checked> <span style="color:#00d9ff">Junction</span></label>
<label><input id="type1" type="checkbox" checked> <span style="color:#ffb547">Continuation</span></label>
<label><input id="type2" type="checkbox"> <span style="color:#a9ec6e">Context</span></label>
<label><input id="iso" type="checkbox" checked> Isolated nodes</label>
<button id="reset">Fit drawing</button><button id="clear">Clear selection</button>
<label>Trace width <input id="width" type="range" min="1" max="5" step="0.5"></label>
</div><div id="status"></div>
<small>Wheel: zoom · drag: pan · click trace/link: inspect. New graphs show actual connection anchors. Junctions are circles at coincident endpoints. No trace is repaired or merged.</small>
</header><div class="layout"><svg id="canvas" xmlns="http://www.w3.org/2000/svg"></svg>
<aside><label>Trace ID <input id="traceId" type="number" min="0"></label><button id="find">Find</button>
<p>Inspect one relation type at a time. A geometric intersection does not establish semantic connection; context links can intentionally connect different classes.</p>
<p><strong>Cyan / magenta highlighted traces</strong> are the two nodes of a selected relation.</p>
<div id="details">Click a trace or connection.</div></aside></div>
<script id="payload" type="application/json">__DATA__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('payload').textContent);
const NS='http://www.w3.org/2000/svg',svg=document.getElementById('canvas');
const colors=['#00d9ff','#ffb547','#a9ec6e'];
const names=['Shared junction','Possible continuation','Nearby context'];
svg.style.setProperty('--tw',D.trace_width);svg.style.setProperty('--lw',D.link_width);
function el(tag,attrs,parent=svg){const e=document.createElementNS(NS,tag);for(const [k,v]of Object.entries(attrs))e.setAttribute(k,v);parent.appendChild(e);return e;}
const base=el('g',{}),groups=[0,1,2].map(()=>el('g',{})),isolated=el('g',{}),selection=el('g',{});
const paths=D.traces.map(t=>t.map((p,i)=>(i?'L':'M')+p[1]+','+p[0]).join(' '));
D.traces.forEach((t,i)=>{
 const p=el('path',{d:paths[i],class:'trace','data-node':i},base);
 if(t.length===1)el('circle',{cx:t[0][1],cy:t[0][0],r:D.dot_radius,fill:'#b6bac3','data-node':i},base);
});
D.relations.forEach((r,k)=>{
 const a=r.start||D.centers[r.u],b=r.end||D.centers[r.v];
 if(Math.hypot(a[0]-b[0],a[1]-b[1])<1e-9){
  el('circle',{cx:a[1],cy:a[0],r:Math.max(.75,D.dot_radius*.25),stroke:colors[r.type],class:'link','data-edge':k},groups[r.type]);
 }else {
  const attrs={x1:a[1],y1:a[0],x2:b[1],y2:b[0],class:'link','data-edge':k};
  el('line',{...attrs,stroke:'transparent',style:'stroke-width:10px;opacity:0'},groups[r.type]);
  el('line',{...attrs,stroke:colors[r.type]},groups[r.type]);
 }
});
D.isolated.forEach(i=>{const c=D.centers[i];el('circle',{cx:c[1],cy:c[0],r:D.dot_radius*3,class:'mark','data-node':i},isolated);});
let view=D.bounds.slice();function setView(){svg.setAttribute('viewBox',view.join(' '));}setView();
function visibility(){groups.forEach((g,i)=>g.style.display=document.getElementById('type'+i).checked?'':'none');isolated.style.display=document.getElementById('iso').checked?'':'none';}
[0,1,2].forEach(i=>document.getElementById('type'+i).onchange=visibility);document.getElementById('iso').onchange=visibility;visibility();
const details=document.getElementById('details');
function table(title,rows){details.replaceChildren();const h=document.createElement('h3');h.textContent=title;details.appendChild(h);const t=document.createElement('table');rows.forEach(([k,v])=>{const tr=t.insertRow();tr.insertCell().textContent=k;tr.insertCell().textContent=typeof v==='number'?Number(v.toPrecision(6)):v;});details.appendChild(t);}
function highlight(i,color){el('path',{d:paths[i],class:'highlight',stroke:color},selection);const c=D.centers[i];el('circle',{cx:c[1],cy:c[0],r:D.dot_radius,fill:color},selection);}
function pickNode(i,zoom=false){
 if(!Number.isInteger(i)||i<0||i>=D.traces.length){details.textContent='Trace ID out of range.';return;}
 selection.replaceChildren();highlight(i,'#00ffff');
 const rr=D.relations.filter(r=>r.u===i||r.v===i);
 table('Trace '+i,[['Incident relations',rr.length],['Neighbor IDs',[...new Set(rr.map(r=>r.u===i?r.v:r.u))].join(', ')||'None'],...D.node_names.map((n,k)=>[n,D.node_features[i][k]])]);
 if(zoom){const pts=D.traces[i],xs=pts.map(p=>p[1]),ys=pts.map(p=>p[0]);let x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);const pad=Math.max(x1-x0,y1-y0,D.bounds[2]*.015)*.4;view=[x0-pad,y0-pad,x1-x0+2*pad,y1-y0+2*pad];setView();}
}
function pickEdge(k){const r=D.relations[k];selection.replaceChildren();highlight(r.u,'#00ffff');highlight(r.v,'#ff63dc');table(names[r.type],[['Trace IDs (source → target)',r.u+' → '+r.v],['Saved directed edge index',r.saved_index],['Junction ID',r.junction],['Anchor source (row,col)',r.start?r.start.join(', '):'Legacy midpoint display'],['Anchor target (row,col)',r.end?r.end.join(', '):'Legacy midpoint display'],['Gap in source pixels',r.start?Math.hypot(r.end[0]-r.start[0],r.end[1]-r.start[1]):'Not saved'],...D.edge_names.map((n,i)=>[n,r.features[i]])]);}
document.getElementById('find').onclick=()=>pickNode(Number(document.getElementById('traceId').value),true);
document.getElementById('traceId').max=D.traces.length-1;
document.getElementById('reset').onclick=()=>{view=D.bounds.slice();setView();};
document.getElementById('clear').onclick=()=>{selection.replaceChildren();details.textContent='Click a trace or connection.';};
const width=document.getElementById('width');width.value=D.trace_width;width.oninput=()=>svg.style.setProperty('--tw',width.value);
document.getElementById('status').textContent=D.traces.length+' nodes | '+D.counts.map((n,i)=>names[i]+': '+n).join(' | ')+' | Isolated: '+(D.isolated.join(', ')||'none');
function coords(e){const p=new DOMPoint(e.clientX,e.clientY);return p.matrixTransform(svg.getScreenCTM().inverse());}
svg.addEventListener('wheel',e=>{e.preventDefault();const p=coords(e),f=e.deltaY>0?1.15:1/1.15;view=[p.x+(view[0]-p.x)*f,p.y+(view[1]-p.y)*f,view[2]*f,view[3]*f];setView();},{passive:false});
let drag=null;
svg.addEventListener('pointerdown',e=>{if(e.button!==0)return;drag={p:coords(e),x:e.clientX,y:e.clientY,target:e.target,moved:false};svg.setPointerCapture(e.pointerId);});
svg.addEventListener('pointermove',e=>{if(!drag)return;if(Math.hypot(e.clientX-drag.x,e.clientY-drag.y)>4)drag.moved=true;if(drag.moved){const p=coords(e);view[0]+=drag.p.x-p.x;view[1]+=drag.p.y-p.y;setView();}});
svg.addEventListener('pointerup',e=>{if(!drag)return;const d=drag;drag=null;if(svg.hasPointerCapture(e.pointerId))svg.releasePointerCapture(e.pointerId);if(!d.moved){if(d.target.dataset.edge!==undefined)pickEdge(Number(d.target.dataset.edge));else if(d.target.dataset.node!==undefined)pickNode(Number(d.target.dataset.node));}});
svg.addEventListener('pointercancel',()=>drag=null);
</script></body></html>'''


def inspect_one(traces_path=None, graph_dir=None, out_dir=None):
    started=perf_counter()
    if USE_GPU:
        from .graph_gpu import require_cuda, inspection_geometry_cuda
        print('Inspection CUDA enabled:',require_cuda(),flush=True)
    traces_path = Path(TRACES_PATH) if traces_path is None else Path(traces_path)
    graph_dir = Path(GRAPH_DIR) if graph_dir is None else Path(graph_dir)
    out_dir = Path(OUT_DIR) if out_dir is None else Path(out_dir)
    traces, digest = load_traces(traces_path)
    nodes, edges = load_graph_arrays(graph_dir / "node_features.npz", graph_dir / "edges.npz")
    if digest != str(nodes["source_sha256"].item()):
        raise ValueError("Trace file differs from the file used to build this graph.")
    if len(traces) != len(nodes["features"]):
        raise ValueError("Trace count does not match saved graph.")
    if USE_GPU:
        centers,gpu_keep,gpu_isolated,gpu_low,gpu_high=inspection_geometry_cuda(traces,edges['edge_index'])
    else:
        centers = np.array([sample(t, 3)[1] for t in traces])
    ei = edges["edge_index"]
    keep = gpu_keep if USE_GPU else np.flatnonzero(ei[0] < ei[1])
    relations = []
    counts = [0, 0, 0]
    for k in keep:
        kind = int(edges["edge_type"][k])
        if kind not in (0, 1, 2):
            raise ValueError("Unknown relation type")
        counts[kind] += 1
        relations.append(dict(u=int(ei[0, k]), v=int(ei[1, k]), type=kind,
            junction=int(edges["junction_id"][k]), saved_index=int(k),
            features=edges["edge_attr"][k].tolist(),
            start=edges['edge_anchor_start'][k].tolist() if 'edge_anchor_start' in edges else None,
            end=edges['edge_anchor_end'][k].tolist() if 'edge_anchor_end' in edges else None))
    if USE_GPU:
        isolated,low,high=gpu_isolated,gpu_low,gpu_high
    else:
        degree = np.bincount(ei.ravel(), minlength=len(traces))
        isolated = np.flatnonzero(degree == 0).tolist()
        low = np.min(np.array([t.min(axis=0) for t in traces]), axis=0)
        high = np.max(np.array([t.max(axis=0) for t in traces]), axis=0)
    extent = max(float((high-low).max()), 1.0)
    pad = extent * .025
    bounds = [float(low[1]-pad), float(low[0]-pad),
              float(high[1]-low[1]+2*pad), float(high[0]-low[0]+2*pad)]
    data = dict(traces=[t.tolist() for t in traces], centers=centers.tolist(),
        relations=relations, counts=counts, isolated=isolated, bounds=bounds,
        node_names=nodes["feature_names"].tolist(), node_features=nodes["features"].tolist(),
        edge_names=edges["edge_feature_names"].tolist(),
        trace_width=TRACE_WIDTH, link_width=LINK_WIDTH, dot_radius=extent*.001)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    out = out_dir
    out.mkdir(parents=True, exist_ok=True)
    viewer = out / "graph_inspection.html"
    viewer.write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    summary = dict(source_sha256=digest, nodes=len(traces),
        undirected_relations=dict(zip(["shared_junction", "possible_continuation", "nearby_context"], counts)),
        isolated_trace_ids=isolated,
        note="Visualization only. New graphs show saved physical anchors; old graphs fall back to midpoint display. Context is proximity, not a physical junction. Edge features show saved u<v direction.")
    summary['anchors_available']='edge_anchor_start' in edges
    summary['backend']='CUDA degrees/bounds; CPU resampling and HTML/I/O' if USE_GPU else 'CPU'
    summary['elapsed_seconds_before_summary_save']=round(perf_counter()-started,4)
    (out / "inspection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", viewer)
    print("Open this HTML file in your browser. No internet connection is needed.")
    print("Isolated trace IDs:", isolated)
    print("Traces, graph arrays and data.pt were not changed.")
    return summary


def batch_main():
    root=Path(GRAPH_FOLDER)
    if not root.is_dir():
        raise FileNotFoundError(f"Graph folder does not exist: {root}")
    jobs=[]
    for node_path in sorted(root.rglob('node_features.npz')):
        graph=node_path.parent
        part,page=_part_page(graph,'_03_graph')
        if PART_FILTER is not None and part not in PART_FILTER:continue
        if not _ready_status(graph,'graph_status.json'):
            print('Skipping unfinished/failed graph:',graph,flush=True)
            continue
        report_path=graph/'report.json'
        jobs.append(dict(part=part,page=page,
                         inputs=[str(node_path.resolve()),str((graph/'edges.npz').resolve()),
                                 str(report_path.resolve())],
                         graph_dir=str(graph.resolve()),
                         output_folder=str(Path(INSPECTION_OUTPUT_FOLDER)/part/f'{part}_page{page}_04_inspection')))
    def worker(job):
        graph=Path(job['graph_dir'])
        report=json.loads((graph/'report.json').read_text(encoding='utf-8'))
        source=Path(report['source'])
        return inspect_one(source,graph,job['output_folder'])
    for job in jobs:
        try:
            report=json.loads((Path(job['graph_dir'])/'report.json').read_text(encoding='utf-8'))
            job['inputs'].append(str(Path(report['source']).resolve()))
        except (ValueError,KeyError,OSError):
            pass
    files=[Path(__file__)]+[Path(__file__).with_name(name) for name in (
        'run_build_graph.py','graph_core.py','edge_construction.py','graph_gpu.py')]
    return _run_jobs(jobs,Path(INSPECTION_OUTPUT_FOLDER)/'batch_inspection_summary.json',
                     'inspection_status.json',['graph_inspection.html','inspection_summary.json'],
                     files,worker,SKIP_COMPLETED,CONTINUE_ON_ERROR,dict(use_gpu=USE_GPU,trace_width=TRACE_WIDTH,link_width=LINK_WIDTH))


def main(traces_path=None,graph_dir=None,out_dir=None):
    if traces_path is not None or graph_dir is not None or out_dir is not None:
        return inspect_one(traces_path,graph_dir,out_dir)
    return batch_main()


if __name__ == '__main__':
    main()
