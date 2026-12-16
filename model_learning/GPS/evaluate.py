"""Evaluation of trained models and seed ensembles, and images of the predictions."""
import csv, time
from pathlib import Path
import numpy as np
from .common import (new_run_folder, load_manifest, load_page, read_json, write_json, digest, metrics,
                     decode_predictions, safe_replace)

def plot_history(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run=Path(run)
    with (run/'history.csv').open() as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,keys,label in [(axes[0],['train_loss','val_loss'],'Loss'),(axes[1],['train_macro_f1','val_macro_f1'],'Macro-F1 (all classes)')]:
        for key in keys:
            points=[(int(r['epoch']),float(r[key])) for r in rows if r[key]!='']
            ax.plot([p[0] for p in points],[p[1] for p in points],label=key)
        ax.set(xlabel='Epoch',ylabel=label);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(run/'learning_curves.png',dpi=160);plt.close(fig)

def evaluate_runs(manifest_path,runs,split='validation',device='cuda',allow_test=False,out=None,decision_options=None):
    import torch
    from torch_geometric.loader import DataLoader
    from .model import build_model
    from .train import device_for, to_data, infer, load_pages
    if split=='test' and not allow_test:raise ValueError('Test evaluation requires EVALUATION allow_test=True (only at the very end)')
    if split not in ['validation','test','training']:raise ValueError('Invalid evaluation split')
    if decision_options and decision_options.get('mode')=='fit_validation' and split!='validation':
        raise ValueError('Prediction-rule fitting is permitted on validation only')
    m=load_manifest(manifest_path);dev=device_for(device);rows={r['id']:r for r in m['rows']}
    runs=[Path(r).resolve() for r in runs]
    if not runs or len(set(runs))!=len(runs):raise ValueError('Provide distinct model run folders')
    preds=[];individual=[];expected_train=None;targets=None;ids=None;task=None;names=None
    started=time.perf_counter()
    for run in runs:
        if read_json(run/'status.json')['status']!='completed':raise ValueError(f'Incomplete run: {run}')
        ck=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
        if ck['manifest_sha256']!=digest(manifest_path):raise ValueError('Checkpoint/dataset mismatch')
        if task is None:task,names=ck['task'],ck['class_names']
        if ck['task']!=task or ck['class_names']!=names:raise ValueError('An ensemble must use one task and class order')
        if expected_train is None:expected_train=set(ck['train_ids'])
        if expected_train!=set(ck['train_ids']):raise ValueError('This ensemble comparison requires identical training drawings')
        current_ids=ck['train_ids'] if split=='training' else m['splits'][split]
        if split!='training' and set(current_ids)&set(ck['train_ids']):raise ValueError('Evaluation leakage')
        if ids is None:ids=current_ids
        if ids!=current_ids:raise ValueError('Different prediction ordering')
        cfg=ck['config']
        pages=load_pages(m,ids,task,cfg)
        data=[to_data(p,ck['scaler']) for p in pages]
        model=build_model(cfg,ck['node_dim'],ck['edge_dim'],len(names)).to(dev);model.load_state_dict(ck['state_dict'])
        report,y,p=infer(model,DataLoader(data,batch_size=cfg['batch_size'],shuffle=False),dev,names)
        if targets is None:targets=y
        elif not np.array_equal(y,targets):raise ValueError('Different ensemble targets')
        preds.append(p);individual.append(dict(run=str(run),metrics=report));del model
    probabilities=np.mean(preds,axis=0);report=metrics(targets,probabilities,names)
    out=new_run_folder(task,f'evaluation_{split}') if out is None else Path(out)
    out.mkdir(parents=True,exist_ok=True)
    report.update(split=split,runs=[str(r) for r in runs],individual_models=individual,
        manifest_sha256=digest(manifest_path),class_names=names,task=task,
        model_checkpoints=[dict(run=str(r),sha256=digest(r/'best.pt')) for r in runs],
        threshold=.5,seconds=time.perf_counter()-started,note='Ensemble averages independent sigmoid probabilities; metrics exclude unknown nodes.')
    write_json(out/'metrics.json',report)
    offset=0
    with (out/'per_drawing_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['drawing','macro_f1','macro_f1_present','micro_f1','exact_match_accuracy','labelled_nodes']);writer.writeheader()
        for key in ids:
            n=rows[key]['nodes'];r=metrics(targets[offset:offset+n],probabilities[offset:offset+n],names)
            writer.writerow({**{k:r[k] for k in ['macro_f1','macro_f1_present','micro_f1','exact_match_accuracy','labelled_nodes']},'drawing':key});offset+=n
    np.savez_compressed(out/'predictions.npz',probabilities=probabilities,targets=targets,
        drawing_ids=np.array(ids),node_counts=np.array([rows[i]['nodes'] for i in ids]),class_names=np.array(names))
    if decision_options and decision_options.get('mode','raw')!='raw':
        report=apply_prediction_rule(out,decision_options,individual_probabilities=preds)
    print(f'{split} macro-F1={report["macro_f1"]:.4f}; saved: {out}',flush=True)
    return out,report


def apply_prediction_rule(folder,options,individual_probabilities=None):
    """Fit validation-only thresholds or apply a frozen, model-bound rule."""
    import itertools
    folder=Path(folder);source=folder/'predictions.npz'
    before=read_json(folder/'metrics_before.json' if (folder/'metrics_before.json').exists() else folder/'metrics.json')
    mode=options.get('mode','raw')
    if mode not in ['fit_validation','load']:raise ValueError('Decision mode must be raw, fit_validation or load')
    identity={k:before[k] for k in ['manifest_sha256','class_names','model_checkpoints']}
    identity['model_checkpoints']=sorted(identity['model_checkpoints'],key=lambda r:r['run'])
    with np.load(source,allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    y=arrays['targets'];prob=arrays['probabilities'];names=arrays['class_names'].tolist()
    if names!=identity['class_names']:raise ValueError('Prediction class order mismatch')
    if mode=='fit_validation':
        if before['split']!='validation':raise ValueError('Fit thresholds on validation only; test/training fitting is forbidden')
        grid=options.get('search',{})
        expected={'single_threshold','dual_min','max_gap'}
        if set(grid)!=expected or any(not grid[k] for k in expected):raise ValueError('Provide all three nonempty threshold search lists')
        candidates=[]
        for single,dual,gap in itertools.product(grid['single_threshold'],grid['dual_min'],grid['max_gap']):
            rule=dict(single_threshold=float(single),dual_min=float(dual),max_gap=float(gap))
            decisions=decode_predictions(prob,rule)
            score=metrics(y,prob,names,predictions=decisions)
            rank=(score['macro_f1'],score['exact_match_accuracy'],dual,-gap,single)
            candidates.append((rank,rule))
        _,rule=max(candidates,key=lambda item:item[0])
        document=dict(schema='TGO_max2_rule_v1',rule=rule,identity=identity,
            fitted_on='validation',selection_objective='macro_f1; exact_match_accuracy breaks ties',
            candidates_tested=len(candidates),search=grid,
            calibration_probabilities_sha256=__import__('hashlib').sha256(prob.tobytes()).hexdigest(),
            note='Validation was used to select these thresholds. Evaluate frozen rules on the untouched test set only after development is complete.')
    else:
        if not options.get('file'):raise ValueError('Set decision_rule file to a validation-fitted decision_rule.json')
        document=read_json(options['file'])
        if document.get('schema')!='TGO_max2_rule_v1' or document.get('fitted_on')!='validation':raise ValueError('Not a validation-fitted maximum-two rule')
        if document.get('identity')!=identity:raise ValueError('Rule belongs to different checkpoints, class order or dataset; do not reuse it here')
        rule=document['rule']
    decisions=decode_predictions(prob,rule)
    raw=metrics(y,prob,names);after=metrics(y,prob,names,predictions=decisions)
    report={**before,**after,'prediction_rule':document,'decision_mode':mode,'threshold':None,
        'note':'At most two predicted labels; second requires high top-two scores within the selected gap. Unknown reference rows excluded. Raw scores are in metrics_before.json.'}
    if individual_probabilities is not None:
        report['individual_models']=[dict(run=item['run'],metrics_before=metrics(y,p,names),
            metrics=metrics(y,p,names,predictions=decode_predictions(p,rule)))
            for item,p in zip(before['individual_models'],individual_probabilities)]
    else:
        report.pop('individual_models',None)
    write_json(folder/'metrics_before.json',before);write_json(folder/'metrics.json',report)
    write_json(folder/'decision_rule.json',document)
    with (folder/'per_class_comparison.csv').open('w',newline='',encoding='utf-8') as stream:
        keys=['class_name','support','precision_before','precision_after','recall_before','recall_after','f1_before','f1_after']
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for name in names:
            a=raw['per_class'][name];b=after['per_class'][name]
            writer.writerow(dict(class_name=name,support=a['support'],**{k+'_'+stage:values[k]
                for stage,values in [('before',a),('after',b)] for k in ['precision','recall','f1']}))
    with (folder/'per_drawing_metrics.csv').open('w',newline='',encoding='utf-8') as stream:
        fields=['drawing','macro_f1_before','macro_f1','macro_f1_present','micro_f1',
                'exact_match_before','exact_match_accuracy','labelled_nodes']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();offset=0
        for drawing,count in zip(arrays['drawing_ids'].tolist(),arrays['node_counts']):
            stop=offset+int(count);a=metrics(y[offset:stop],prob[offset:stop],names)
            b=metrics(y[offset:stop],prob[offset:stop],names,predictions=decisions[offset:stop])
            writer.writerow(dict(drawing=drawing,macro_f1_before=a['macro_f1'],exact_match_before=a['exact_match_accuracy'],
                **{k:b[k] for k in ['macro_f1','macro_f1_present','micro_f1','exact_match_accuracy','labelled_nodes']}));offset=stop
    arrays['predicted_labels']=decisions
    temporary=folder/'predictions.pending.npz';np.savez_compressed(temporary,**arrays);safe_replace(temporary,source)
    print('Prediction rule:',rule,flush=True)
    print(f"Raw -> max-two: macro-F1 {raw['macro_f1']:.4f} -> {after['macro_f1']:.4f}; "
          f"exact-match accuracy {raw['exact_match_accuracy']:.4f} -> {after['exact_match_accuracy']:.4f}",flush=True)
    if after['reference_over_two']:
        print(f"Reference traces with more than two classes: {after['reference_over_two']}; their original targets were preserved.",flush=True)
    return report


def inspect_predictions(manifest_path,prediction_folder,drawing):
    """Create a local HTML viewer for one drawing, checking original trace hash."""
    import json
    m=load_manifest(manifest_path);row=next((r for r in m['rows'] if r['id']==drawing),None)
    if row is None:raise ValueError('Drawing not in manifest')
    folder=Path(prediction_folder)
    with np.load(folder/'predictions.npz',allow_pickle=False) as f:
        ids=f['drawing_ids'].tolist()
        if drawing not in ids:raise ValueError('Drawing not in this evaluation split')
        j=ids.index(drawing);counts=f['node_counts'];start=int(counts[:j].sum());stop=start+int(counts[j])
        probability=f['probabilities'][start:stop];targets=f['targets'][start:stop]
        decisions=f['predicted_labels'][start:stop] if 'predicted_labels' in f.files else probability>=.5
    report=read_json(Path(row['files']['nodes']).parent/'report.json')
    source=Path(report['source'])
    if digest(source)!=load_page(row)['sha']:raise ValueError('Original traces changed; refusing prediction overlay')
    with np.load(folder/'predictions.npz',allow_pickle=False) as f:class_names=f['class_names'].tolist()
    traces=np.load(source,allow_pickle=True)
    if len(traces)!=len(probability):raise ValueError('Trace/prediction count mismatch')
    paths=[];lo=np.array([np.inf,np.inf]);hi=-lo
    for trace in traces:
        xy=np.asarray(trace,float)[:,::-1];lo=np.minimum(lo,xy.min(0));hi=np.maximum(hi,xy.max(0))
        paths.append('M'+' L'.join(f'{x:.2f},{y:.2f}' for x,y in xy))
    data=dict(paths=paths,probabilities=probability.tolist(),targets=targets.tolist(),decisions=decisions.astype(int).tolist(),names=class_names,
              box=[float(lo[0]-5),float(lo[1]-5),float(hi[0]-lo[0]+10),float(hi[1]-lo[1]+10)])
    html=r"""<!doctype html><meta charset='utf-8'><title>Model predictions</title>
<style>body{font:15px sans-serif;background:#16191d;color:white;margin:16px}svg{width:100%;height:78vh;background:#080b0e}path{fill:none;vector-effect:non-scaling-stroke;stroke-width:1.5;pointer-events:none}.trace-hit{stroke:transparent;stroke-width:12;pointer-events:stroke;cursor:pointer}svg{touch-action:none;user-select:none}pre{white-space:pre-wrap}button,input,select{margin:6px}</style>
<h3>Predictions: DRAWING</h3><p>Click a trace to inspect every label and probability. Colour shows the highest-scoring predicted label only. Unknown ground truth is excluded from error filtering.</p>
<label>Display <select id='display'><option value='decoded'>Final predictions</option><option value='raw'>Raw threshold 0.5</option></select></label><label><input id='errors' type='checkbox'>Only labelled-trace errors</label><label>Class <select id='classes'><option value='-1'>All</option></select></label><label>Trace ID <input id='find' type='number' min='0'><button id='go'>Find</button></label><svg id='view'></svg><pre id='details'>Select a trace.</pre>
<script>const D=PAYLOAD;const S=document.querySelector('#view'),C=document.querySelector('#classes');S.setAttribute('viewBox',D.box.join(' '));const palette=D.names.map((_,i)=>`hsl(${i*137.508%360},80%,65%)`);D.names.forEach((name,i)=>C.add(new Option(name,i)));
const active=row=>row.flatMap((v,i)=>v>=.5?[i]:[]);
const predicted=i=>active(document.querySelector('#display').value==='raw'?D.probabilities[i]:D.decisions[i]);let selected=-1;
function select(i){if(i<0||i>=D.paths.length)return;selected=i;let pred=predicted(i),truth=active(D.targets[i]);document.querySelector('#details').textContent='Trace '+i+'\nPredicted: '+(pred.map(c=>D.names[c]).join(', ')||'None')+'\nRaw labels (0.5): '+(active(D.probabilities[i]).map(c=>D.names[c]).join(', ')||'None')+'\nFinal labels: '+(active(D.decisions[i]).map(c=>D.names[c]).join(', ')||'None')+'\nGround truth: '+(D.targets[i][0]<0?'Unknown':truth.map(c=>D.names[c]).join(', '))+'\nProbabilities: '+D.names.map((n,c)=>n+'='+D.probabilities[i][c].toFixed(3)).join(', ');draw();}
function draw(){S.replaceChildren();D.paths.forEach((d,i)=>{let p=predicted(i),t=active(D.targets[i]);if(document.querySelector('#errors').checked&&(D.targets[i][0]<0||JSON.stringify(p)===JSON.stringify(t)))return;let filter=Number(C.value);if(filter>=0&&!p.includes(filter)&&!t.includes(filter))return;let path=document.createElementNS('http://www.w3.org/2000/svg','path');path.setAttribute('d',d);let best=p.reduce((b,c)=>b<0||D.probabilities[i][c]>D.probabilities[i][b]?c:b,-1);path.setAttribute('stroke',i===selected?'white':best<0?'#777':palette[best]);path.style.strokeWidth=i===selected?'4':'1.5';S.append(path);let hit=document.createElementNS('http://www.w3.org/2000/svg','path');hit.setAttribute('d',d);hit.setAttribute('class','trace-hit');hit.dataset.trace=String(i);S.append(hit);});}document.querySelector('#errors').onchange=draw;C.onchange=draw;document.querySelector('#display').onchange=()=>{if(selected>=0)select(selected);else draw();};document.querySelector('#go').onclick=()=>select(Number(document.querySelector('#find').value));
S.addEventListener('wheel',e=>{e.preventDefault();let pt=S.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;let q=pt.matrixTransform(S.getScreenCTM().inverse()),b=S.viewBox.baseVal,f=e.deltaY>0?1.15:1/1.15;S.setAttribute('viewBox',[q.x+(b.x-q.x)*f,q.y+(b.y-q.y)*f,b.width*f,b.height*f].join(' '));},{passive:false});
// Remember the hit before capture retargets subsequent events to the SVG.
let drag=null;
S.onpointerdown=e=>{
    if(e.button!==0||e.isPrimary===false)return;
    let hit=e.target.closest('[data-trace]'),b=S.viewBox.baseVal;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,box:[b.x,b.y,b.width,b.height],
          inverse:S.getScreenCTM().inverse(),trace:hit?Number(hit.dataset.trace):-1,moved:false};
    S.setPointerCapture(e.pointerId);e.preventDefault();
};
S.onpointermove=e=>{
    if(!drag||drag.id!==e.pointerId)return;
    if(Math.hypot(e.clientX-drag.x,e.clientY-drag.y)>4)drag.moved=true;
    if(!drag.moved)return;
    let a=S.createSVGPoint(),b=S.createSVGPoint();
    a.x=drag.x;a.y=drag.y;b.x=e.clientX;b.y=e.clientY;
    a=a.matrixTransform(drag.inverse);b=b.matrixTransform(drag.inverse);
    S.setAttribute('viewBox',[drag.box[0]-(b.x-a.x),drag.box[1]-(b.y-a.y),drag.box[2],drag.box[3]].join(' '));
};
S.onpointerup=e=>{
    if(!drag||drag.id!==e.pointerId)return;
    let finished=drag;drag=null;
    if(S.hasPointerCapture(e.pointerId))S.releasePointerCapture(e.pointerId);
    if(!finished.moved&&Math.hypot(e.clientX-finished.x,e.clientY-finished.y)<=4&&finished.trace>=0)
        select(finished.trace);
};
S.onpointercancel=S.onlostpointercapture=()=>{drag=null;};
draw();</script>"""
    html=html.replace('DRAWING',drawing).replace('PAYLOAD',json.dumps(data).replace('<','\\u003c'))
    path=folder/(drawing+'_predictions.html');path.write_text(html,encoding='utf-8');print('Inspect:',path)
    return path


def run_test(manifest_path, tasks, sizes='all', device='cuda', allow_test=False):
    """FINAL test evaluation, once, after all decisions are made. No training: inference only."""
    from .common import experiments, HOME, MODEL_NAME
    if not allow_test:
        raise ValueError('Final test evaluation: set TEST allow_test=True in settings.py (run it only once, at the end).')
    if sizes not in ('all', 'full'):
        raise ValueError("TEST sizes must be 'all' or 'full'")
    manifest_path = Path(manifest_path)
    out_root = HOME / 'test_results' / time.strftime('test_%Y%m%dT%H%M%S')
    out_root.mkdir(parents=True, exist_ok=False)
    summary, per_class, used = [], [], {}
    for task in tasks:
        studies = sorted((p for p in experiments(task).glob('learning_curve_*')
                          if (p / 'learning_curve_summary.json').is_file()), key=lambda p: p.stat().st_mtime)
        if not studies:
            print(f'{task}: no completed study found, skipped', flush=True); continue
        study = studies[-1]; rows = read_json(study / 'runs.json')
        full = max(r['size'] for r in rows)
        chosen = sorted({r['size'] for r in rows}) if sizes == 'all' else [full]
        used[task] = str(study)
        for size in chosen:
            runs = [r['run'] for r in rows if r['size'] == size]
            folder, report = evaluate_runs(manifest_path, runs, 'test', device, True, out=out_root / task / f'train{size}')
            single = [m['metrics'] for m in report['individual_models']]
            names = report['class_names']
            summary.append(dict(model=MODEL_NAME, task=task, size=size, seeds=len(single),
                macro_f1_mean=float(np.mean([m['macro_f1'] for m in single])),
                macro_f1_std=float(np.std([m['macro_f1'] for m in single])),
                ensemble_macro_f1=report['macro_f1'],
                exact_match_mean=float(np.mean([m['exact_match_accuracy'] for m in single])),
                ensemble_exact_match=report['exact_match_accuracy'], test_nodes=report['labelled_nodes']))
            for name in names:
                c = [m['per_class'][name] for m in single]; e = report['per_class'][name]
                per_class.append(dict(model=MODEL_NAME, task=task, size=size, class_name=name, support=e['support'],
                    f1_mean=float(np.mean([x['f1'] for x in c])), f1_std=float(np.std([x['f1'] for x in c])),
                    precision_mean=float(np.mean([x['precision'] for x in c])),
                    recall_mean=float(np.mean([x['recall'] for x in c])),
                    ensemble_f1=e['f1'], ensemble_precision=e['precision'], ensemble_recall=e['recall']))
            if size == full:
                _confusion(folder / 'predictions.npz', out_root / f'confusion_{task}.csv')
    for file, table in [('test_summary.csv', summary), ('test_per_class.csv', per_class)]:
        if table:
            with (out_root / file).open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    write_json(out_root / 'test_info.json', dict(model=MODEL_NAME, manifest=str(manifest_path),
        manifest_sha256=digest(manifest_path), studies=used, sizes=sizes,
        note='Seed models of the latest study per task; test split used once; threshold 0.5; unknown traces excluded.'))
    for r in summary:
        print(f"{r['task']:>10} size {r['size']:>3}: macro-F1 {100*r['macro_f1_mean']:.1f} +- {100*r['macro_f1_std']:.1f}"
              f"  (ensemble {100*r['ensemble_macro_f1']:.1f})", flush=True)
    print('Test results:', out_root, flush=True)
    return out_root


def _confusion(prediction_file, out_file):
    """Confusion counts for traces with exactly ONE true class: true class -> top-scoring class
    ('none' if no class reaches 0.5). Multi-label traces are counted separately.
    """
    with np.load(prediction_file, allow_pickle=False) as f:
        p = f['probabilities']; y = f['targets']; names = f['class_names'].tolist()
    keep = (y >= 0).all(1); p, y = p[keep], y[keep]
    single = y.sum(1) == 1; true = y[single].argmax(1); top = p[single].argmax(1)
    top = np.where(p[single].max(1) >= .5, top, len(names))
    counts = np.zeros((len(names), len(names) + 1), int)
    np.add.at(counts, (true, top), 1)
    with Path(out_file).open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['true \\ predicted'] + names + ['none'])
        for i, name in enumerate(names):
            w.writerow([name] + counts[i].tolist())
        w.writerow([]); w.writerow(['multi-label traces (not in matrix)', int((~single).sum())])


_FIXED_COLOURS = {
    'geometry': '#0000dd', 'hidden_geometry': '#bf03b8', 'thread_circle': '#00acc6',
    'dimensions': '#e6a500', 'centre_lines': '#018700', 'bend_lines': '#d60000', 'bend_notes': '#573b00',
    'notes': '#8c3bff', 'section_hatching': '#bcb6ff', 'section_indicator': '#ff7ed1',
    'thread_symbol': '#005659', 'edge_treatment': '#6b004f', 'weld_symbol': '#15e18c',
    'title_text': '#7f7f7f', 'title_structure': '#404040', 'page_format': '#b0b0b0',
    'bend_lines_up': '#d60000', 'bend_lines_down': '#ff7752', 'surface_ra': '#729a7c', 'countersink': '#0774d8',
    'edge_rounding': '#a17569', 'grinding': '#645472', 'hole_callout': '#e6a500',
    'lines': '#018700', 'annotation': '#e6a500', 'non_geometry': '#e6a500'}


def _colour(name):
    if name in _FIXED_COLOURS:
        return _FIXED_COLOURS[name]
    import hashlib
    return '#' + hashlib.md5(name.encode()).hexdigest()[:6]


def _drawing_traces(row):
    """Original traces of one drawing, checked against the graph lineage (same trace order as the nodes)."""
    report = read_json(Path(row['files']['nodes']).parent / 'report.json')
    source = Path(report['source'])
    if digest(source) != load_page(row, verify=False)['sha']:
        raise ValueError(f"Original traces changed for {row['id']}; refusing to draw predictions")
    return [np.asarray(t, float) for t in np.load(source, allow_pickle=True)]


def _draw(traces, colours, widths, styles, path_stem, formats, dpi, title, legend):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    lo = np.min([t.min(0) for t in traces], 0); hi = np.max([t.max(0) for t in traces], 0)
    height, width = (hi - lo) + 1
    fig_w = 16.0; fig_h = max(4.0, fig_w * height / max(width, 1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h + (0.9 if legend else 0)))
    order = np.argsort([w for w in widths])
    for style in sorted(set(styles)):
        idx = [i for i in order if styles[i] == style]
        if idx:
            ax.add_collection(LineCollection([traces[i][:, ::-1] for i in idx], colors=[colours[i] for i in idx],
                                             linewidths=[widths[i] for i in idx], linestyles=style, capstyle='round'))
    ax.set_xlim(lo[1] - 20, hi[1] + 20); ax.set_ylim(hi[0] + 20, lo[0] - 20)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=11)
    if legend:
        handles = [Line2D([0], [0], color=c, lw=3, linestyle=s, label=n) for n, c, s in legend]
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=min(6, len(handles)),
                  fontsize=8, frameon=False)
    fig.tight_layout()
    for fmt in formats:
        fig.savefig(f'{path_stem}.{fmt}', dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def visualize_test(manifest_path, test_folder=None, tasks=None, drawings=None, views=('ground_truth', 'prediction', 'errors'),
                   formats=('png', 'pdf'), dpi=300, line_width=0.5):
    """Colour every trace of the test drawings by class: ground truth, ensemble prediction (full training size)
    and an error map (grey = correct, red = wrong, light dashed = unknown reference, not evaluated).
    Output: <test_folder>/figures/<task>/<drawing>_<view>.<fmt>
    """
    from .common import HOME, MODEL_NAME
    root = HOME / 'test_results'
    if test_folder:
        folder = Path(test_folder)
    else:
        found = sorted((p for p in root.glob('test_*') if (p / 'test_info.json').is_file()), key=lambda p: p.stat().st_mtime)
        if not found:
            raise FileNotFoundError('No test results yet: run ACTION="test" first')
        folder = found[-1]
    m = load_manifest(manifest_path); rows = {r['id']: r for r in m['rows']}
    info = read_json(folder / 'test_info.json')
    if info['manifest_sha256'] != digest(manifest_path):
        raise ValueError('These test results belong to another dataset split')
    tasks = tasks or sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name != 'figures')
    cache = {}
    for task in tasks:
        sizes = sorted((p for p in (folder / task).glob('train*') if (p / 'predictions.npz').is_file()),
                       key=lambda p: int(p.name[5:]))
        if not sizes:
            print(f'{task}: no predictions, skipped', flush=True); continue
        with np.load(sizes[-1] / 'predictions.npz', allow_pickle=False) as f:
            prob = f['probabilities']; y = f['targets']; ids = f['drawing_ids'].tolist()
            counts = f['node_counts']; names = f['class_names'].tolist()
            decided = f['predicted_labels'] if 'predicted_labels' in f.files else prob >= .5
        out = folder / 'figures' / task; out.mkdir(parents=True, exist_ok=True)
        starts = np.r_[0, np.cumsum(counts)]
        for j, drawing in enumerate(ids):
            if drawings and drawing not in drawings:
                continue
            if drawing not in cache:
                cache[drawing] = _drawing_traces(rows[drawing])
            traces = cache[drawing]; a, b = starts[j], starts[j + 1]
            p, t, d = prob[a:b], y[a:b], decided[a:b]
            if len(traces) != len(p):
                raise ValueError(f'Trace/prediction count mismatch for {drawing}')
            unknown = (t < 0).any(1)
            truth_top = [names[int(np.argmax(r))] if r.max() > 0 else None for r in t]
            pred_top = [names[int(np.argmax(np.where(r, q, -1)))] if r.any() else None for r, q in zip(d, p)]
            title = f'{MODEL_NAME} | {task} | {drawing}'
            for view in views:
                if view == 'ground_truth':
                    cols = ['#d0d0d0' if u or c is None else _colour(c) for u, c in zip(unknown, truth_top)]
                    sty = ['dashed' if u else 'solid' for u in unknown]
                    present = [n for n in names if any(c == n for c in truth_top)]
                    legend = [(n, _colour(n), 'solid') for n in present] + [('unknown (not evaluated)', '#d0d0d0', 'dashed')]
                    wid = [line_width] * len(traces); label = 'ground truth'
                elif view == 'prediction':
                    cols = ['#d0d0d0' if c is None else _colour(c) for c in pred_top]
                    sty = ['solid'] * len(traces)
                    present = [n for n in names if any(c == n for c in pred_top)]
                    legend = [(n, _colour(n), 'solid') for n in present] + [('no class predicted', '#d0d0d0', 'solid')]
                    wid = [line_width] * len(traces); label = 'prediction (ensemble)'
                elif view == 'errors':
                    wrong = (~unknown) & np.any((t == 1) != d.astype(bool), axis=1)
                    cols = ['#e8e8e8' if u else ('#d62728' if w else '#9a9a9a') for u, w in zip(unknown, wrong)]
                    sty = ['dashed' if u else 'solid' for u in unknown]
                    wid = [line_width * (3 if w else 1) for w in wrong]
                    n_lab = int((~unknown).sum()); n_wrong = int(wrong.sum())
                    legend = [('correct', '#9a9a9a', 'solid'), ('wrong', '#d62728', 'solid'), ('unknown', '#e8e8e8', 'dashed')]
                    label = f'errors: {n_wrong} of {n_lab} labelled traces ({100 * n_wrong / max(n_lab, 1):.1f}%)'
                else:
                    raise ValueError("views must be 'ground_truth', 'prediction' or 'errors'")
                _draw(traces, cols, wid, sty, out / f'{drawing}_{view}', formats, dpi, f'{title} | {label}', legend)
            print(f'{task}: {drawing} done', flush=True)
    print('Figures:', folder / 'figures', flush=True)
    return folder / 'figures'
