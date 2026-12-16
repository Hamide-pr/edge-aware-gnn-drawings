"""Step 5: import the labels corrected in annotation_viewer.html.

One page:
    python -m core.labelling.import_reviewed_labels --annotations LABEL_DIR --graph GRAPH_DIR --review REVIEW_JSON
All pages:
    python -m core.labelling.import_reviewed_labels --batch-root output/labels --graph-root output/graphs
"""
import argparse
from pathlib import Path
import json
import re
import tempfile
import numpy as np
from ..label_schema import CLASS_NAMES,LABEL_SCHEMA_VERSION,multilabel_targets


def _read_status(annotations):
    path=Path(annotations)/'labelling_status.json'
    candidates=[path,path.with_suffix('.recovery.json')]
    candidates.extend(path.parent.glob(path.name+'.*.recovery.json'))
    valid=[]
    for candidate in candidates:
        try:
            value=json.loads(candidate.read_text(encoding='utf-8'))
            if isinstance(value,dict):valid.append((candidate.stat().st_mtime_ns,value))
        except (ValueError,OSError):pass
    return max(valid,key=lambda item:item[0])[1] if valid else {}


def import_review(annotations,graph,review,require_complete=False):
    annotations=Path(annotations);graph=Path(graph);review=Path(review)
    doc=json.loads(review.read_bytes())
    status=_read_status(annotations)
    if status.get('status')!='completed':raise ValueError('Labelling has not completed successfully')
    if doc.get('schema')!='TGO_trace_review_multilabel_v2' or doc.get('class_names')!=CLASS_NAMES:
        raise ValueError('Expected multi-label v2 review; old single-label review files need separate migration')
    with np.load(graph/'node_features.npz',allow_pickle=False) as f:
        n=len(f['features']);sha=str(f['source_sha256'].item())
        if not np.array_equal(f['trace_ids'],np.arange(n)):raise ValueError('Graph IDs changed')
    with np.load(annotations/'label_evidence.npz',allow_pickle=False) as f:
        if str(f['source_sha256'].item())!=sha or len(f['labels'])!=n:raise ValueError('Different annotation/graph traces')
        if not np.array_equal(f['trace_ids'],np.arange(n)):raise ValueError('Annotation IDs changed')
        if f['class_names'].tolist()!=CLASS_NAMES:raise ValueError('Annotation classes changed')
        if str(f['label_schema_version'].item())!=LABEL_SCHEMA_VERSION:raise ValueError('Regenerate annotations with the current schema first')
    if doc.get('source_sha256')!=sha:raise ValueError('Review belongs to different traces')
    targets=multilabel_targets(doc.get('targets'),n)
    flags={}
    for key in ['reviewed','edited']:
        vals=doc.get(key)
        if not isinstance(vals,list) or len(vals)!=n or any(type(x)is not bool for x in vals):raise ValueError('Invalid '+key+' flags')
        flags[key]=np.array(vals,bool)
    labelled=(targets==1).any(1);unresolved=~labelled&~flags['reviewed']
    if require_complete and unresolved.any():raise ValueError(f'{unresolved.sum()} unresolved traces remain')
    out=annotations/'reviewed';out.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=out,suffix='.npz',delete=False) as stream:
            temporary=Path(stream.name)
            np.savez_compressed(stream,multilabel_targets=targets,trace_ids=np.arange(n),
                source_sha256=sha,class_names=np.array(CLASS_NAMES),label_schema_version=LABEL_SCHEMA_VERSION,**flags)
        temporary.replace(out/'review_metadata.npz')
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    print('Saved:',out/'review_metadata.npz')
    return out


def import_batch(batch_root,graph_root,require_complete=False):
    batch_root=Path(batch_root);graph_root=Path(graph_root)
    if not batch_root.is_dir():raise FileNotFoundError(f'Annotation folder does not exist: {batch_root}')
    if not graph_root.is_dir():raise FileNotFoundError(f'Graph folder does not exist: {graph_root}')
    reviews=sorted(batch_root.rglob('reviewed_labels_multilabel.json'))
    if not reviews:raise FileNotFoundError(f'No reviewed_labels_multilabel.json files found in {batch_root}')
    print(f'Found {len(reviews)} review files.',flush=True)
    completed=0;failures=[]
    for review in reviews:
        annotations=review.parent
        try:
            match=re.fullmatch(r'(.+)_page([1-9]\d*)_05_labelling',annotations.name)
            if match is None or match[1].casefold()!=annotations.parent.name.casefold():
                raise ValueError('Expected PART/PART_pageN_05_labelling/reviewed_labels_multilabel.json')
            part=annotations.parent.name;page=match[2]
            graph=graph_root/part/f'{part}_page{page}_03_graph'
            import_review(annotations,graph,review,require_complete)
            completed+=1
        except Exception as exc:
            failures.append((str(review),f'{type(exc).__name__}: {exc}'))
            print(f'FAILED: {review}: {exc}',flush=True)
    print(f'Review import finished: {completed} imported, {len(failures)} failed.',flush=True)
    if failures:raise RuntimeError('Some review files were rejected; successful imports are retained. See FAILED messages above.')
    return completed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--annotations',type=Path)
    mode.add_argument('--batch-root',type=Path)
    p.add_argument('--graph',type=Path);p.add_argument('--review',type=Path)
    p.add_argument('--graph-root',type=Path)
    p.add_argument('--require-complete',action='store_true')
    a=p.parse_args()
    if a.batch_root is not None:
        if a.graph_root is None:p.error('--batch-root requires --graph-root')
        if a.graph is not None or a.review is not None:p.error('Use --graph/--review only with --annotations')
        import_batch(a.batch_root,a.graph_root,a.require_complete)
    else:
        if a.graph is None or a.review is None:p.error('--annotations requires --graph and --review')
        if a.graph_root is not None:p.error('--graph-root requires --batch-root')
        import_review(a.annotations,a.graph,a.review,a.require_complete)


if __name__=='__main__':main()
