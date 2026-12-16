"""Step 4 (all pages): label every page that has a graph and a matching DXF file.

Run from the project folder:
    python -m core.labelling.run_label_batch
"""
from pathlib import Path
import json
import hashlib
import re
import traceback
import os
import tempfile
from time import perf_counter, sleep
import fitz
from .run_label_pair import main as label_pair, CLASS_NAMES, DXF_LAYOUT

ROOT=Path(__file__).resolve().parents[2]
PDF_FOLDER=ROOT/'data/PDFs'
DXF_FOLDER=ROOT/'data/DXFs'
SKELETON_FOLDER=ROOT/'output/skeletons'
GRAPH_FOLDER=ROOT/'output/graphs'
OUTPUT_FOLDER=ROOT/'output/labels'
PART_FILTER=None  # None = all parts, or a set of part names
SKIP_COMPLETED=True
CONTINUE_ON_ERROR=True

# Optional, for unusual file names: {(part, page): 'file.DXF'} and {(part, page): 'Layout2'}
DXF_PAGE_MAP={}
DXF_LAYOUT_MAP={}

_SKELETON=re.compile(r'(.+)_page([1-9]\d*)_MJ_dpi([1-9]\d*)\.png',re.I)


def _index_files(folder, suffix):
    folder=Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'Input folder does not exist: {folder}')
    index={}
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.casefold()!=suffix:
            continue
        key=path.stem.casefold()
        if key in index:
            raise ValueError(f'Duplicate file stem: {index[key]} and {path}')
        index[key]=path
    return index


def _skeletons():
    if not Path(SKELETON_FOLDER).is_dir():
        raise FileNotFoundError(f'Skeleton folder does not exist: {SKELETON_FOLDER}')
    index={}
    for path in sorted(Path(SKELETON_FOLDER).rglob('*.png')):
        match=_SKELETON.fullmatch(path.name)
        if match is None:
            continue
        part,page,dpi=match[1],int(match[2]),int(match[3])
        key=(part.casefold(),page)
        if key in index:
            raise ValueError(f'Multiple skeletons/DPI values for {part}, page {page}. '
                             'Keep each DPI trial in a separate input folder.')
        index[key]=(path,dpi)
    return index


def batch_main():
    pdfs=_index_files(PDF_FOLDER,'.pdf')
    dxfs=_index_files(DXF_FOLDER,'.dxf')
    skeletons=_skeletons()
    if not Path(GRAPH_FOLDER).is_dir():
        raise FileNotFoundError(f'Graph folder does not exist: {GRAPH_FOLDER}')
    jobs=[];skipped=[];pdf_pages={};used_dxfs={}
    for node_path in sorted(Path(GRAPH_FOLDER).rglob('node_features.npz')):
        graph=node_path.parent
        part,page=_part_page(graph,'_03_graph')
        key=(part.casefold(),page)
        if PART_FILTER is not None and part.casefold() not in {p.casefold() for p in PART_FILTER}:
            continue
        if not _ready_status(graph,'graph_status.json'):
            skipped.append(dict(part=part,page=page,reason='Graph unfinished or failed'))
            continue
        pdf=pdfs.get(part.casefold())
        if pdf is None:
            skipped.append(dict(part=part,page=page,reason='Matching PDF missing'))
            continue
        if pdf not in pdf_pages:
            with fitz.open(pdf) as document:
                pdf_pages[pdf]=len(document)
        if page>pdf_pages[pdf]:
            skipped.append(dict(part=part,page=page,reason='PDF page does not exist'))
            continue
        override=DXF_PAGE_MAP.get((part,page))
        if override is not None:
            dxf=Path(override)
            if not dxf.is_absolute():
                dxf=Path(DXF_FOLDER)/dxf
            candidates=[str(dxf)]
            if not dxf.is_file():
                dxf=None
        else:
            candidates=[f'{part}_page{page}',f'{part}_p{page}',f'{part}_{page}']
            if page==1:
                candidates.append(part)
            matches=[dxfs[name.casefold()] for name in candidates if name.casefold() in dxfs]
            if len(matches)>1:
                raise ValueError(f'Ambiguous DXFs for {part}, page {page}: {matches}. '
                                 'Set DXF_PAGE_MAP explicitly.')
            dxf=matches[0] if matches else None
        if dxf is None:
            skipped.append(dict(part=part,page=page,reason='Matching DXF missing',tried=candidates))
            continue
        dxf_key=str(dxf.resolve()).casefold()
        if dxf_key in used_dxfs:
            raise ValueError(f'The same DXF was paired to multiple pages: {dxf}. '
                             'Each DXF must correspond to one PDF page.')
        used_dxfs[dxf_key]=(part,page)
        if key not in skeletons:
            skipped.append(dict(part=part,page=page,reason='Matching skeleton missing'))
            continue
        skeleton,dpi=skeletons[key]
        try:
            report=json.loads((graph/'report.json').read_text(encoding='utf-8'))
            traces=Path(report['source'])
        except (ValueError,KeyError,OSError) as exc:
            skipped.append(dict(part=part,page=page,reason=f'Graph report invalid: {exc}'))
            continue
        if not _ready_status(traces.parent,'tracing_status.json'):
            skipped.append(dict(part=part,page=page,reason='Tracing unfinished or failed'))
            continue
        inputs=[pdf,dxf,skeleton,traces,node_path,graph/'edges.npz',graph/'report.json']
        missing=[str(p) for p in inputs if not p.is_file()]
        if missing:
            skipped.append(dict(part=part,page=page,reason='Required files missing',missing=missing))
            continue
        jobs.append(dict(part=part,page=page,source_dpi=dpi,pdf_path=str(pdf.resolve()),
            dxf_path=str(dxf.resolve()),skeleton_path=str(skeleton.resolve()),
            traces_path=str(traces.resolve()),graph_dir=str(graph.resolve()),
            dxf_layout=DXF_LAYOUT_MAP.get((part,page),DXF_LAYOUT),
            inputs=[str(p.resolve()) for p in inputs],
            output_folder=str(Path(OUTPUT_FOLDER)/part/f'{part}_page{page}_05_labelling')))
    output=Path(OUTPUT_FOLDER)
    output.mkdir(parents=True,exist_ok=True)
    print(f'Ready pairs: {len(jobs)} | Skipped pages: {len(skipped)}',flush=True)
    for item in skipped:
        print(f"Skipping {item['part']}_page{item['page']}: {item['reason']}",flush=True)
    files=[Path(__file__),Path(__file__).parent.parent/'pdf_fill_cleanup.py',
           Path(__file__).parent.parent/'label_schema.py']
    files += [Path(__file__).with_name(name) for name in (
        'run_label_pair.py','annotation_viewer.html','geometry_label_recovery.py',
        'local_alignment_recovery.py','text_area_recovery.py')]
    def worker(job):
        report=label_pair(pdf_path=job['pdf_path'],dxf_path=job['dxf_path'],
            page_number=job['page'],skeleton_path=job['skeleton_path'],
            traces_path=job['traces_path'],graph_dir=job['graph_dir'],
            out_dir=job['output_folder'],dxf_layout=job['dxf_layout'],source_dpi=job['source_dpi'])
        return dict(labelled=sum(report['counts'].values()),unlabelled=report['unlabelled'],
                    counts=report['counts'],multilabel_counts=report['multilabel_counts'],
                    multiple_label_traces=report['multiple_label_traces'],graph_dir=job['graph_dir'])
    summary=_run_jobs(jobs,output/'batch_labelling_summary.json','labelling_status.json',
        ['label_evidence.npz','annotation_report.json','annotations.html'],files,worker,
        SKIP_COMPLETED,CONTINUE_ON_ERROR,
        metadata=dict(skipped_pages=skipped,class_names=CLASS_NAMES))
    (output/'pairing_summary.json').unlink(missing_ok=True)
    return summary


def main():
    return batch_main()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, data):
    """Atomic save with bounded retries and a recoverable Windows-lock fallback."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(data,indent=2)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',suffix='.tmp',
                prefix=path.name+'.',dir=path.parent,delete=False) as stream:
            temporary=Path(stream.name)
            stream.write(payload);stream.flush();os.fsync(stream.fileno())
        for delay in (0.,.1,.2,.4,.8):
            if delay:sleep(delay)
            try:
                temporary.replace(path)
                try:path.with_suffix('.recovery.json').unlink(missing_ok=True)
                except OSError:pass
                return path
            except PermissionError:
                continue
        recovery=path.with_suffix('.recovery.json')
        try:
            temporary.replace(recovery)
        except OSError:
            recovery=temporary.with_suffix('.recovery.json')
            temporary.replace(recovery)
        print(f'WARNING: Could not replace {path.name}; saved recovery: {recovery}',flush=True)
        return recovery
    finally:
        if temporary is not None:
            try:temporary.unlink(missing_ok=True)
            except OSError:pass


def _read_status(path):
    """Use the newest valid primary/recovery record, including interrupted saves."""
    path=Path(path)
    candidates=[path,path.with_suffix('.recovery.json')]
    candidates.extend(path.parent.glob(path.name+'.*.recovery.json'))
    valid=[]
    for candidate in candidates:
        try:
            value=json.loads(candidate.read_text(encoding='utf-8'))
            if isinstance(value,dict):valid.append((candidate.stat().st_mtime_ns,value))
        except (ValueError,OSError):pass
    return max(valid,key=lambda item:item[0])[1] if valid else {}


def _try_write_json(path,data):
    try:return _write_json(path,data)
    except OSError as exc:
        print(f'WARNING: Could not save {path}: {exc}. Results already written are retained; '
              'this page may be processed again on resume.',flush=True)
        return None


def _same_signature(previous,current):
    def numeric(signature):
        if not isinstance(signature,dict):return None
        codes=dict(signature.get('code_sha256',{}));codes.pop(Path(__file__).name,None)
        return dict(input_sha256=signature.get('input_sha256'),code_sha256=codes)
    return numeric(previous)==numeric(current)


def _run_jobs(jobs, summary_path, status_name, required_outputs, code_files,
              worker, skip_completed=True, continue_on_error=True, metadata=None):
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
    summary = {'found_pages': len(jobs), 'pages': [], **(metadata or {})}
    print(f"Found {len(jobs)} ready pages.", flush=True)
    for index, job in enumerate(jobs, 1):
        out = Path(job['output_folder'])
        out.mkdir(parents=True, exist_ok=True)
        status_path = out / status_name
        record = dict(job)
        start = perf_counter()
        try:
            signature = {'input_sha256': {str(p): _sha256(p) for p in job['inputs']},
                         'code_sha256': code_signature}
            record['signature'] = signature
            previous = {}
            if skip_completed:
                previous = _read_status(status_path)
            if (previous.get('status') == 'completed'
                    and _same_signature(previous.get('signature'), signature)
                    and previous.get('dxf_layout') == job.get('dxf_layout')
                    and all((out/name).is_file() for name in required_outputs)):
                record.update(status='skipped_completed', result=previous.get('result'))
                print(f"[{index}/{len(jobs)}] Already completed: {job['part']}_page{job['page']}", flush=True)
            else:
                print(f"[{index}/{len(jobs)}] Processing: {job['part']}_page{job['page']}", flush=True)
                record['status'] = 'processing'
                _try_write_json(status_path, record)
                record['result'] = worker(job)
                record['status'] = 'completed'
                _try_write_json(status_path, record)
        except Exception as exc:
            record.update(status='failed', error=f"{type(exc).__name__}: {exc}")
            record['traceback']=traceback.format_exc()
            _try_write_json(status_path, record)
            print(f"FAILED: {job['part']}_page{job['page']}: {exc}", flush=True)
        record['elapsed_seconds'] = round(perf_counter()-start, 3)
        if record['status'] != 'skipped_completed':
            _try_write_json(status_path, record)
        summary['pages'].append(record)
        summary['counts'] = {status: sum(p['status'] == status for p in summary['pages'])
                             for status in ('completed', 'skipped_completed', 'failed')}
        _try_write_json(summary_path, summary)
        if record['status'] == 'failed' and not continue_on_error:
            raise RuntimeError(f"Page failed; see {out/status_name}")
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


if __name__=='__main__':
    main()
