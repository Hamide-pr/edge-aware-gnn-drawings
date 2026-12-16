"""Step 2: extract the traces from the skeletons of step 1.

Run from the project folder:
    python -m core.tracing.run_tracing
"""
import cv2
import json
import hashlib
import re
import traceback
import os
import tempfile
from datetime import datetime
from time import perf_counter
from .intersection_splitting import split_at_intersections, merge_close_junctions
import numpy as np
from pathlib import Path
from .trace_extraction_gpu import require_cuda, overlay_cuda, coverage_cuda, cp

_TIMINGS = {}


def _timed(function):
    def wrapped(*args, **kwargs):
        cp.cuda.get_current_stream().synchronize()
        start = perf_counter()
        result = function(*args, **kwargs)
        cp.cuda.get_current_stream().synchronize()
        seconds = perf_counter()-start
        _TIMINGS.setdefault(function.__name__, []).append(round(seconds, 4))
        print(f"Timing {function.__name__}: {seconds:.2f}s", flush=True)
        return result
    return wrapped


from .trace_extraction_gpu import (
    extract_traces,
    smooth_traces,
    split_traces_at_corners,
    absorb_tiny_fragments,
    merge_junctions_and_terminals,
    merge_collinear_traces,
)

ROOT = Path(__file__).resolve().parents[2]
INPUT_FOLDER = ROOT / "output/skeletons"
OUTPUT_FOLDER = ROOT / "output/traces"
SKIP_COMPLETED = True
MERGE_JUNCTIONS_PX = 5.0
CONTINUE_ON_ERROR = True

IMG_PATH = INPUT_FOLDER / "example/example_page1_MJ_dpi1000.png"
OUT_DIR = OUTPUT_FOLDER / "example/example_page1_02_tracing"


def _save_png(out_path, image):
    """Encode once; publish atomically, with a fresh name if replacement fails."""
    out_path=Path(out_path);out_path.parent.mkdir(parents=True,exist_ok=True)
    ok,encoded=cv2.imencode('.png',image)
    if not ok:raise OSError('OpenCV could not encode the trace preview as PNG')
    candidates=[out_path,out_path.with_name(out_path.stem+'_latest.png'),
                out_path.with_name(out_path.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.png')]
    errors=[]
    for destination in candidates:
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent,suffix='.tmp',delete=False) as stream:
                temporary=Path(stream.name);stream.write(memoryview(encoded))
            os.replace(temporary,destination)
            if destination!=out_path:
                print(f'Could not replace {out_path}; saved a fresh preview instead.',flush=True)
            print(f'Saved: {destination}',flush=True)
            return str(destination)
        except OSError as exc:
            errors.append(str(exc))
        finally:
            if temporary is not None:temporary.unlink(missing_ok=True)
    raise OSError('Could not save the PNG to the requested or fallback paths: '+'; '.join(errors))


def _save_final_traces(traces,path):
    path=Path(path);saved=np.empty(len(traces),dtype=object);saved[:]=traces
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npy',delete=False) as stream:
            temporary=Path(stream.name);np.save(stream,saved,allow_pickle=True)
        os.replace(temporary,path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    print(f'Saved: {path}',flush=True)


def _finish_intersections(skel,traces,out_dir):
    """Final trace data are saved before attempting the optional preview."""
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    final,report=split_at_intersections(traces,skeleton=skel,contact_distance=2.0)
    print('After intersection splitting:',len(final))
    print('Intersection locations:',report['intersection_count'])
    print('Skeleton-confirmed endpoint contacts:',report['skeleton_contacts_recovered'])
    if MERGE_JUNCTIONS_PX:
        final,merge=merge_close_junctions(final,MERGE_JUNCTIONS_PX)
        kept=merge.pop('kept_input_indices')
        report['parent_trace_ids']=[report['parent_trace_ids'][i] for i in kept]
        report['close_junction_merge']=merge
        print(f"Close junctions merged: {merge['merged_crossings']} crossings, "
              f"{merge['tiny_pieces_removed']} tiny pieces removed, "
              f"max end shift {merge['max_endpoint_shift_px']} px",flush=True)
    _save_final_traces(final,out_dir/'traces_intersection_split.npy')
    _write_json(out_dir/'intersection_split_report.json',report)
    try:
        preview=draw_trace_overlay(skel,final,out_dir/'05_intersection_split.png')
        report['preview_path']=preview
    except (OSError,cv2.error) as exc:
        report['preview_path']=None;report['preview_error']=str(exc)
        print(f'Trace data saved successfully. Preview could not be saved: {exc}',flush=True)
    _write_json(out_dir/'intersection_split_report.json',report)
    return dict(trace_count=len(final),intersection_count=int(report['intersection_count']),
                final_traces=str(out_dir/'traces_intersection_split.npy'),
                preview_path=report['preview_path'])


def finish_intersections(img_path=None,out_dir=None):
    """Resume from traces_collineared.npy; do not repeat extraction or merging."""
    img_path=Path(IMG_PATH if img_path is None else img_path)
    out_dir=Path(OUT_DIR if out_dir is None else out_dir)
    gray=cv2.imread(str(img_path),cv2.IMREAD_GRAYSCALE)
    if gray is None:raise FileNotFoundError(img_path)
    source=out_dir/'traces_collineared.npy'
    traces=[np.asarray(t,float) for t in np.load(source,allow_pickle=True)]
    status=out_dir/'tracing_status.json'
    _write_json(status,dict(status='processing',stage='final_intersection_splitting'))
    try:
        result=_finish_intersections((gray<128).astype(np.uint8),traces,out_dir)
    except Exception as exc:
        _write_json(status,dict(status='failed',stage='final_intersection_splitting',error=str(exc)))
        raise
    _write_json(status,dict(status='completed',stage='final_intersection_splitting',
                           input_skeleton=str(img_path),result=result))
    return result


def draw_trace_overlay(
    skel: np.ndarray,
    traces,
    out_path: Path,
    seed: int = 42,
    circles=None,
    circle_radius: int = 12,
    circle_color=(0, 255, 255),
    circle_thickness: int = 2,
):
    vis = overlay_cuda(skel, traces, seed=seed)

    if circles is not None:
        for (cr, cc) in circles:
            cv2.circle(
                vis,
                (int(round(cc)), int(round(cr))),
                circle_radius,
                circle_color,
                circle_thickness,
                lineType=cv2.LINE_AA,
            )

    return _save_png(out_path,vis)


def compute_coverage(skel: np.ndarray, traces) -> float:
    return coverage_cuda(skel, traces)


def process_image(img_path=None, out_dir=None):
    _TIMINGS.clear()
    print(f"CUDA tracing acceleration: {require_cuda()}", flush=True)
    print("CPU: ordered walks, merge decisions, intersections and file I/O.", flush=True)
    img_path = Path(IMG_PATH) if img_path is None else Path(img_path)
    out_dir = Path(OUT_DIR) if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image at: {img_path}")

    bw = (gray < 128).astype(np.uint8)
    skel = bw

    print("Unique gray values:", np.unique(gray))
    print("Unique bw values:", np.unique(bw))

    traces = extract_traces(skel, min_length=2)
    traces_smooth = smooth_traces(traces, window=3)

    print("Raw traces:", len(traces))
    print("Smoothed traces:", len(traces_smooth))
    compute_coverage(skel, traces_smooth)

    draw_trace_overlay(
        skel,
        traces_smooth,
        out_dir / "01_smoothed_traces_overlay.png",
    )

    traces_split = split_traces_at_corners(
        traces_smooth,
        k=3,
        angle_threshold=35.0,
        min_dist=8,
        min_seg_len=4,
    )

    print("After corner splitting:", len(traces_split))
    compute_coverage(skel, traces_split)

    draw_trace_overlay(
        skel,
        traces_split,
        out_dir / "02_split_traces_overlay.png",
    )

    np.save(
        out_dir / "traces_splitted.npy",
        np.array(traces_split, dtype=object),
        allow_pickle=True,
    )
    print("Saved: traces_splitted.npy")

    traces_absorbed, absorb_stats = absorb_tiny_fragments(
        traces_split,
        max_tiny_length=10,
        snap_tol=2.5,
        multi_candidate_angle_threshold_deg=50.0,
        tangent_k=3,
    )

    absorption_circles = absorb_stats["absorbed_centroids"]

    print("After absorbing tiny fragments:", len(traces_absorbed))
    print(
        "Absorbed tiny fragments:",
        absorb_stats["n_absorbed"],
        "| single:",
        absorb_stats["n_absorbed_single"],
        "| multi:",
        absorb_stats["n_absorbed_multi"],
        "| skipped no match:",
        absorb_stats["n_skipped_no_match"],
        "| skipped ambiguous:",
        absorb_stats["n_skipped_ambiguous"],
    )

    compute_coverage(skel, traces_absorbed)

    draw_trace_overlay(
        skel,
        traces_absorbed,
        out_dir / "03_absorbed_tiny_fragments.png",
        circles=absorption_circles,
    )

    np.save(
        out_dir / "traces_absorbed.npy",
        np.array(traces_absorbed, dtype=object),
        allow_pickle=True,
    )
    print("Saved: traces_absorbed.npy")

    traces_merged_junctions = merge_junctions_and_terminals(
        traces_absorbed,
        merge_tol=2.5,
        min_points=4,
        bridge_tol=5.0,
    )

    traces_collineared = merge_collinear_traces(
        traces_merged_junctions,
        dist_thresh=5.0,
        perp_thresh=1.5,
        tangent_k=3,
        min_trace_points=3,
        max_tangent_angle=35.0,
        max_gap_angle=40.0,
        score_thresh=3.0,
        max_rounds=5,
    )

    print("After collinear merging:", len(traces_collineared))
    compute_coverage(skel, traces_collineared)

    draw_trace_overlay(
        skel,
        traces_collineared,
        out_dir / "04_collinear_merged.png",
    )

    np.save(
        out_dir / "traces_collineared.npy",
        np.array(traces_collineared, dtype=object),
        allow_pickle=True,
    )
    print("Saved: traces_collineared.npy")

    final_result=_finish_intersections(skel,traces_collineared,out_dir)

    _write_json(out_dir / "tracing_timings.json", {
        "stage_seconds": _TIMINGS,
        "backend": "CUDA accelerated, with CPU topology decisions and I/O",
        "parameters": "Original pixel-based tracing thresholds retained",
    })
    cp.get_default_memory_pool().free_all_blocks()
    return final_result


_SKELETON_NAME = re.compile(
    r"^(?P<part>.+)_page(?P<page>[1-9]\d*)_MJ_dpi(?P<dpi>[1-9]\d*)\.png$",
    re.IGNORECASE,
)
_REQUIRED_OUTPUTS = (
    "01_smoothed_traces_overlay.png", "02_split_traces_overlay.png",
    "03_absorbed_tiny_fragments.png", "04_collinear_merged.png",
    "05_intersection_split.png", "traces_splitted.npy", "traces_absorbed.npy",
    "traces_collineared.npy", "traces_intersection_split.npy",
    "intersection_split_report.json", "tracing_timings.json",
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def batch_main():
    input_folder = Path(INPUT_FOLDER)
    output_folder = Path(OUTPUT_FOLDER)
    if not input_folder.is_dir():
        raise FileNotFoundError(f"Skeleton folder not found: {input_folder}")
    jobs = []
    seen = {}
    for image in sorted(input_folder.rglob("*")):
        if not image.is_file():
            continue
        match = _SKELETON_NAME.fullmatch(image.name)
        if match is None:
            continue
        part = match["part"]
        page = int(match["page"])
        key = (part.casefold(), page)
        if key in seen:
            raise ValueError(f"Duplicate skeletons for {part}, page {page}:\n"
                             f"{seen[key]}\n{image}\n"
                             "Keep only one skeleton/DPI per part and page.")
        seen[key] = image
        page_id = f"{part}_page{page}"
        folder = output_folder / part / f"{page_id}_02_tracing"
        jobs.append((part, page, int(match["dpi"]), image, folder))
    if not jobs:
        raise FileNotFoundError(f"No final *_pageN_MJ_dpiN.png skeletons in {input_folder}")
    jobs.sort(key=lambda job: (job[0].casefold(), job[1]))
    output_folder.mkdir(parents=True, exist_ok=True)
    code_files = (Path(__file__), Path(__file__).with_name("trace_extraction_gpu.py"),
                  Path(__file__).with_name("intersection_splitting.py"))
    code_signature = {p.name: _sha256(p) for p in code_files}
    summary = {"input_folder": str(input_folder), "output_folder": str(output_folder),
               "found_pages": len(jobs), "pages": []}
    summary_path = output_folder / "batch_tracing_summary.json"
    print(f"Found {len(jobs)} final skeletons. Output: {output_folder}", flush=True)
    for index, (part, page, dpi, image, folder) in enumerate(jobs, start=1):
        folder.mkdir(parents=True, exist_ok=True)
        status_path = folder / "tracing_status.json"
        signature = {"source_sha256": _sha256(image), "code_sha256": code_signature}
        record = {"part": part, "page": page, "dpi": dpi,
                  "input_skeleton": str(image), "output_folder": str(folder),
                  "signature": signature}
        saved = {}
        if SKIP_COMPLETED and status_path.is_file():
            try:
                saved = json.loads(status_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                pass
        if (saved.get("status") == "completed" and saved.get("signature") == signature
                and all((folder/name).is_file() for name in _REQUIRED_OUTPUTS)):
            record.update(status="skipped_completed", result=saved.get("result"))
            print(f"[{index}/{len(jobs)}] Already completed: {part}_page{page}", flush=True)
        else:
            print(f"\n[{index}/{len(jobs)}] Tracing: {part}_page{page}", flush=True)
            record["status"] = "processing"
            _write_json(status_path, record)
            started = perf_counter()
            try:
                record["result"] = process_image(image, folder)
                record["status"] = "completed"
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                (folder/"tracing_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"FAILED: {part}_page{page}: {exc}", flush=True)
            record["elapsed_seconds"] = round(perf_counter()-started, 3)
            _write_json(status_path, record)
        summary["pages"].append(record)
        summary["counts"] = {status: sum(p["status"] == status for p in summary["pages"])
                             for status in ("completed", "skipped_completed", "failed")}
        _write_json(summary_path, summary)
        if record["status"] == "failed" and not CONTINUE_ON_ERROR:
            raise RuntimeError(f"Tracing failed. See {folder/'tracing_error.txt'}")
    print(f"\nBatch finished: {summary['counts']}", flush=True)
    print(f"Summary: {summary_path}", flush=True)
    if summary["counts"]["failed"]:
        raise RuntimeError("Some pages failed; inspect batch_tracing_summary.json. "
                           "Successful page outputs have been saved.")
    return summary


def main(img_path=None, out_dir=None):
    if img_path is not None or out_dir is not None:
        return process_image(img_path, out_dir)
    return batch_main()


extract_traces = _timed(extract_traces)
smooth_traces = _timed(smooth_traces)
split_traces_at_corners = _timed(split_traces_at_corners)
absorb_tiny_fragments = _timed(absorb_tiny_fragments)
merge_junctions_and_terminals = _timed(merge_junctions_and_terminals)
merge_collinear_traces = _timed(merge_collinear_traces)
split_at_intersections = _timed(split_at_intersections)
draw_trace_overlay = _timed(draw_trace_overlay)
compute_coverage = _timed(compute_coverage)

if __name__ == "__main__":
    main()
