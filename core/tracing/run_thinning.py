"""Step 1: render each PDF page, binarise it, thin it and repair the junctions.

Run from the project folder:
    python -m core.tracing.run_thinning
"""
import os
import json
from pathlib import Path
import cv2
import fitz
import numpy as np
from .thinning_gpu import MJ_thinning, gpu_info
from .skeleton_bridges import collapse_crossing_bridges, save_bridge_debug
from .junction_rebuild import rebuild_junctions, save_junction_debug
from time import perf_counter
from ..pdf_fill_cleanup import cleaned_pdf, ink_grayscale

ROOT = Path(__file__).resolve().parents[2]
PDF_FOLDER = ROOT / "data/PDFs"
DPI = 1000
OUTPUT_FOLDER = ROOT / "output/skeletons"

# Binarisation: Otsu threshold with a regional offset for faint strokes
MAX_AUTO_OFFSET = 40
REGION_SIZE_MM = 12.0
CORE_PERCENTILE = 95
CORE_MARGIN = 8
SAVE_BINARY_COMPARISONS = True

# Junction repair (sizes in mm)
COLLAPSE_CROSSING_BRIDGES = True
SAVE_BRIDGE_DEBUG = True
BRIDGE_SETTINGS = dict(max_bridge_mm=2.5,
                       arm_mm=2.0,
                       max_angle_deg=8.0,
                       max_offset_mm=0.25,
                       clear_mm=0.3)
REBUILD_JUNCTIONS = True
SAVE_JUNCTION_DEBUG = True
JUNCTION_DEBUG_SHOW_REJECTED = False
JUNCTION_SETTINGS = dict(arm_mm=0.7,
                         max_angle_deg=6.0,
                         max_offset_mm=0.1,
                         min_arc_radius_mm=1.5,
                         max_region_mm=1.2)


def binarize(gray, invert=True):
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, bw = cv2.threshold(gray, 0, 1, mode + cv2.THRESH_OTSU)
    return bw.astype(np.uint8)


def automatic_offset_binary(gray, dpi, invert=True):
    """Otsu binarisation with a regional threshold offset for faint strokes."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected a uint8 grayscale image")
    if not 0 <= MAX_AUTO_OFFSET <= 254 or dpi <= 0:
        raise ValueError("Invalid offset or DPI")
    if REGION_SIZE_MM <= 0 or not 0 <= CORE_PERCENTILE <= 100:
        raise ValueError("Invalid regional settings")
    otsu, initial = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    del initial
    height, width = gray.shape
    tile = max(32, int(round(REGION_SIZE_MM * dpi / 25.4)))
    ny = (height + tile - 1) // tile
    nx = (width + tile - 1) // tile
    offsets = np.zeros((ny, nx), np.float32)
    reliable = 0
    radius = max(2, int(round(0.15 * dpi / 25.4)))
    kh = np.ones((1, 2 * radius + 1), np.uint8)
    kv = kh.T.copy()
    for iy in range(ny):
        y0, y1 = iy * tile, min(height, (iy + 1) * tile)
        for ix in range(nx):
            x0, x1 = ix * tile, min(width, (ix + 1) * tile)
            ya, yb = max(0, y0-radius), min(height, y1+radius)
            xa, xb = max(0, x0-radius), min(width, x1+radius)
            patch = gray[ya:yb, xa:xb]
            loh = cv2.erode(patch, kh)
            lov = cv2.erode(patch, kv)
            hih = cv2.dilate(patch, kh)
            hiv = cv2.dilate(patch, kv)
            centres = ((patch == loh) & ((hih-patch) >= 20)) | (
                       (patch == lov) & ((hiv-patch) >= 20))
            ys, xs = slice(y0-ya, y1-ya), slice(x0-xa, x1-xa)
            local = patch[ys, xs]
            mask = centres[ys, xs] & (local <= otsu)
            values = local[mask]
            if values.size >= 8:
                floor = float(np.percentile(values, CORE_PERCENTILE)) + CORE_MARGIN
                target = min(otsu, max(0.0, otsu-MAX_AUTO_OFFSET, floor))
                offsets[iy, ix] = otsu-target
                reliable += 1
    bw = np.empty_like(gray)
    xcoords = ((np.arange(width, dtype=np.float32)+0.5)/tile-0.5)[None, :]
    for y0 in range(0, height, 256):
        y1 = min(height, y0+256)
        ycoords = ((np.arange(y0, y1, dtype=np.float32)+0.5)/tile-0.5)[:, None]
        mapx = np.broadcast_to(xcoords, (y1-y0, width)).copy()
        mapy = np.broadcast_to(ycoords, (y1-y0, width)).copy()
        field = cv2.remap(offsets, mapx, mapy, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        ink = gray[y0:y1] <= (otsu-field)
        bw[y0:y1] = ink if invert else ~ink
    info = {"method": "experimental_regional_otsu_offset", "dpi": int(dpi),
            "otsu_threshold": float(otsu), "max_allowed_offset": MAX_AUTO_OFFSET,
            "offset_min": float(offsets.min()), "offset_max": float(offsets.max()),
            "offset_mean": float(offsets.mean()), "region_size_mm": REGION_SIZE_MM,
            "core_percentile": CORE_PERCENTILE, "core_margin": CORE_MARGIN,
            "regions_with_core_evidence": reliable, "total_regions": int(ny*nx),
            "region_offsets": offsets.tolist()}
    return bw, offsets, info


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save: {path}")


def render_pdf_pages_pymupdf(pdf_path, dpi=DPI):
    pages = []
    with cleaned_pdf(pdf_path) as (doc, report):
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72),
                                   colorspace=fitz.csRGB, alpha=False)
            rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
            gray = ink_grayscale(rgb)
            pages.append(gray)
    return pages


def _process_page(page, base, page_number, out_dir, dpi, invert, original_page=None):
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72),
                           colorspace=fitz.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    gray = ink_grayscale(rgb)
    del rgb, pix
    removed = np.zeros_like(gray)
    if original_page is not None:
        pix = original_page.get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72),
                                      colorspace=fitz.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        original = ink_grayscale(rgb)
        for row in range(0, gray.shape[0], 512):
            rows = slice(row, row+512)
            difference = gray[rows].astype(np.int16)-original[rows].astype(np.int16)
            removed[rows][difference > 40] = 255
        del original, rgb, pix
    prefix = f"{base}_page{page_number}"
    save_image(out_dir / f"{prefix}_01_cleaned_gray.png", gray)
    save_image(out_dir / f"{prefix}_02_removed_colour.png", removed)
    del removed
    bw, offsets, info = automatic_offset_binary(gray, dpi, invert)
    save_image(out_dir / f"{prefix}_03_binary.png", (1-bw)*255)
    offset_view = np.round(offsets/max(1, MAX_AUTO_OFFSET)*255).astype(np.uint8)
    save_image(out_dir / f"{prefix}_04_offset_map.png",
               cv2.resize(offset_view, None, fx=12, fy=12, interpolation=cv2.INTER_NEAREST))
    if SAVE_BINARY_COMPARISONS:
        info["comparison_thresholds"] = {}
        for offset in (0, 20, 40):
            used = max(0.0, info["otsu_threshold"]-offset)
            mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
            _, candidate = cv2.threshold(gray, used, 1, mode)
            save_image(out_dir / f"{prefix}_compare_binary_otsu_minus{offset}.png",
                       (1-candidate)*255)
            info["comparison_thresholds"][str(offset)] = used
            del candidate
    (out_dir / f"{prefix}_binarization.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")
    print(f"Automatic offsets: {info['offset_min']:.1f} to {info['offset_max']:.1f}; "
          f"base Otsu: {info['otsu_threshold']:g}", flush=True)
    del gray
    print("Thinning on CUDA GPU...", flush=True)
    started = perf_counter()
    skel = MJ_thinning(bw)
    print(f"GPU thinning time: {perf_counter()-started:.2f} seconds", flush=True)
    out_path = out_dir / f"{prefix}_MJ_dpi{dpi}.png"
    if COLLAPSE_CROSSING_BRIDGES:
        save_image(out_dir / f"{prefix}_MJ_dpi{dpi}_raw.png",
                   ((1-skel)*255).astype(np.uint8))
        started = perf_counter()
        raw_skel = skel
        skel, bridge_report = collapse_crossing_bridges(raw_skel, dpi, **BRIDGE_SETTINGS)
        if SAVE_BRIDGE_DEBUG:
            save_bridge_debug(raw_skel, skel, bridge_report,
                              out_dir / f"{prefix}_bridges_debug.png")
        del raw_skel
        (out_dir / f"{prefix}_bridges.json").write_text(
            json.dumps(bridge_report, indent=2), encoding="utf-8")
        print(f"Crossing bridges collapsed: {bridge_report['collapsed']} "
              f"(rejected {bridge_report['rejected']}) in "
              f"{perf_counter()-started:.2f} seconds", flush=True)
    if REBUILD_JUNCTIONS:
        if not COLLAPSE_CROSSING_BRIDGES:
            save_image(out_dir / f"{prefix}_MJ_dpi{dpi}_raw.png",
                       ((1-skel)*255).astype(np.uint8))
        started = perf_counter()
        before = skel
        skel, junction_report = rebuild_junctions(before, bw, dpi, **JUNCTION_SETTINGS)
        if SAVE_JUNCTION_DEBUG:
            save_junction_debug(bw, before, skel, junction_report,
                                out_dir / f"{prefix}_junctions_debug.png",
                                show_rejected=JUNCTION_DEBUG_SHOW_REJECTED)
        del before
        (out_dir / f"{prefix}_junctions.json").write_text(
            json.dumps(junction_report, indent=2), encoding="utf-8")
        print(f"Junctions rebuilt: {junction_report['rebuilt']} of "
              f"{junction_report['regions']} regions in "
              f"{perf_counter()-started:.2f} seconds", flush=True)
    save_image(out_path, ((1-skel)*255).astype(np.uint8))
    print("Saved:", out_path)
    return out_path


def process_pdf_proposed(pdf_path, out_dir=OUTPUT_FOLDER, dpi=DPI, invert=True):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with cleaned_pdf(pdf_path) as (doc, report), fitz.open(pdf_path) as original:
        (out_dir / f"{Path(pdf_path).stem}_fill_cleanup.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        print("Large coloured fills removed:", report['removed_fill_count'], flush=True)
        for idx in range(len(doc)):
            _process_page(doc[idx], Path(pdf_path).stem, idx+1, out_dir, dpi, invert,
                          original_page=original[idx])


def process_pdf_page(pdf_path, page_number, out_dir, dpi=DPI, invert=True):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with cleaned_pdf(pdf_path) as (doc, report), fitz.open(pdf_path) as original:
        (out_dir / f"{Path(pdf_path).stem}_fill_cleanup.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        if not 1 <= page_number <= len(doc):
            raise ValueError(f"PDF page {page_number} does not exist: {pdf_path}")
        return _process_page(doc[page_number-1], Path(pdf_path).stem,
                             page_number, out_dir, dpi, invert, original_page=original[page_number-1])


if __name__ == "__main__":
    info = gpu_info()
    print(f"GPU thinning enabled: {info['name']}", flush=True)
    pdf_files = sorted(p for p in PDF_FOLDER.iterdir()
                       if p.is_file() and p.suffix.lower() == ".pdf")
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {PDF_FOLDER}")
    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        process_pdf_proposed(pdf_path, OUTPUT_FOLDER/pdf_path.stem, dpi=DPI)
