from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from ..config import get_path, work_dir
from ..schema import Schema
from ..validate import field_issues
from .images import find_page_files, load_image
from .sources import load_sources
from .split import assign_splits, load_split_file, save_split_file


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def prepare(cfg: dict, schema: Schema, log=print) -> Path:
    wd = work_dir(cfg)
    rep_dir = wd / "reports"
    n_pages = schema.num_pages
    pre = get_path(cfg, "data.preprocess", {}) or {}
    cache = bool(get_path(cfg, "data.cache_images", True))
    cache_side = int(get_path(cfg, "data.cache_max_side", 2048))
    mismatch = get_path(cfg, "data.page_count_mismatch", "skip")

    records, report = load_sources(get_path(cfg, "data.sources", []), schema)
    log(f"Loaded {len(records)} matched forms from {len(get_path(cfg, 'data.sources', []))} source(s)")

    col_rows = []
    for src, cols in report.get("columns", {}).items():
        for c in cols:
            col_rows.append({"source": src, "field": c.field, "method": c.method, "score": c.score,
                             "column_header": c.header})
    _write_csv(rep_dir / "schema_columns.csv", col_rows)
    missing = sorted({r["field"] for r in col_rows if r["method"] == "missing"})
    fuzzy = sorted({r["field"] for r in col_rows if r["method"] == "fuzzy"})
    if missing:
        log(f"WARNING: {len(missing)} schema fields have NO table column (always null in ground truth): {missing}")
    if fuzzy:
        log(f"NOTE: {len(fuzzy)} fields matched a column header approximately; check reports/schema_columns.csv")
    unused_rows = [{"source": s, "column_index": i, "header": h}
                   for s, cols in report.get("unused_columns", {}).items() for i, h in cols]
    _write_csv(rep_dir / "unused_columns.csv", unused_rows)
    _write_csv(rep_dir / "folder_matching.csv", report.get("matches", []))
    n_unmatched = sum(1 for m in report.get("matches", []) if m["status"] == "UNMATCHED")
    if n_unmatched:
        log(f"WARNING: {n_unmatched} image folders had no table row; see reports/folder_matching.csv")
    for w in report.get("warnings", []):
        log("WARNING:", w)

    kept, excluded = [], []
    for r in records:
        try:
            if "page_files" in r:
                files = [Path(f) for f in r["page_files"]]
                gone = [str(f) for f in files if not f.exists()]
                if gone:
                    raise FileNotFoundError(", ".join(gone[:3]))
            else:
                files = find_page_files(r["folder"], pdf_cache=wd / "pdf_pages" / _safe(r["id"]))
        except Exception as e:
            excluded.append({"id": r["id"], "reason": f"error listing pages: {e}"})
            continue
        if len(files) != n_pages:
            if len(files) > n_pages and mismatch == "first_n":
                files = files[:n_pages]
            else:
                excluded.append({"id": r["id"], "reason": f"expected {n_pages} page images, found {len(files)}",
                                 "files": "; ".join(p.name for p in files)})
                continue
        pages = []
        for k, src in enumerate(files, start=1):
            if cache:
                dst = wd / "images" / _safe(r["id"]) / f"page_{k}.jpg"
                if not dst.exists() or Path(src).stat().st_mtime > dst.stat().st_mtime:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    load_image(src, exif_transpose=pre.get("exif_transpose", True),
                               autocontrast=pre.get("autocontrast", False),
                               max_side=cache_side).save(dst, quality=93)
                pages.append(str(dst))
            else:
                pages.append(str(src))
        r["pages"] = pages
        r["page_sources"] = [str(p) for p in files]
        r.pop("page_files", None)
        kept.append(r)
    _write_csv(rep_dir / "excluded_forms.csv", excluded)
    if excluded:
        log(f"Excluded {len(excluded)} forms (see reports/excluded_forms.csv)")

    gt_issues, fill = [], Counter()
    for r in kept:
        for f in schema.fields:
            v = r["gt"].get(f.key)
            if v is not None:
                fill[f.key] += 1
            for issue in field_issues(v, f):
                gt_issues.append({"id": r["id"], "field": f.key, "value": v, "issue": issue})
    _write_csv(rep_dir / "ground_truth_issues.csv", gt_issues)
    if gt_issues:
        log(f"NOTE: {len(gt_issues)} ground-truth values fall outside the schema domain "
            f"(reports/ground_truth_issues.csv). Fix the labels or widen the schema.")

    split_path = wd / "splits.json"
    existing = load_split_file(split_path) if get_path(cfg, "split.freeze_existing", True) else {}
    assignments = assign_splits(
        [r["id"] for r in kept], get_path(cfg, "split.ratios", {"train": 0.6, "val": 0.2, "test": 0.2}),
        int(get_path(cfg, "split.seed", 42)), existing, get_path(cfg, "split.new_data_to"))
    save_split_file(split_path, assignments, int(get_path(cfg, "split.seed", 42)))
    for r in kept:
        r["split"] = assignments[r["id"]]

    manifest = wd / "manifest.jsonl"
    with open(manifest, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r["split"] for r in kept)
    summary = {
        "forms": len(kept), "excluded": len(excluded), "unmatched_folders": n_unmatched,
        "split_counts": dict(counts), "fields": len(schema.fields),
        "fields_without_excel_column": missing,
        "fill_rate": {f.key: round(fill[f.key] / max(1, len(kept)), 3) for f in schema.fields},
        "schema_fingerprint": schema.fingerprint(),
    }
    (rep_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Split: {dict(counts)}  ->  {manifest}")
    return manifest


def load_manifest(cfg: dict, split: str | None = None) -> list[dict]:
    path = work_dir(cfg) / "manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m formnet prepare` first")
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split:
        wanted = set(split.split("+"))
        recs = [r for r in recs if r["split"] in wanted]
    return recs
