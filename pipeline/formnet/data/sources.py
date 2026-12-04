from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from ..normalize import clean_value
from ..schema import Schema
from .images import IMG_EXTS, natural_key
from .table import load_ground_truth, normalize_header

LABEL_FILES = ("ground_truth.json", "labels.json", "fields.json", "label.json")


def norm_name(s: str | None) -> str:
    s = (s or "").replace("_", " ")
    s = re.sub(r"\(\d+\)", " ", s)
    s = re.sub(r"[^A-Za-zঀ-৿ऀ-ॿ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().upper()


def norm_exact(s) -> str:
    return re.sub(r"[\s_]+", " ", str(s or "")).strip().casefold()


def _subfolders(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"folder not found: {root}")
    return sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))),
                  key=lambda p: natural_key(p.name))


def match_by_name(folders: list[Path], rows: list[dict], name_key: str, cutoff: float):
    names = [norm_name(r["gt"].get(name_key)) for r in rows]
    cand = []
    per_folder: dict[int, list[float]] = {}
    for fi, folder in enumerate(folders):
        fn = norm_name(folder.name)
        for ri, n in enumerate(names):
            if not n or not fn:
                continue
            score = 1.0 if fn == n else difflib.SequenceMatcher(None, fn, n).ratio()
            per_folder.setdefault(fi, []).append(score)
            if score >= cutoff:
                cand.append((score, fi, ri))
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    result: dict[int, tuple[int, float, str]] = {}
    taken: set[int] = set()
    for score, fi, ri in cand:
        if fi in result or ri in taken:
            continue
        scores = sorted(per_folder.get(fi, []), reverse=True)
        note = "ambiguous: another row has a near-identical name" if len(scores) > 1 and scores[0] - scores[1] < 0.03 else ""
        result[fi] = (ri, round(score, 3), note)
        taken.add(ri)
    return result


def _match(folders, rows, src):
    mode = src.get("match_by", "name")
    if mode == "form_id":
        src.setdefault("match_field", "form_id")
        mode = "contains"
    field =src.get("match_field") or src.get("name_field") or ("patient_name" if mode == "name" else "form_id")
    if mode == "name":
        return match_by_name(folders, rows, field, float(src.get("fuzzy_cutoff", 0.85))), field
    if mode == "index":
        return {i: (i, 1.0, "paired by order") for i in range(min(len(folders), len(rows)))}, field
    if mode in ("exact", "contains"):
        out, taken = {}, set()
        for fi, f in enumerate(folders):
            fn = norm_exact(f.name)
            for ri, r in enumerate(rows):
                v = norm_exact(r["gt"].get(field))
                if ri in taken or not v:
                    continue
                if (mode == "exact" and fn == v) or (mode != "exact" and v in fn):
                    out[fi] = (ri, 1.0, "")
                    taken.add(ri)
                    break
        return out, field
    raise ValueError(f"unknown match_by '{mode}' (name | exact | contains | index)")


def _load_table(src, schema, report, with_headers=False):
    path = src.get("table") or src.get("excel")
    if not path:
        raise ValueError(f"source '{src['name']}': set 'table:' (xlsx/csv/...)")
    res = load_ground_truth(path, schema, sheet=src.get("sheet"), header_row=int(src.get("header_row", 1)),
                            fuzzy_cutoff=float(src.get("header_fuzzy_cutoff", 0.9)), return_headers=True)
    rows, colrep, unused, headers = res
    report.setdefault("columns", {})[src["name"]] = colrep
    report.setdefault("unused_columns", {})[src["name"]] = unused
    return rows, headers


def load_table_folders(src: dict, schema: Schema, report: dict) -> list[dict]:
    rows, _ = _load_table(src, schema, report)
    folders = _subfolders(Path(src["images_root"]))
    assign, field = _match(folders, rows, src)
    records, match_rows = [], []
    for fi, folder in enumerate(folders):
        if fi not in assign:
            match_rows.append({"source": src["name"], "folder": folder.name, "row": None, "row_value": None,
                               "score": None, "status": "UNMATCHED", "note": ""})
            continue
        ri, score, note = assign[fi]
        row = rows[ri]
        match_rows.append({"source": src["name"], "folder": folder.name, "row": row["row_number"],
                           "row_value": row["gt"].get(field), "score": score, "status": "matched", "note": note})
        records.append({"id": f"{src['name']}/{folder.name}", "source": src["name"], "folder": str(folder),
                        "gt": row["gt"], "match": {"row": row["row_number"], "score": score, "note": note}})
    matched_rows = {assign[fi][0] for fi in assign}
    for ri, row in enumerate(rows):
        if ri not in matched_rows:
            match_rows.append({"source": src["name"], "folder": None, "row": row["row_number"],
                               "row_value": row["gt"].get(field), "score": None, "status": "ROW_WITHOUT_FOLDER",
                               "note": ""})
    report.setdefault("matches", []).extend(match_rows)
    return records


def _resolve(p: str, base: Path) -> str:
    q = Path(str(p).strip()).expanduser()
    return str(q if q.is_absolute() else base / q)


def load_table_paths(src: dict, schema: Schema, report: dict) -> list[dict]:
    rows, headers = _load_table(src, schema, report)
    table = Path(src.get("table") or src.get("excel"))
    base = Path(src.get("images_root") or src.get("base_dir") or table.parent)
    norm = [normalize_header(h) for h in headers]

    def col(name):
        n = normalize_header(name)
        if n not in norm:
            raise ValueError(f"source '{src['name']}': column '{name}' not in {table.name}")
        return norm.index(n)

    img_cols = [col(c) for c in src.get("image_columns", [])]
    one_col = col(src["image_column"]) if src.get("image_column") else None
    if not img_cols and one_col is None:
        raise ValueError(f"source '{src['name']}': set image_columns: [...] or image_column:")
    sep = src.get("separator", "|")
    id_col = col(src["id_column"]) if src.get("id_column") else None
    records = []
    for row in rows:
        cells = row["cells"]
        if img_cols:
            files = [cells[i] for i in img_cols if i < len(cells) and cells[i]]
        else:
            files = [x for x in re.split(re.escape(sep), str(cells[one_col] or "")) if x.strip()]
        rid = str(cells[id_col]).strip() if id_col is not None and cells[id_col] is not None else f"row{row['row_number']}"
        records.append({"id": f"{src['name']}/{rid}", "source": src["name"], "gt": row["gt"],
                        "page_files": [_resolve(f, base) for f in files], "match": {"row": row["row_number"]}})
    return records


def load_jsonl(src: dict, schema: Schema, report: dict) -> list[dict]:
    path = Path(src["path"])
    base = Path(src.get("base_dir") or path.parent)
    records = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        d = json.loads(line)
        fields = d.get("fields") or d.get("labels") or d.get("gt") or {}
        images = d.get("images") or d.get("pages") or ([d["image"]] if d.get("image") else [])
        gt = {f.key: clean_value(fields.get(f.key), f) for f in schema.fields}
        records.append({"id": f"{src['name']}/{d.get('id', n)}", "source": src["name"], "gt": gt,
                        "page_files": [_resolve(i, base) for i in images], "match": {"line": n}})
    return records


def load_json_folders(src: dict, schema: Schema, report: dict) -> list[dict]:
    root = Path(src["root"])
    if not root.is_dir():
        report.setdefault("warnings", []).append(f"{src['name']}: {root} does not exist yet; skipped")
        return []
    records = []
    for folder in _subfolders(root):
        lf = next((folder / n for n in LABEL_FILES if (folder / n).exists()), None)
        if lf is None or not any(p.suffix.lower() in IMG_EXTS for p in folder.iterdir()):
            continue
        data = json.loads(lf.read_text(encoding="utf-8"))
        fields = data.get("fields", data)
        gt = {f.key: clean_value(fields.get(f.key), f) for f in schema.fields}
        records.append({"id": f"{src['name']}/{folder.name}", "source": src["name"], "folder": str(folder),
                        "gt": gt, "match": {"note": lf.name}})
    return records


LOADERS = {
    "table_folders": load_table_folders, "excel_folders": load_table_folders,
    "table_paths": load_table_paths,
    "jsonl": load_jsonl,
    "json_folders": load_json_folders, "reviewed": load_json_folders,
}


def register_source(name: str, fn) -> None:
    LOADERS[name] = fn


def load_sources(sources: list[dict], schema: Schema) -> tuple[list[dict], dict]:
    report: dict = {}
    records: list[dict] = []
    seen = set()
    for src in sources:
        kind = src.get("type", "table_folders")
        if kind not in LOADERS:
            raise ValueError(f"unknown source type '{kind}' (valid: {sorted(LOADERS)})")
        src.setdefault("name", kind)
        for r in LOADERS[kind](src, schema, report):
            if r["id"] in seen:
                raise ValueError(f"duplicate record id {r['id']}: give each source a unique name")
            seen.add(r["id"])
            records.append(r)
    return records, report
