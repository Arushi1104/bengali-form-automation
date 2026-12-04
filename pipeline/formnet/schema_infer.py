from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path

from .data.table import normalize_header, read_table
from .normalize import is_null

BINARY_WORDS = {"yes", "no", "y", "n", "hya", "haan", "ha", "nai", "true", "false", "✓", "x"}
_DATE = re.compile(r"^\s*(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}-\d{2}-\d{2}.*)\s*$")


def slugify(h: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(h).strip().lower()).strip("_")
    s = re.sub(r"_+", "_", s)[:48].strip("_") or "field"
    return f"f_{s}" if s[0].isdigit() else s


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def infer_type(values: list, max_categories: int = 8) -> tuple[str, dict]:
    vals = [v for v in values if not is_null(v)]
    if not vals:
        return "free_text", {}
    low = {str(v).strip().lower() for v in vals}
    if low <= BINARY_WORDS and low - {"x", "✓"}:
        return "binary", {}
    if all(isinstance(v, (_dt.date, _dt.datetime)) or _DATE.match(str(v)) for v in vals):
        return "date", {}
    nums = [_num(v) for v in vals]
    if all(n is not None for n in nums):
        if any(abs(n) >= 1e7 and float(n).is_integer() for n in nums):
            return "identifier", {}
        return "numeric", {}
    uniq = sorted({re.sub(r"\s+", " ", str(v)).strip() for v in vals})
    if len(uniq) <= max_categories and len(vals) >= 2 * len(uniq) and all(len(u) <= 24 for u in uniq):
        return "categorical", {"allowed": uniq}
    return "free_text", {}


def infer_schema(table: str | Path, sheet: str | None = None, header_row: int = 1, pages: int = 1,
                 page_starts: list[str] | None = None, skip: list[str] | None = None, name: str | None = None,
                 document: str = "form", max_categories: int = 8) -> tuple[dict, list[str]]:
    headers, rows = read_table(table, sheet, header_row)
    skip_n = {normalize_header(s) for s in (skip or [])}
    starts = [normalize_header(s) for s in (page_starts or [])]
    cols = [(i, h) for i, h in enumerate(headers) if h is not None and str(h).strip()
            and normalize_header(h) not in skip_n]
    notes = []
    page_of = {}
    if starts:
        found = {s for s in starts if s in {normalize_header(h) for _, h in cols}}
        for s in set(starts) - found:
            notes.append(f"page start column not found: {s!r}")
        page = 1
        for i, h in cols:
            if normalize_header(h) in found and page_of:
                page += 1
            page_of[i] = page
        pages = max(page_of.values(), default=1)
    else:
        per = max(1, -(-len(cols) // max(1, pages)))
        for n, (i, _) in enumerate(cols):
            page_of[i] = min(pages, n // per + 1)
        if pages > 1:
            notes.append("columns were split evenly across pages: edit 'page' or use --page-starts")
    seen: dict[str, int] = {}
    occ: dict[str, int] = {}
    fields = []
    for i, h in cols:
        key = slugify(h)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key}_{seen[key]}"
        nh = normalize_header(h)
        occ[nh] = occ.get(nh, 0) + 1
        ftype, extra = infer_type([r[i] if i < len(r) else None for r in rows], max_categories)
        f = {"key": key, "page": page_of[i], "type": ftype, "columns": [" ".join(str(h).split())]}
        if occ[nh] > 1:
            f["occurrence"] = occ[nh]
        f.update(extra)
        fields.append(f)
    schema = {"name": name or slugify(Path(table).stem), "document": document, "instructions": "",
              "num_pages": pages, "fields": fields, "checks": [], "conditional_nulls": []}
    return schema, notes


def write_schema_yaml(schema: dict, path: str | Path) -> None:
    def flow(d):
        return "{" + ", ".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in d.items()) + "}"
    lines = [f"name: {json.dumps(schema['name'])}", f"document: {json.dumps(schema.get('document', 'form'))}",
             f"instructions: {json.dumps(schema.get('instructions', ''), ensure_ascii=False)}",
             f"num_pages: {schema['num_pages']}", "", "fields:"]
    lines += [f"  - {flow(f)}" for f in schema["fields"]]
    lines += ["", "checks: []", "conditional_nulls: []", ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
