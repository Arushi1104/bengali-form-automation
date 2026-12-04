from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from .data.images import find_page_files, load_image
from .models.base import Backend, PagePrediction
from .validate import apply_conditional_nulls, check_record


@dataclass
class FormResult:
    id: str
    fields: dict[str, str | None]
    confidence: dict[str, float]
    flags: list[dict]
    page_status: dict[int, str]
    raw: dict[int, str]
    seconds: float = 0.0
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = asdict(self)
        d["page_status"] = {str(k): v for k, v in self.page_status.items()}
        d["raw"] = {str(k): v for k, v in self.raw.items()}
        return d


class FormPredictor:
    def __init__(self, backend: Backend, inference_cfg: dict | None = None, preprocess: dict | None = None):
        self.backend = backend
        self.schema = backend.schema
        self.icfg = inference_cfg or {}
        self.pre = preprocess or {}

    def _load(self, img) -> Image.Image:
        if isinstance(img, Image.Image):
            if self.pre.get("exif_transpose", True):
                img = ImageOps.exif_transpose(img)
            return img.convert("RGB")
        return load_image(img, exif_transpose=self.pre.get("exif_transpose", True),
                          autocontrast=self.pre.get("autocontrast", False),
                          max_side=self.pre.get("max_side", 2048))

    def predict(self, forms: list[tuple[str, list]], log=None) -> list[FormResult]:
        jobs = [(fi, p, img) for fi, (_, pages) in enumerate(forms) for p, img in enumerate(pages, start=1)
                if p <= self.schema.num_pages]
        bs = max(1, int(self.icfg.get("batch_size", 3)))
        preds: dict[tuple[int, int], PagePrediction] = {}
        times: dict[int, float] = {}
        for start in range(0, len(jobs), bs):
            chunk = jobs[start:start + bs]
            t0 = time.time()
            images = [self._load(img) for _, _, img in chunk]
            out = self.backend.predict_pages(images, [p for _, p, _ in chunk])
            dt = (time.time() - t0) / len(chunk)
            for (fi, p, _), pr in zip(chunk, out):
                preds[(fi, p)] = pr
                times[fi] = times.get(fi, 0.0) + dt
            if log:
                log(f"  pages {start + len(chunk)}/{len(jobs)}")
        return [self._assemble(fid, fi, preds, times.get(fi, 0.0)) for fi, (fid, _) in enumerate(forms)]

    def _assemble(self, fid, fi, preds, seconds) -> FormResult:
        fields, conf, status, raw = {}, {}, {}, {}
        for p in self.schema.pages:
            pr = preds.get((fi, p))
            if pr is None:
                status[p] = "missing_page"
                fields.update({k: None for k in self.schema.page_keys(p)})
                continue
            fields.update(pr.fields)
            conf.update(pr.confidence)
            status[p], raw[p] = pr.parse_status, pr.raw_text
        fields = {k: fields.get(k) for k in self.schema.keys}
        if self.icfg.get("apply_conditional_nulls", False):
            fields = apply_conditional_nulls(fields, self.schema)
        flags = check_record(fields, self.schema)
        thr = float(self.icfg.get("low_confidence_threshold", 0.8))
        for k, c in conf.items():
            if c < thr:
                flags.append({"field": k, "issue": f"low confidence {c:.2f}", "value": fields.get(k)})
        for p, s in status.items():
            if s not in ("ok",):
                flags.append({"field": f"page_{p}", "issue": f"page output {s}", "value": None})
        return FormResult(fid, fields, conf, flags, status, raw, round(seconds, 2))


def forms_from_paths(inputs: list[str], n_pages: int) -> list[tuple[str, list]]:
    from .data.images import IMG_EXTS
    forms = []

    def add_dir(d: Path) -> bool:
        files = find_page_files(d)
        if not files:
            return False
        if n_pages == 1:
            forms.extend((f"{d.name}/{f.stem}", [f]) for f in files)
        else:
            forms.append((d.name, files[:n_pages]))
        return True

    for inp in inputs:
        p = Path(inp)
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            forms.append((p.stem, [p]))
        elif p.is_dir():
            if not add_dir(p):
                for sub in sorted(x for x in p.iterdir() if x.is_dir()):
                    add_dir(sub)
        else:
            raise FileNotFoundError(inp)
    return forms


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def write_outputs(results: list[FormResult], schema, out_dir: str | Path, model_info: dict | None = None) -> Path:
    out = Path(out_dir)
    (out / "json").mkdir(parents=True, exist_ok=True)
    for r in results:
        d = r.to_json()
        d["model"] = model_info or {}
        (out / "json" / f"{_safe(r.id)}.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = schema.keys
    rows = [{"form": r.id, **{k: r.fields.get(k) for k in keys}, "n_flags": len(r.flags)} for r in results]
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["form", *keys, "n_flags"])
        w.writeheader()
        w.writerows(rows)
    flag_rows = [{"form": r.id, **f} for r in results for f in r.flags]
    with open(out / "review_flags.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["form", "field", "issue", "value"])
        w.writeheader()
        w.writerows(flag_rows)
    try:
        import pandas as pd
        header = {f.key: (f.excel[0] if f.excel else f.key) for f in schema.fields}
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
        df = pd.DataFrame(rows).map(lambda v: ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v)
        with pd.ExcelWriter(out / "predictions.xlsx") as xw:
            df.to_excel(xw, sheet_name="by_key", index=False)
            df.rename(columns=header).to_excel(xw, sheet_name="excel_headers", index=False)
            pd.DataFrame(flag_rows or [{"form": None}]).to_excel(xw, sheet_name="review_flags", index=False)
    except Exception as e:
        print(f"(xlsx not written: {e})")
    return out
