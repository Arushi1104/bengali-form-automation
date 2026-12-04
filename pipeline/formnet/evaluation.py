from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from .normalize import canonical
from .schema import Schema


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _safe_div(a, b):
    return a / b if b else None


def field_rows(records: list[dict], results: list, schema: Schema) -> list[dict]:
    by_id = {r.id: r for r in results}
    rows = []
    for rec in records:
        res = by_id.get(rec["id"])
        for f in schema.fields:
            gt = canonical(rec["gt"].get(f.key), f)
            pred = canonical(res.fields.get(f.key), f) if res else None
            rows.append({
                "form": rec["id"], "page": f.page, "field": f.key, "type": f.type,
                "gt": rec["gt"].get(f.key), "pred": res.fields.get(f.key) if res else None,
                "match": gt == pred, "gt_null": gt is None, "pred_null": pred is None,
                "confidence": (res.confidence.get(f.key) if res else None),
                "edits": levenshtein(gt or "", pred or "") if gt is not None else None,
                "gt_len": len(gt) if gt is not None else 0,
            })
    return rows


def _core(rows: list[dict]) -> dict:
    n = len(rows)
    m = sum(r["match"] for r in rows)
    nn = [r for r in rows if not r["gt_null"]]
    nl = [r for r in rows if r["gt_null"]]
    null_hits = sum(r["match"] for r in nl)
    edits = sum(r["edits"] for r in nn)
    chars = sum(r["gt_len"] for r in nn)
    return {
        "n_fields": n,
        "field_accuracy": _safe_div(m, n),
        "field_accuracy_non_null": _safe_div(sum(r["match"] for r in nn), len(nn)),
        "n_non_null": len(nn),
        "null_credit_share": _safe_div(null_hits, m),
        "hallucination_rate": _safe_div(sum(not r["pred_null"] for r in nl), len(nl)),
        "miss_rate": _safe_div(sum(r["pred_null"] for r in nn), len(nn)),
        "cer_non_null": _safe_div(edits, chars),
    }


def _page_cer(rows: list[dict], schema: Schema) -> float | None:
    groups = defaultdict(lambda: ([], []))
    for r in rows:
        fld = schema.by_key[r["field"]]
        g, p = canonical(r["gt"], fld), canonical(r["pred"], fld)
        groups[(r["form"], r["page"])][0].append(g or "")
        groups[(r["form"], r["page"])][1].append(p or "")
    edits = chars = 0
    for gts, preds in groups.values():
        gt_s, pr_s = " ".join(x for x in gts if x), " ".join(x for x in preds if x)
        edits += levenshtein(gt_s, pr_s)
        chars += len(gt_s)
    return _safe_div(edits, chars)


def bootstrap_ci(rows: list[dict], metric: str, n_boot: int, seed: int = 0):
    forms = sorted({r["form"] for r in rows})
    if len(forms) < 2 or n_boot <= 0:
        return None
    by_form = defaultdict(list)
    for r in rows:
        by_form[r["form"]].append(r)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [r for f in (rng.choice(forms) for _ in forms) for r in by_form[f]]
        v = _core(sample)[metric]
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]


def evaluate(records: list[dict], results: list, schema: Schema, n_boot: int = 1000) -> dict:
    rows = field_rows(records, results, schema)
    summary = _core(rows)
    summary["cer_page_concat"] = _page_cer(rows, schema)
    by_form = defaultdict(list)
    for r in rows:
        by_form[r["form"]].append(r["match"])
    summary["n_forms"] = len(by_form)
    summary["form_accuracy"] = _safe_div(sum(all(v) for v in by_form.values()), len(by_form))
    statuses = [s for res in results for s in res.page_status.values()]
    summary["page_parse_rate"] = _safe_div(sum(s in ("ok", "repaired") for s in statuses), len(statuses))
    summary["ci95_field_accuracy"] = bootstrap_ci(rows, "field_accuracy", n_boot)
    summary["ci95_field_accuracy_non_null"] = bootstrap_ci(rows, "field_accuracy_non_null", n_boot)
    summary["by_type"] = {t: _core([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})}
    summary["by_page"] = {p: _core([r for r in rows if r["page"] == p]) for p in sorted({r["page"] for r in rows})}
    per_field = []
    for f in schema.fields:
        c = _core([r for r in rows if r["field"] == f.key])
        per_field.append({"field": f.key, "page": f.page, "type": f.type, **c})
    per_form = []
    for form, ms in by_form.items():
        frs = [r for r in rows if r["form"] == form]
        per_form.append({"form": form, "fields_correct": sum(ms), "fields": len(ms),
                         "accuracy": sum(ms) / len(ms), **{k: v for k, v in _core(frs).items()
                                                            if k in ("field_accuracy_non_null", "cer_non_null")}})
    return {"summary": summary, "per_field": per_field, "per_form": per_form, "rows": rows}


def _fmt(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def write_report(ev: dict, out_dir: str | Path, title: str = "Evaluation") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(ev["summary"], indent=2), encoding="utf-8")
    for name in ("per_field", "per_form", "rows"):
        data = ev[name]
        if not data:
            continue
        fname = {"rows": "field_predictions.csv"}.get(name, f"{name}.csv")
        with open(out / fname, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    s = ev["summary"]
    ci = s.get("ci95_field_accuracy_non_null")
    lines = [
        f"# {title}", "",
        f"Forms: {s['n_forms']}   Fields scored: {s['n_fields']} ({s['n_non_null']} non-blank in ground truth)", "",
        "| Metric | Value |", "|---|---|",
        f"| Field accuracy (all fields) | {_fmt(s['field_accuracy'])} |",
        f"| **Field accuracy, non-blank only (genuine extraction)** | **{_fmt(s['field_accuracy_non_null'])}**"
        + (f" (95% CI {_fmt(ci[0])}–{_fmt(ci[1])})" if ci else "") + " |",
        f"| Share of correct answers that are just blank=blank | {_fmt(s['null_credit_share'])} |",
        f"| Hallucination rate (value where GT is blank) | {_fmt(s['hallucination_rate'])} |",
        f"| Miss rate (blank where GT has a value) | {_fmt(s['miss_rate'])} |",
        f"| CER, non-blank fields | {s['cer_non_null']:.4f} |" if s["cer_non_null"] is not None else "| CER | — |",
        f"| CER, page text concatenated | {s['cer_page_concat']:.4f} |" if s["cer_page_concat"] is not None
        else "| CER (page) | — |",
        f"| Form accuracy (every field right) | {_fmt(s['form_accuracy'])} |",
        f"| Page output parse rate | {_fmt(s['page_parse_rate'])} |", "",
        "## By field type", "", "| Type | Accuracy | Non-blank accuracy | n non-blank |", "|---|---|---|---|",
    ]
    for t, c in s["by_type"].items():
        lines.append(f"| {t} | {_fmt(c['field_accuracy'])} | {_fmt(c['field_accuracy_non_null'])} | {c['n_non_null']} |")
    lines += ["", "## Weakest fields (non-blank accuracy)", "", "| Field | Page | Type | Non-blank acc. | n |",
              "|---|---|---|---|---|"]
    weak = sorted((r for r in ev["per_field"] if r["n_non_null"]), key=lambda r: r["field_accuracy_non_null"])[:15]
    for r in weak:
        lines.append(f"| {r['field']} | {r['page']} | {r['type']} | {_fmt(r['field_accuracy_non_null'])} | {r['n_non_null']} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar(a_rows: list[dict], b_rows: list[dict]) -> dict:
    def key(r):
        return (r["form"], r["field"])

    def as_bool(v):
        return v if isinstance(v, bool) else str(v).strip().lower() == "true"

    a = {key(r): as_bool(r["match"]) for r in a_rows}
    b = {key(r): as_bool(r["match"]) for r in b_rows}
    common = sorted(set(a) & set(b))
    b_only = sum(1 for k in common if a[k] and not b[k])
    c_only = sum(1 for k in common if b[k] and not a[k])
    out = {"pairs": len(common), "a_right_b_wrong": b_only, "b_right_a_wrong": c_only,
           "acc_a": _safe_div(sum(a[k] for k in common), len(common)),
           "acc_b": _safe_div(sum(b[k] for k in common), len(common)),
           "p_value": _binom_two_sided(min(b_only, c_only), b_only + c_only)}
    per_field = []
    for fld in sorted({k[1] for k in common}):
        ks = [k for k in common if k[1] == fld]
        bo = sum(1 for k in ks if a[k] and not b[k])
        co = sum(1 for k in ks if b[k] and not a[k])
        per_field.append({"field": fld, "n": len(ks), "acc_a": sum(a[k] for k in ks) / len(ks),
                          "acc_b": sum(b[k] for k in ks) / len(ks), "a_only": bo, "b_only": co,
                          "p_value": _binom_two_sided(min(bo, co), bo + co)})
    out["per_field"] = per_field
    return out
