from __future__ import annotations

import re
from typing import Any

from .schema import Field, Schema

_DATE_OK = re.compile(r"^\d{2}/\d{2}/\d{4}$")


def _as_number(v: Any) -> float | None:
    try:
        return float(str(v))
    except (TypeError, ValueError):
        return None


def field_issues(value: str | None, fld: Field) -> list[str]:
    if value is None:
        return []
    issues = []
    if fld.type in ("binary", "categorical") and fld.allowed:
        if value not in fld.allowed:
            issues.append(f"value not in {fld.allowed}")
    if fld.type == "numeric":
        n = _as_number(value)
        if n is None:
            issues.append("not a number")
        elif fld.range and not (fld.range[0] <= n <= fld.range[1]):
            issues.append(f"outside range {list(fld.range)}")
    if fld.type == "date" and not _DATE_OK.match(value):
        issues.append("unrecognised date format")
    if fld.pattern and not re.search(fld.pattern, value):
        issues.append(f"does not match pattern {fld.pattern}")
    return issues


def check_record(fields: dict[str, str | None], schema: Schema) -> list[dict]:
    flags = []
    for f in schema.fields:
        for issue in field_issues(fields.get(f.key), f):
            flags.append({"field": f.key, "issue": issue, "value": fields.get(f.key)})
    for chk in schema.checks:
        if chk.get("kind") == "sum":
            terms = [_as_number(fields.get(t)) for t in chk["terms"]]
            target = _as_number(fields.get(chk["target"]))
            if target is not None and all(t is not None for t in terms) and abs(sum(terms) - target) > 1e-6:
                flags.append({"field": chk["target"], "issue": f"{chk['name']}: items sum to {sum(terms):g}",
                              "value": fields.get(chk["target"])})
    return flags


def apply_conditional_nulls(fields: dict[str, str | None], schema: Schema) -> dict[str, str | None]:
    out = dict(fields)
    for rule in schema.conditional_nulls:
        cond = rule["when"]
        v = fields.get(cond["field"])
        if v is None:
            continue
        hit = False
        if "in" in cond:
            hit = str(v).casefold() in {str(x).casefold() for x in cond["in"]}
        elif "lt" in cond:
            n = _as_number(v)
            hit = n is not None and n < float(cond["lt"])
        elif "ge" in cond:
            n = _as_number(v)
            hit = n is not None and n >= float(cond["ge"])
        if hit:
            for k in rule["fields"]:
                out[k] = None
    return out
