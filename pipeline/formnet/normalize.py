from __future__ import annotations

import datetime as _dt
import math
import re
import unicodedata
from typing import Any

from .schema import Field

NULLISH = {"", "none", "null", "nan", "nat", "na", "n/a", "n.a.", "-", "--", "nil", "__null__"}
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_NUM_WITH_UNIT = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:yrs?|years?|y|cm|kg|mm)?\.?\s*$", re.I)
_DATE_PATTERNS = [
    re.compile(r"^\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{2,4})\s*$"),
    re.compile(r"^\s*(\d{4})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})"),
]


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _fmt_number(x: float) -> str:
    if math.isfinite(x) and float(x).is_integer():
        return str(int(x))
    return f"{x:g}"


def is_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in NULLISH:
        return True
    return False


def _clean_date(value: Any) -> str:
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.strftime("%d/%m/%Y")
    s = _collapse(str(value))
    m = _DATE_PATTERNS[0].match(s)
    if m:
        d, mo, y = (int(g) for g in m.groups())
        if y < 100:
            y += 2000
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return f"{d:02d}/{mo:02d}/{y:04d}"
    m = _DATE_PATTERNS[1].match(s)
    if m:
        y, mo, d = (int(g) for g in m.groups())
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return f"{d:02d}/{mo:02d}/{y:04d}"
    return s


def clean_value(value: Any, fld: Field | None = None) -> str | None:
    if is_null(value):
        return None
    ftype = fld.type if fld else "free_text"

    if ftype == "date":
        return _clean_date(value)

    if isinstance(value, bool):
        value = "yes" if value else "no"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        s = _fmt_number(float(value))
    elif isinstance(value, (_dt.datetime, _dt.date)):
        s = value.strftime("%d/%m/%Y")
    else:
        s = unicodedata.normalize("NFKC", str(value))
        s = _CONTROL.sub("", s)
        s = _collapse(s)
        if re.fullmatch(r"-?\d+\.0+", s):
            s = s.split(".")[0]
    if not s or s.lower() in NULLISH:
        return None

    if fld is not None and fld.aliases:
        alias = fld.aliases.get(s.lower().rstrip("."))
        if alias is not None:
            return None if alias == "__null__" else alias

    if ftype == "binary":
        return s
    if ftype == "numeric":
        m = _NUM_WITH_UNIT.match(s)
        return _fmt_number(float(m.group(1))) if m else s
    if ftype == "identifier":
        compact = re.sub(r"[\s\-]", "", s)
        if re.fullmatch(r"\d+(\.\d+)?[eE]\+?\d+", compact):
            compact = str(int(float(compact)))
        return compact
    if ftype == "categorical" and fld is not None and fld.allowed:
        for a in fld.allowed:
            if a.lower() == s.lower():
                return a
    return s


def canonical(value: Any, fld: Field | None = None) -> str | None:
    v = clean_value(value, fld)
    if v is None:
        return None
    v = v.casefold()
    if fld is None or fld.type == "free_text":
        v = re.sub(r"[\s]*[,.;:]+$", "", v)
        v = re.sub(r"\s*([,/])\s*", r"\1 ", v).strip()
        v = _collapse(v)
    return v or None


def values_match(gt: Any, pred: Any, fld: Field | None = None) -> bool:
    return canonical(gt, fld) == canonical(pred, fld)
