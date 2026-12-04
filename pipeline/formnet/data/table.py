from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import csv

from ..normalize import clean_value
from ..schema import Schema


def normalize_header(h: Any) -> str:
    s = unicodedata.normalize("NFKC", "" if h is None else str(h))
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = re.sub(r"\s*([/\-:?(),.])\s*", r"\1", s)
    return s


@dataclass
class ColumnMatch:
    field: str
    column_index: int | None
    header: str | None
    method: str
    score: float = 1.0


def _read_rows(path: Path, sheet: str | None) -> list[list[Any]]:
    ext = path.suffix.lower()
    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            ws = wb[sheet] if sheet else wb.active
            return [list(r) for r in ws.iter_rows(values_only=True)]
        finally:
            wb.close()
    if ext in (".csv", ".tsv", ".txt"):
        raw = path.read_text(encoding="utf-8-sig")
        try:
            dialect = csv.Sniffer().sniff(raw[:4096], delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel_tab if ext == ".tsv" else csv.excel
        return [[c if c != "" else None for c in r] for r in csv.reader(raw.splitlines(), dialect)]
    if ext in (".xls", ".ods"):
        import pandas as pd
        df = pd.read_excel(path, sheet_name=sheet or 0, header=None, dtype=object)
        return [[None if (isinstance(v, float) and v != v) else v for v in r] for r in df.values.tolist()]
    raise ValueError(f"unsupported table format '{ext}' (xlsx, xlsm, xls, ods, csv, tsv)")


def read_table(path: str | Path, sheet: str | None = None, header_row: int = 1):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"table not found: {path}")
    rows = _read_rows(path, sheet)
    if len(rows) < header_row:
        raise ValueError(f"{path}: sheet has fewer rows than header_row={header_row}")
    headers = list(rows[header_row - 1])
    data = [list(r) for r in rows[header_row:]]
    return headers, data


def match_columns(headers: list[Any], schema: Schema, fuzzy_cutoff: float = 0.9) -> list[list[ColumnMatch]]:
    norm = [normalize_header(h) for h in headers]
    out: list[list[ColumnMatch]] = []
    for f in schema.fields:
        cands: list[ColumnMatch] = []
        for alias in f.excel:
            target = normalize_header(alias)
            idxs = [i for i, h in enumerate(norm) if h == target]
            if len(idxs) >= f.occurrence:
                i = idxs[f.occurrence - 1]
                cands.append(ColumnMatch(f.key, i, str(headers[i]), "exact"))
                continue
            scored = sorted(
                ((difflib.SequenceMatcher(None, target, h).ratio(), i) for i, h in enumerate(norm) if h),
                reverse=True,
            )
            scored = [(s, i) for s, i in scored if s >= fuzzy_cutoff]
            if len(scored) >= f.occurrence:
                s, i = sorted(scored[: f.occurrence], key=lambda t: t[1])[f.occurrence - 1]
                cands.append(ColumnMatch(f.key, i, str(headers[i]), "fuzzy", round(s, 3)))
        if not cands:
            cands.append(ColumnMatch(f.key, None, None, "missing", 0.0))
        out.append(cands)
    return out


def load_ground_truth(path: str | Path, schema: Schema, sheet: str | None = None,
                      header_row: int = 1, fuzzy_cutoff: float = 0.9, return_headers: bool = False):
    headers, data = read_table(path, sheet, header_row)
    matches = match_columns(headers, schema, fuzzy_cutoff)
    used = {c.column_index for cands in matches for c in cands if c.column_index is not None}

    rows = []
    for offset, r in enumerate(data):
        if all(v is None or (isinstance(v, str) and not v.strip()) for v in r):
            continue
        gt = {}
        for f, cands in zip(schema.fields, matches):
            val = None
            for c in cands:
                if c.column_index is None or c.column_index >= len(r):
                    continue
                val = clean_value(r[c.column_index], f)
                if val is not None:
                    break
            gt[f.key] = val
        rows.append({"row_number": header_row + 1 + offset, "gt": gt, "cells": r})

    report = [c for cands in matches for c in cands]
    unused = [(i, str(h)) for i, h in enumerate(headers) if i not in used and h is not None]
    if return_headers:
        return rows, report, unused, headers
    return rows, report, unused
