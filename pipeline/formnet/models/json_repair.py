from __future__ import annotations

import json
import re

_FENCE = re.compile(r"```(?:json)?", re.I)
_PAIR = re.compile(r'"([A-Za-z0-9_]+)"\s*:\s*("(?:[^"\\]|\\.)*"|null|None|true|false|-?\d+(?:\.\d+)?)')


def _try(s: str):
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def _close_truncated(s: str) -> str:
    in_str, esc, last_ok = False, False, -1
    depth = 0
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                last_ok = i
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            last_ok = i
        elif ch in ",":
            last_ok = i - 1
        elif ch.isalnum():
            last_ok = i
    s = s[: last_ok + 1].rstrip().rstrip(",:")
    s = re.sub(r',\s*"[^"]*"\s*$', "", s)
    opens = s.count("{") - s.count("}")
    return s + "}" * max(opens, 0)


def parse_json_object(text: str) -> tuple[dict, str]:
    if not text:
        return {}, "failed"
    s = _FENCE.sub("", text).strip()
    start = s.find("{")
    if start == -1:
        return {}, "failed"
    s = s[start:]
    depth, in_str, esc, end = 0, False, False, None
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    cand = s[:end] if end else s
    obj = _try(cand)
    if obj is not None:
        return obj, "ok"
    fixed = re.sub(r",\s*([}\]])", r"\1", cand)
    fixed = re.sub(r"\bNone\b", "null", fixed)
    fixed = re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", fixed))
    if "'" in fixed and '"' not in fixed:
        fixed = fixed.replace("'", '"')
    obj = _try(fixed)
    if obj is not None:
        return obj, "repaired"
    if end is None:
        obj = _try(_close_truncated(fixed))
        if obj is not None:
            return obj, "repaired"
    pairs = {}
    for k, v in _PAIR.findall(cand):
        if v in ("null", "None"):
            pairs[k] = None
        elif v.startswith('"'):
            try:
                pairs[k] = json.loads(v)
            except json.JSONDecodeError:
                pairs[k] = v.strip('"')
        else:
            pairs[k] = v
    return (pairs, "partial") if pairs else ({}, "failed")
