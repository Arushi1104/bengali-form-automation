from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PKG_ROOT = Path(__file__).resolve().parent.parent


def deep_merge(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (other or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_path(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def get_path(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def load_config(paths: list[str | Path], overrides: list[str] | None = None) -> dict:
    cfg: dict = {}
    for p in paths:
        if p is None:
            continue
        with open(p, encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must look like key.sub=value, got '{ov}'")
        k, v = ov.split("=", 1)
        set_path(cfg, k.strip(), yaml.safe_load(v))
    return cfg


def resolve_path(p: str | Path | None, base: Path | None = None) -> Path | None:
    if p is None:
        return None
    p = Path(p).expanduser()
    if p.is_absolute() or p.exists():
        return p
    cand = (base or PKG_ROOT) / p
    return cand if cand.exists() else p


def work_dir(cfg: dict) -> Path:
    d = Path(get_path(cfg, "project.work_dir", "runs/cbac")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d
