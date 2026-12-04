from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_TYPES = {"binary", "numeric", "identifier", "date", "categorical", "free_text"}

DEFAULT_TYPES: dict[str, dict] = {
    "binary": {
        "allowed": ["Yes", "No"],
        "aliases": {"y": "Yes", "yes": "Yes", "hya": "Yes", "ha": "Yes", "haan": "Yes", "1": "Yes", "true": "Yes",
                    "✓": "Yes", "n": "No", "no": "No", "0": "No", "false": "No", "nai": "No", "na": "__null__"},
    },
    "numeric": {}, "identifier": {}, "date": {}, "categorical": {}, "free_text": {},
}


@dataclass
class Field:
    key: str
    page: int
    type: str
    excel: list[str]
    occurrence: int = 1
    desc: str = ""
    range: tuple[float, float] | None = None
    allowed: list[str] | None = None
    aliases: dict[str, str] = field(default_factory=dict)
    pattern: str | None = None

    @property
    def open_tag(self) -> str:
        return f"<{self.key}>"

    @property
    def close_tag(self) -> str:
        return f"</{self.key}>"


@dataclass
class Schema:
    name: str
    num_pages: int
    fields: list[Field]
    checks: list[dict]
    conditional_nulls: list[dict]
    document: str = "form"
    instructions: str = ""
    types: dict = field(default_factory=dict)
    source_path: str = ""

    def __post_init__(self):
        self.by_key = {f.key: f for f in self.fields}
        if len(self.by_key) != len(self.fields):
            dupes = sorted({f.key for f in self.fields if sum(g.key == f.key for g in self.fields) > 1})
            raise ValueError(f"Duplicate field keys in schema: {dupes}")
        bad = [f.key for f in self.fields if not f.key.replace("_", "").isalnum()]
        if bad:
            raise ValueError(f"Field keys must be letters, digits and underscores only: {bad}")

    @property
    def keys(self) -> list[str]:
        return [f.key for f in self.fields]

    def page_fields(self, page: int) -> list[Field]:
        return [f for f in self.fields if f.page == page]

    def page_keys(self, page: int) -> list[str]:
        return [f.key for f in self.page_fields(page)]

    @property
    def pages(self) -> list[int]:
        return list(range(1, self.num_pages + 1))

    def fingerprint(self) -> str:
        payload = json.dumps([(f.key, f.page, f.type) for f in self.fields])
        return hashlib.sha1(payload.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        out = {"name": self.name, "document": self.document, "instructions": self.instructions,
               "num_pages": self.num_pages}
        if self.types:
            out["types"] = self.types
        out["fields"] = []
        for f in self.fields:
            d = {k: v for k, v in f.__dict__.items() if v not in (None, {}, [], "")}
            d["range"] = list(f.range) if f.range else None
            out["fields"].append({k: v for k, v in d.items() if v is not None})
        out["checks"] = self.checks
        out["conditional_nulls"] = self.conditional_nulls
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True, width=140),
                              encoding="utf-8")


def load_schema(path: str | Path) -> Schema:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return schema_from_dict(raw, source_path=str(path))


def _akey(k) -> str:
    return ("yes" if k else "no") if isinstance(k, bool) else str(k).lower()


def schema_from_dict(raw: dict[str, Any], source_path: str = "") -> Schema:
    types = copy.deepcopy(DEFAULT_TYPES)
    for t, spec in (raw.get("types") or {}).items():
        types.setdefault(t, {}).update(spec or {})
    pages_seen = [int(f.get("page", 1)) for f in raw["fields"]]
    num_pages = int(raw.get("num_pages") or max(pages_seen or [1]))
    fields: list[Field] = []
    for i, f in enumerate(raw["fields"]):
        ftype = f.get("type", "free_text")
        if ftype not in VALID_TYPES:
            raise ValueError(f"Field #{i} '{f.get('key')}': unknown type '{ftype}' (valid: {sorted(VALID_TYPES)})")
        page = int(f.get("page", 1))
        if not 1 <= page <= num_pages:
            raise ValueError(f"Field '{f['key']}': page {page} outside 1..{num_pages}")
        defaults = types.get(ftype, {}) or {}
        cols = f.get("columns", f.get("column", f.get("excel", [])))
        if isinstance(cols, str):
            cols = [cols]
        cols = list(cols) or [f["key"]]
        aliases = {_akey(k): v for k, v in (defaults.get("aliases") or {}).items()}
        aliases.update({_akey(k): v for k, v in (f.get("aliases") or {}).items()})
        rng = f.get("range")
        fields.append(Field(
            key=f["key"], page=page, type=ftype, excel=cols, occurrence=int(f.get("occurrence", 1)),
            desc=f.get("desc", ""), range=tuple(rng) if rng else None,
            allowed=f.get("allowed", defaults.get("allowed")), aliases=aliases, pattern=f.get("pattern"),
        ))
    return Schema(
        name=raw.get("name", "schema"), num_pages=num_pages, fields=fields,
        checks=raw.get("checks", []) or [], conditional_nulls=raw.get("conditional_nulls", []) or [],
        document=raw.get("document", "form"), instructions=raw.get("instructions", ""),
        types=raw.get("types") or {}, source_path=source_path,
    )
