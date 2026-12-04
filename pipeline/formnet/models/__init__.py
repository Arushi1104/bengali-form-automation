from __future__ import annotations

import json
from pathlib import Path

from ..config import deep_merge
from ..schema import Schema, schema_from_dict
from .base import LEGACY_META_FILES, META_FILE, Backend
from .seq2seq import Seq2SeqBackend
from .vlm import VLMBackend

BACKENDS: dict[str, type[Backend]] = {"seq2seq": Seq2SeqBackend, "vlm": VLMBackend}
RUNTIME_KEYS = ("decoding", "device")


def register_backend(name: str, cls: type[Backend]) -> None:
    BACKENDS[name] = cls


def read_checkpoint_meta(checkpoint: str | Path) -> dict:
    for name in (META_FILE, *LEGACY_META_FILES):
        path = Path(checkpoint) / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"{Path(checkpoint) / META_FILE} missing: not a checkpoint written by formnet")


def is_checkpoint(path: str | Path) -> bool:
    return any((Path(path) / n).exists() for n in (META_FILE, *LEGACY_META_FILES))


def load_backend(model_cfg: dict, schema: Schema | None, checkpoint: str | Path | None = None,
                 for_training: bool = False, init_from: str | Path | None = None, log=print) -> Backend:
    if init_from:
        meta = read_checkpoint_meta(init_from)
        if schema is None:
            schema = schema_from_dict(meta["schema"])
        keep = {k: v for k, v in (model_cfg or {}).items() if k not in ("backend", "pretrained", "hf_class")}
        mcfg = deep_merge(meta["model"], keep)
        if model_cfg.get("backend") and model_cfg["backend"] != meta["backend"]:
            raise ValueError(f"init_from checkpoint is a '{meta['backend']}' model, config says '{model_cfg['backend']}'")
        backend = BACKENDS[meta["backend"]](mcfg, schema)
        backend.load(str(init_from), for_training=for_training)
        log(f"Initialised from {init_from} (base {mcfg.get('pretrained')})")
        return backend
    if checkpoint:
        meta = read_checkpoint_meta(checkpoint)
        ck_schema = schema_from_dict(meta["schema"])
        if schema is not None and schema.fingerprint() != ck_schema.fingerprint():
            log("NOTE: config schema differs from the checkpoint's; using the checkpoint's schema "
                "(the model can only emit the fields it was trained on).")
        runtime = {k: model_cfg[k] for k in RUNTIME_KEYS if k in (model_cfg or {})}
        mcfg = deep_merge(meta["model"], runtime)
        backend = BACKENDS[meta["backend"]](mcfg, ck_schema)
        backend.extra_meta = {k: meta[k] for k in ("max_target_tokens_seen",) if k in meta}
        backend.load(str(checkpoint), for_training=for_training)
        return backend
    if schema is None:
        raise ValueError("a schema is required when loading a base (not fine-tuned) model")
    name = model_cfg.get("backend")
    if name not in BACKENDS:
        raise ValueError(f"unknown model.backend '{name}' (registered: {list(BACKENDS)})")
    backend = BACKENDS[name](model_cfg, schema)
    backend.load(None, for_training=for_training)
    return backend
