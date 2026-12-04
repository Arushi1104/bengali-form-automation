from __future__ import annotations

import datetime as _dt
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from ..schema import Schema

META_FILE = "formnet_checkpoint.json"
LEGACY_META_FILES = ("cbac_checkpoint.json",)


def apply_freeze(model, patterns: list[str] | None) -> int:
    if not patterns:
        return 0
    n = 0
    for name, p in model.named_parameters():
        if any(pat in name for pat in patterns):
            p.requires_grad = False
            n += p.numel()
    return n


@dataclass
class PagePrediction:
    page: int
    raw_text: str
    fields: dict[str, str | None]
    parse_status: str
    confidence: dict[str, float] = field(default_factory=dict)


def pick_device(pref: str | None = None) -> torch.device:
    if pref and pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_dtype(device: torch.device, pref: str = "auto") -> torch.dtype:
    if pref == "fp32" or device.type == "cpu":
        return torch.float32
    if pref == "bf16":
        return torch.bfloat16
    if pref == "fp16":
        return torch.float16
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if device.type == "cuda" else torch.float32


class Backend(ABC):

    name = "base"

    def __init__(self, model_cfg: dict, schema: Schema, device: str | None = None):
        self.mcfg = model_cfg
        self.schema = schema
        self.device = pick_device(device or model_cfg.get("device"))
        self.model: Any = None
        self.processor: Any = None
        self.extra_meta: dict = {}

    @abstractmethod
    def load(self, checkpoint: str | None = None, for_training: bool = False) -> None:
        ...

    @abstractmethod
    def save_weights(self, out_dir: Path) -> None: ...

    def save(self, out_dir: str | Path, metrics: dict | None = None) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.save_weights(out_dir)
        meta = {
            "backend": self.name,
            "model": self.mcfg,
            "schema": self.schema.to_dict(),
            "schema_fingerprint": self.schema.fingerprint(),
            "saved_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "metrics": metrics or {},
            **self.extra_meta,
        }
        (out_dir / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_dir

    @abstractmethod
    def encode_train(self, image: Image.Image, page: int, target: dict[str, str | None]) -> dict:
        ...

    @abstractmethod
    def collate(self, items: list[dict]) -> dict: ...

    @abstractmethod
    def loss(self, batch: dict) -> torch.Tensor: ...

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def preflight(self, samples: list[tuple[Image.Image | None, int, dict]]) -> dict:
        return {}

    @abstractmethod
    def predict_pages(self, images: list[Image.Image], pages: list[int]) -> list[PagePrediction]:
        ...

    def train_mode(self, on: bool) -> None:
        self.model.train(on)
