from __future__ import annotations

import threading
from pathlib import Path

from .config import get_path, load_config
from .inference import FormPredictor, FormResult
from .models import load_backend, read_checkpoint_meta


class Extractor:
    def __init__(self, checkpoint: str | Path, config: dict | str | Path | None = None, device: str | None = None):
        cfg = load_config([config]) if isinstance(config, (str, Path)) else (config or {})
        mcfg = dict(cfg.get("model", {}) or {})
        if device:
            mcfg["device"] = device
        self.checkpoint = str(checkpoint)
        self.meta = read_checkpoint_meta(checkpoint)
        self.backend = load_backend(mcfg, None, checkpoint=checkpoint)
        self.predictor = FormPredictor(self.backend, cfg.get("inference", {}), get_path(cfg, "data.preprocess", {}))
        self._lock = threading.Lock()

    @property
    def schema(self):
        return self.backend.schema

    def extract(self, pages: list, form_id: str = "form") -> FormResult:
        return self.extract_many([(form_id, pages)])[0]

    def extract_many(self, forms: list[tuple[str, list]]) -> list[FormResult]:
        with self._lock:
            return self.predictor.predict(forms)
