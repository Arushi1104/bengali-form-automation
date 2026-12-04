from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data.images import augment, load_image
from .evaluation import evaluate
from .inference import FormPredictor
from .models.base import Backend


class PageDataset(Dataset):
    def __init__(self, records: list[dict], backend: Backend, train: bool, aug_strength: float = 0.0,
                 seed: int = 0, preprocess: dict | None = None):
        self.backend, self.train, self.aug = backend, train, aug_strength
        self.pre = preprocess or {}
        self.items = [(r, p) for r in records for p in backend.schema.pages]
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def sample(self, i):
        r, p = self.items[i]
        img = load_image(r["pages"][p - 1], exif_transpose=self.pre.get("exif_transpose", True),
                         autocontrast=self.pre.get("autocontrast", False))
        target = {k: r["gt"].get(k) for k in self.backend.schema.page_keys(p)}
        return img, p, target

    def __getitem__(self, i):
        img, p, target = self.sample(i)
        if self.train and self.aug > 0:
            info = torch.utils.data.get_worker_info()
            rng = random.Random(info.seed + i) if info is not None else self.rng
            img = augment(img, rng, self.aug)
        return self.backend.encode_train(img, p, target)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_optimizer(params, tcfg):
    lr, wd = float(tcfg.get("lr", 2e-5)), float(tcfg.get("weight_decay", 0.01))
    if tcfg.get("optimizer", "adamw") == "adamw_8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=wd)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def validate(backend: Backend, val_records: list[dict], inference_cfg: dict, preprocess: dict,
             max_forms: int | None = None) -> dict:
    recs = val_records[:max_forms] if max_forms else val_records
    pred = FormPredictor(backend, inference_cfg, preprocess)
    results = pred.predict([(r["id"], r["pages"]) for r in recs])
    return evaluate(recs, results, backend.schema, n_boot=0)["summary"]


def train(backend: Backend, train_records: list[dict], val_records: list[dict], cfg: dict, run_dir: Path,
          resume_state: dict | None = None, log=print) -> dict:
    tcfg = cfg.get("training", {}) or {}
    icfg = cfg.get("inference", {}) or {}
    pre = (cfg.get("data", {}) or {}).get("preprocess", {}) or {}
    seed = int(tcfg.get("seed", 42))
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    ds = PageDataset(train_records, backend, train=True, aug_strength=float(tcfg.get("augment", 1.0)),
                     seed=seed, preprocess=pre)
    val_ds = PageDataset(val_records, backend, train=False, preprocess=pre)
    bs = int(tcfg.get("batch_size", 1))
    workers = int(tcfg.get("num_workers", 2))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=backend.collate, num_workers=workers,
                        generator=torch.Generator().manual_seed(seed), persistent_workers=False)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=backend.collate, num_workers=workers)

    accum = int(tcfg.get("grad_accum", 8))
    epochs = int(tcfg.get("epochs", 10))
    steps_per_epoch = max(1, math.ceil(len(loader) / accum))
    total = steps_per_epoch * epochs
    params = backend.trainable_parameters()
    n_train = sum(p.numel() for p in params)
    log(f"Training {backend.name} | {len(train_records)} forms ({len(ds)} pages) | trainable params "
        f"{n_train / 1e6:.2f}M | {epochs} epochs x {steps_per_epoch} optimizer steps")

    from transformers import get_scheduler
    opt = _make_optimizer(params, tcfg)
    sched = get_scheduler(tcfg.get("scheduler", "cosine"), opt,
                          num_warmup_steps=int(float(tcfg.get("warmup_ratio", 0.05)) * total),
                          num_training_steps=total)

    dev = backend.device
    amp_pref = tcfg.get("precision", "auto")
    amp_dtype = None
    if dev.type == "cuda" and amp_pref != "fp32":
        amp_dtype = (torch.bfloat16 if amp_pref == "bf16" or (amp_pref == "auto" and torch.cuda.is_bf16_supported())
                     else torch.float16)
    use_scaler = amp_dtype == torch.float16 and all(p.dtype == torch.float32 for p in params)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    metric = tcfg.get("selection_metric", "field_accuracy_non_null")
    if not val_records:
        log("NOTE: no validation forms; the best checkpoint is chosen on training loss (risk of overfitting).")
        metric = "train_loss"
    lower_better = metric in ("val_loss", "train_loss", "cer_non_null", "cer_page_concat")
    patience = int(tcfg.get("early_stopping_patience", 3))
    eval_every = int(tcfg.get("eval_every", 1))
    val_max = tcfg.get("val_max_forms")
    start_epoch, best, bad, history = 1, None, 0, []

    if resume_state:
        opt.load_state_dict(resume_state["optimizer"])
        sched.load_state_dict(resume_state["scheduler"])
        if scaler and resume_state.get("scaler"):
            scaler.load_state_dict(resume_state["scaler"])
        start_epoch = resume_state["epoch"] + 1
        best, bad, history = resume_state["best"], resume_state["bad"], resume_state["history"]
        log(f"Resumed after epoch {resume_state['epoch']} (best {metric} = {best})")

    for epoch in range(start_epoch, epochs + 1):
        backend.train_mode(True)
        t0, tot, nb = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader, start=1):
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = backend.loss(batch)
            if not torch.isfinite(loss):
                log(f"  WARNING: non-finite loss at batch {i}; skipped")
                opt.zero_grad(set_to_none=True)
                continue
            (scaler.scale(loss / accum) if scaler else loss / accum).backward()
            tot, nb = tot + loss.item(), nb + 1
            if i % accum == 0 or i == len(loader):
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, float(tcfg.get("max_grad_norm", 1.0)))
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        train_loss = tot / max(nb, 1)

        backend.train_mode(False)
        vl, vn = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    vl += backend.loss(batch).item()
                vn += 1
        row = {"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(vl / vn, 5) if vn else None,
               "lr": sched.get_last_lr()[0], "minutes": round((time.time() - t0) / 60, 2)}
        if val_records and (epoch % eval_every == 0 or epoch == epochs) and metric not in ("val_loss", "train_loss"):
            s = validate(backend, val_records, icfg, pre, val_max)
            row.update({k: s[k] for k in ("field_accuracy", "field_accuracy_non_null", "cer_non_null",
                                          "page_parse_rate", "hallucination_rate")})
        history.append(row)
        log("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

        score = row.get(metric)
        improved = False
        if score is not None:
            improved = best is None or (score < best if lower_better else score > best)
            if improved:
                best, bad = score, 0
                backend.save(run_dir / "best", metrics={**row, "selection_metric": metric})
                log(f"  -> new best {metric}={score:.4f}; saved {run_dir / 'best'}")
            else:
                bad += 1
        with open(run_dir / "history.csv", "w", newline="") as fh:
            keys = list(dict.fromkeys(k for h in history for k in h))
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(history)
        if tcfg.get("save_last", True):
            backend.save(run_dir / "last", metrics=row)
            torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict() if scaler else None, "epoch": epoch, "best": best,
                        "bad": bad, "history": history}, run_dir / "last" / "trainer_state.pt")
        if score is not None and not improved and bad >= patience:
            log(f"Early stopping: no {metric} improvement for {patience} evaluations.")
            break

    if not (run_dir / "best").exists():
        backend.save(run_dir / "best", metrics=history[-1] if history else {})
    summary = {"best_" + metric: best, "epochs_run": len(history), "history": history}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
