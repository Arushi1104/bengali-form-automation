from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import threading
import traceback
from pathlib import Path

import yaml
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone
from PIL import Image

from formnet.config import load_config, work_dir
from formnet.models import read_checkpoint_meta
from formnet.normalize import canonical, clean_value
from formnet.schema import schema_from_dict
from formnet.validate import check_record

from .models import Document, FieldValue, ModelVersion, Page, TrainingJob

_lock = threading.Lock()
_extractor = None
_extractor_key = None


def fcfg(key):
    return settings.FORMNET[key]


def formnet_config() -> dict:
    return load_config([fcfg("CONFIG")])


def active_model() -> ModelVersion | None:
    return ModelVersion.objects.filter(is_active=True).first()


def schema_of(mv: ModelVersion | None):
    return schema_from_dict(mv.schema) if mv and mv.schema else None


def get_extractor(mv: ModelVersion):
    global _extractor, _extractor_key
    from formnet.api import Extractor
    key = (mv.pk, mv.checkpoint_path)
    with _lock:
        if _extractor_key != key:
            _extractor = None
            _extractor = Extractor(mv.checkpoint_path, formnet_config(), device=fcfg("DEVICE"))
            _extractor_key = key
        return _extractor


def create_document(files: list, external_id: str = "", user=None) -> Document:
    mv = active_model()
    if mv is None:
        raise ValidationError("No active model. Register and activate a model first.")
    if len(files) != mv.num_pages:
        raise ValidationError(f"The active model reads {mv.num_pages} page(s); got {len(files)} image(s).")
    for f in files:
        try:
            Image.open(f).verify()
            f.seek(0)
        except Exception as e:
            raise ValidationError(f"{getattr(f, 'name', 'file')} is not a readable image ({e})")
    with transaction.atomic():
        doc = Document.objects.create(external_id=external_id or "", model_version=mv,
                                      uploaded_by=user if user and user.is_authenticated else None)
        for i, f in enumerate(files, start=1):
            Page.objects.create(document=doc, number=i, image=f)
    if fcfg("INLINE"):
        process_document(doc)
    return doc


def _open_page(page: Page) -> Image.Image:
    with page.image.open("rb") as fh:
        img = Image.open(fh)
        img.load()
    return img


def process_document(doc: Document) -> Document:
    mv = doc.model_version or active_model()
    Document.objects.filter(pk=doc.pk).update(status=Document.Status.PROCESSING)
    try:
        if mv is None:
            raise RuntimeError("no active model")
        ex = get_extractor(mv)
        pages = list(doc.pages.all())
        res = ex.extract([_open_page(p) for p in pages], form_id=str(doc.pk))
        flags_by_key: dict[str, list] = {}
        for fl in res.flags:
            flags_by_key.setdefault(fl["field"], []).append(fl["issue"])
        with transaction.atomic():
            doc.fields.all().delete()
            FieldValue.objects.bulk_create([
                FieldValue(document=doc, key=f.key, page=f.page, type=f.type, order=i,
                           predicted=res.fields.get(f.key), value=res.fields.get(f.key),
                           confidence=res.confidence.get(f.key), flags=flags_by_key.get(f.key, []))
                for i, f in enumerate(ex.schema.fields)])
            for p in pages:
                p.raw_output = res.raw.get(p.number, "")
                p.parse_status = res.page_status.get(p.number, "")
                p.save(update_fields=["raw_output", "parse_status"])
            doc.model_version = mv
            doc.status = Document.Status.EXTRACTED
            doc.n_flags = len(res.flags)
            doc.seconds = res.seconds
            doc.processed_at = timezone.now()
            doc.error = ""
            doc.save()
    except Exception:
        doc.status = Document.Status.FAILED
        doc.error = traceback.format_exc()[-4000:]
        doc.save(update_fields=["status", "error", "updated_at"])
    return doc


def requeue(doc: Document, use_active_model: bool = True) -> Document:
    if use_active_model and active_model():
        doc.model_version = active_model()
    doc.status = Document.Status.QUEUED
    doc.error = ""
    doc.save()
    if fcfg("INLINE"):
        process_document(doc)
    return doc


def claim_next_document() -> Document | None:
    for doc in Document.objects.filter(status=Document.Status.QUEUED).order_by("created_at")[:5]:
        if Document.objects.filter(pk=doc.pk, status=Document.Status.QUEUED).update(
                status=Document.Status.PROCESSING):
            return doc
    return None


def save_corrections(doc: Document, values: dict) -> int:
    if doc.status in (Document.Status.QUEUED, Document.Status.PROCESSING):
        raise ValidationError("Document is not extracted yet.")
    schema = schema_of(doc.model_version)
    existing = {f.key: f for f in doc.fields.all()}
    unknown = sorted(set(values) - set(existing))
    if unknown:
        raise ValidationError(f"Unknown field(s): {unknown}")
    changed = 0
    for key, raw in values.items():
        fv = existing[key]
        fld = schema.by_key.get(key) if schema else None
        new = clean_value(raw, fld) if raw not in (None, "") else None
        if new != fv.value:
            changed += 1
        fv.value = new
        fv.corrected = canonical(new, fld) != canonical(fv.predicted, fld)
    if schema:
        flags: dict[str, list] = {}
        for fl in check_record({k: f.value for k, f in existing.items()}, schema):
            flags.setdefault(fl["field"], []).append(fl["issue"])
        for k, f in existing.items():
            f.flags = flags.get(k, [])
        doc.n_flags = sum(len(v) for v in flags.values())
    FieldValue.objects.bulk_update(list(existing.values()), ["value", "corrected", "flags"])
    doc.save()
    return changed


def approve(doc: Document, user=None) -> Document:
    if doc.status not in (Document.Status.EXTRACTED, Document.Status.REVIEWED):
        raise ValidationError(f"Only extracted documents can be approved (status: {doc.status}).")
    doc.status = Document.Status.REVIEWED
    doc.reviewed_by = user if user and user.is_authenticated else None
    doc.reviewed_at = timezone.now()
    doc.save()
    return doc


def export_dataset(target: str | Path | None = None) -> tuple[Path, int]:
    root = Path(target or fcfg("DATASET_DIR"))
    root.mkdir(parents=True, exist_ok=True)
    docs = Document.objects.filter(status=Document.Status.REVIEWED).prefetch_related("pages", "fields")
    keep = set()
    for doc in docs:
        folder = root / f"doc_{doc.pk}"
        keep.add(folder.name)
        folder.mkdir(exist_ok=True)
        for p in doc.pages.all():
            dst = folder / f"page_{p.number}{Path(p.image.name).suffix.lower() or '.jpg'}"
            with p.image.open("rb") as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
        (folder / "ground_truth.json").write_text(json.dumps({
            "fields": doc.values(), "document_id": doc.pk, "external_id": doc.external_id,
            "schema": (doc.model_version.schema or {}).get("name") if doc.model_version else None,
            "reviewed_by": doc.reviewed_by.get_username() if doc.reviewed_by else None,
            "reviewed_at": doc.reviewed_at.isoformat() if doc.reviewed_at else None,
            "corrected_fields": [f.key for f in doc.fields.all() if f.corrected],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    for old in root.glob("doc_*"):
        if old.is_dir() and old.name not in keep:
            shutil.rmtree(old)
    return root, len(keep)


def documents_table(qs) -> tuple[list[str], list[list]]:
    qs = qs.prefetch_related("fields")
    mv = active_model()
    keys = [f["key"] for f in (mv.schema.get("fields", []) if mv else [])]
    extra = []
    rows = []
    for doc in qs:
        vals = doc.values()
        for k in vals:
            if k not in keys and k not in extra:
                extra.append(k)
        rows.append((doc, vals))
    headers = ["document_id", "external_id", "status", "created_at", "reviewed_at", *keys, *extra]
    out = [[d.pk, d.external_id, d.status, d.created_at.isoformat(),
            d.reviewed_at.isoformat() if d.reviewed_at else "", *[v.get(k) for k in keys + extra]] for d, v in rows]
    return headers, out


def table_to_csv(headers, rows) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    w.writerows(rows)
    return ("﻿" + buf.getvalue()).encode("utf-8")


def table_to_xlsx(headers, rows) -> bytes:
    import openpyxl
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "documents"
    ws.append(headers)
    for r in rows:
        ws.append([ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v for v in r])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def register_checkpoint(path: str | Path, name: str | None = None, activate: bool = False,
                        notes: str = "", metrics: dict | None = None) -> ModelVersion:
    path = Path(path).expanduser().resolve()
    try:
        meta = read_checkpoint_meta(path)
    except FileNotFoundError as e:
        raise ValidationError(str(e))
    mv, _ = ModelVersion.objects.update_or_create(checkpoint_path=str(path), defaults={
        "name": name or f"{meta['model'].get('name', meta['backend'])} {meta.get('saved_at', '')}".strip(),
        "backend": meta.get("backend", ""), "base_model": meta["model"].get("pretrained", ""),
        "schema": meta.get("schema", {}), "metrics": metrics or meta.get("metrics", {}), "notes": notes})
    if activate or not ModelVersion.objects.filter(is_active=True).exists():
        mv.activate()
    return mv


def model_config_choices() -> list[str]:
    d = Path(fcfg("MODEL_CONFIG_DIR"))
    return sorted(p.name for p in d.glob("*.yaml")) if d.is_dir() else []


def resolve_model_config(name: str) -> Path:
    if name not in model_config_choices():
        raise ValidationError(f"unknown model config '{name}' (available: {model_config_choices()})")
    return Path(fcfg("MODEL_CONFIG_DIR")) / name


def validate_overrides(overrides) -> list[str]:
    if overrides in (None, ""):
        return []
    if isinstance(overrides, str):
        overrides = [o.strip() for o in overrides.splitlines() if o.strip()]
    if not isinstance(overrides, list) or not all(isinstance(o, str) and "=" in o for o in overrides):
        raise ValidationError("overrides must be a list of 'key.sub=value' strings")
    for o in overrides:
        if o.split("=", 1)[0].strip().split(".")[0] in ("project", "data"):
            raise ValidationError(f"'{o}': data/project settings are fixed by the server config")
    return overrides


def start_training_job(job: TrainingJob) -> subprocess.Popen:
    job_dir = Path(fcfg("JOBS_DIR")) / f"job_{job.pk}"
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg = formnet_config()
    sources = cfg.setdefault("data", {}).setdefault("sources", [])
    if job.include_reviewed:
        root, _ = export_dataset()
        if not any(Path(s.get("root", "")).resolve() == root.resolve() for s in sources if s.get("root")):
            sources.append({"name": "server_reviewed", "type": "json_folders", "root": str(root)})
    run_name = job.run_name or f"job{job.pk}"
    cfg["run"] = {"name": run_name}
    cfg_path = job_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    cmd = [fcfg("PYTHON"), "-m", "formnet", "run", "-c", str(cfg_path), "-m", str(resolve_model_config(job.model_config)),
           "--fresh"]
    if job.init_from:
        cmd += ["--init-from", job.init_from.checkpoint_path]
    if not job.evaluate_test:
        cmd += ["--no-test"]
    for o in job.overrides or []:
        cmd += ["--set", o]
    log_path = job_dir / "train.log"
    log = open(log_path, "w", encoding="utf-8")
    log.write("$ " + " ".join(cmd) + "\n\n")
    log.flush()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(cmd, cwd=str(settings.REPO_ROOT), stdout=log, stderr=subprocess.STDOUT, env=env)
    proc._formnet_log = log
    job.status = TrainingJob.Status.RUNNING
    job.run_name = run_name
    job.pid = proc.pid
    job.started_at = timezone.now()
    job.log_path = str(log_path)
    job.run_dir = str(work_dir(cfg) / "runs" / run_name)
    job.save()
    return proc


def finish_training_job(job: TrainingJob, returncode: int) -> TrainingJob:
    job.refresh_from_db()
    job.finished_at = timezone.now()
    if job.status == TrainingJob.Status.CANCELLED:
        job.save()
        return job
    best = Path(job.run_dir) / "best"
    if returncode == 0 and best.exists():
        metrics = {}
        for cand in (Path(job.run_dir) / "eval_best_test" / "summary.json", Path(job.run_dir) / "train_summary.json"):
            if cand.exists():
                data = json.loads(cand.read_text(encoding="utf-8"))
                metrics = {k: v for k, v in data.items() if not isinstance(v, (list, dict)) or k == "by_type"}
                break
        mv = register_checkpoint(best, name=job.run_name, activate=job.activate_on_success,
                                 notes=f"training job {job.pk}", metrics=metrics)
        job.result_model = mv
        job.metrics = metrics
        job.status = TrainingJob.Status.SUCCEEDED
    else:
        job.status = TrainingJob.Status.FAILED
        job.error = f"exit code {returncode}\n" + job.log_tail(40)
    job.save()
    return job


def claim_next_job() -> TrainingJob | None:
    for job in TrainingJob.objects.filter(status=TrainingJob.Status.QUEUED).order_by("created_at")[:5]:
        if TrainingJob.objects.filter(pk=job.pk, status=TrainingJob.Status.QUEUED).update(
                status=TrainingJob.Status.RUNNING):
            job.refresh_from_db()
            return job
    return None


def queue_stats() -> dict:
    return {s: Document.objects.filter(status=s).count() for s in Document.Status.values}
