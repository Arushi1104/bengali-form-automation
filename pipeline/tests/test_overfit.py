from pathlib import Path

import torch

from formnet.config import PKG_ROOT
from formnet.evaluation import evaluate
from formnet.inference import FormPredictor
from formnet.models import load_backend
from formnet.schema import load_schema, schema_from_dict
from formnet.training import PageDataset

from .fixtures import build_tiny_qwen2vl, build_tiny_seq2seq, make_dataset

SCHEMA = load_schema(PKG_ROOT / "schema/cbac_schema.yaml")


def _records(tmp: Path, n=1):
    from formnet.data.prepare import load_manifest, prepare
    xl, imgs = make_dataset(tmp / "data", n=n)
    cfg = {"project": {"work_dir": str(tmp / "work")},
           "data": {"sources": [{"name": "b", "type": "excel_folders", "excel": str(xl),
                                 "images_root": str(imgs)}], "cache_max_side": 480},
           "split": {"ratios": {"train": 1, "val": 0, "test": 0}}}
    prepare(cfg, SCHEMA, log=lambda *a: None)
    return load_manifest(cfg)


def _fit(backend, recs, steps, lr):
    ds = PageDataset(recs, backend, train=False)
    opt = torch.optim.AdamW(backend.trainable_parameters(), lr=lr)
    backend.train_mode(True)
    batch = backend.collate([ds[i] for i in range(len(ds))])
    for _ in range(steps):
        loss = backend.loss(batch)
        loss.backward()
        opt.step()
        opt.zero_grad()
    return loss.item()


def test_seq2seq_memorises_a_form(tmp_path):
    torch.manual_seed(0)
    recs = _records(tmp_path)
    ck = build_tiny_seq2seq(tmp_path / "tiny")
    mcfg = {"backend": "seq2seq", "name": "t", "pretrained": str(ck), "image_size": [96, 72],
            "gradient_checkpointing": False, "decoding": {"constrained": True, "max_value_tokens": 12,
                                                         "max_short_value_tokens": 12}}
    b = load_backend(mcfg, SCHEMA, for_training=True)
    loss = _fit(b, recs, steps=400, lr=2e-3)
    assert loss < 0.05, loss
    b.save(tmp_path / "ck")
    b2 = load_backend({}, None, checkpoint=tmp_path / "ck")
    res = FormPredictor(b2, {"batch_size": 3}).predict([(r["id"], r["pages"]) for r in recs])
    s = evaluate(recs, res, b2.schema, n_boot=0)["summary"]
    assert s["page_parse_rate"] == 1.0
    assert s["field_accuracy"] == 1.0, [r for r in evaluate(recs, res, b2.schema, 0)["rows"] if not r["match"]][:5]
    assert all(0 < c <= 1 for c in res[0].confidence.values())


def test_vlm_memorises_a_form(tmp_path):
    torch.manual_seed(0)
    recs = _records(tmp_path)
    ck = build_tiny_qwen2vl(tmp_path / "tinyq")
    keys = {"patient_name", "age", "sex", "night_sweats", "copd_fuel_lpg", "phq2_total"}
    small = schema_from_dict({"num_pages": 3, "fields": [
        {k: v for k, v in f.__dict__.items() if v not in (None, {}, [])} for f in SCHEMA.fields if f.key in keys]})
    mcfg = {"backend": "vlm", "name": "q", "pretrained": str(ck), "hf_class": "Qwen2VLForConditionalGeneration",
            "quantization": "none", "min_pixels": 56 * 56, "max_pixels": 112 * 112, "max_length": 2048,
            "gradient_checkpointing": False, "prompt_hints": False,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.0, "modules_to_save": ["lm_head"],
                     "target_modules": ["q_proj", "v_proj", "o_proj",
                                                                             "gate_proj", "up_proj", "down_proj"]}}
    b = load_backend(mcfg, small, for_training=True)
    samples = []
    for r in recs:
        for p in small.pages:
            samples.append((None, p, {k: r["gt"].get(k) for k in small.page_keys(p)}))
    b.preflight(samples)
    loss = _fit(b, recs, steps=300, lr=3e-3)
    assert loss < 0.05, loss
    b.save(tmp_path / "ckq")
    assert (tmp_path / "ckq" / "adapter_config.json").exists()
    b2 = load_backend({}, None, checkpoint=tmp_path / "ckq")
    res = FormPredictor(b2, {"batch_size": 3}).predict([(r["id"], r["pages"]) for r in recs])
    s = evaluate(recs, res, b2.schema, n_boot=0)["summary"]
    assert s["page_parse_rate"] == 1.0, res[0].raw
    assert s["field_accuracy"] == 1.0, res[0].raw
