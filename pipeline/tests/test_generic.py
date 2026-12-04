import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from formnet.api import Extractor
from formnet.data.prepare import load_manifest, prepare
from formnet.inference import forms_from_paths
from formnet.models import load_backend
from formnet.schema import load_schema
from formnet.schema_infer import infer_schema, write_schema_yaml
from formnet.training import train

from .fixtures import build_tiny_qwen2vl, build_tiny_seq2seq

ROWS = [
    {"Invoice No": 2026000100 + i, "Paid?": ["yes", "no"][i % 2], "Amount": 100 + 7 * i, "Date": f"0{1 + i % 9}/02/2026",
     "Currency": ["INR", "USD"][i % 2], "Vendor name": ["Acme Traders", "Bose & Sons", "Kolkata Mart"][i % 3]}
    for i in range(10)
]


def _make_receipts(root: Path):
    img_dir = root / "imgs"
    img_dir.mkdir(parents=True)
    with open(root / "labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", *ROWS[0].keys()])
        w.writeheader()
        for i, r in enumerate(ROWS):
            im = Image.new("RGB", (200, 260), "white")
            d = ImageDraw.Draw(im)
            for j, (k, v) in enumerate(r.items()):
                d.text((5, 10 + 30 * j), f"{k}: {v}", fill="black")
            im.save(img_dir / f"r{i}.png")
            w.writerow({"file": f"imgs/r{i}.png", **r})
    with open(root / "extra.jsonl", "w") as fh:
        for i in range(2):
            fh.write(json.dumps({"id": f"x{i}", "images": [f"imgs/r{i}.png"],
                                 "fields": {"invoice_no": str(ROWS[i]["Invoice No"]), "paid": "Yes"}}) + "\n")
    return root / "labels.csv"


def test_infer_schema_types_and_pages(tmp_path):
    table = _make_receipts(tmp_path)
    schema, notes = infer_schema(table, skip=["file"], document="shop receipt")
    types = {f["key"]: f["type"] for f in schema["fields"]}
    assert types == {"invoice_no": "identifier", "paid": "binary", "amount": "numeric", "date": "date",
                     "currency": "categorical", "vendor_name": "categorical"}
    two, _ = infer_schema(table, skip=["file"], page_starts=["Date"])
    assert [f["page"] for f in two["fields"]] == [1, 1, 1, 2, 2, 2] and two["num_pages"] == 2
    write_schema_yaml(schema, tmp_path / "s.yaml")
    s = load_schema(tmp_path / "s.yaml")
    assert s.by_key["currency"].allowed == ["INR", "USD"] and s.num_pages == 1


def test_any_dataset_one_page_train_no_val_and_continue(tmp_path):
    table = _make_receipts(tmp_path)
    schema_d, _ = infer_schema(table, skip=["file"], document="shop receipt")
    write_schema_yaml(schema_d, tmp_path / "s.yaml")
    schema = load_schema(tmp_path / "s.yaml")
    cfg = {"project": {"work_dir": str(tmp_path / "work")},
           "data": {"sources": [
               {"name": "csv", "type": "table_paths", "table": str(table), "image_column": "file", "id_column": "Invoice No"},
               {"name": "extra", "type": "jsonl", "path": str(tmp_path / "extra.jsonl")}], "cache_max_side": 300},
           "split": {"ratios": {"train": 1, "val": 0, "test": 0}},
           "training": {"epochs": 2, "lr": 1e-3, "batch_size": 4, "grad_accum": 1, "num_workers": 0, "augment": 0},
           "inference": {"batch_size": 4}}
    prepare(cfg, schema, log=lambda *a: None)
    recs = load_manifest(cfg, "train")
    assert len(recs) == 12 and all(len(r["pages"]) == 1 for r in recs)
    assert {r["id"] for r in recs} >= {"csv/2026000100", "extra/x0"}

    ck = build_tiny_seq2seq(tmp_path / "tiny")
    mcfg = {"backend": "seq2seq", "name": "t", "pretrained": str(ck), "image_size": [96, 72],
            "gradient_checkpointing": False, "freeze": ["encoder.embeddings"], "decoding": {"max_value_tokens": 8}}
    b = load_backend(mcfg, schema, for_training=True)
    frozen = [n for n, p in b.model.named_parameters() if not p.requires_grad]
    assert frozen and all("encoder.embeddings" in n for n in frozen)
    out = train(b, recs, [], {**cfg, "model": mcfg}, tmp_path / "run", log=lambda *a: None)
    assert out["epochs_run"] == 2 and (tmp_path / "run" / "best").exists()

    raw = json.loads(json.dumps(schema.to_dict()))
    raw["fields"].append({"key": "note", "page": 1, "type": "free_text", "columns": ["Note"]})
    write_schema_yaml(raw, tmp_path / "s2.yaml")
    schema2 = load_schema(tmp_path / "s2.yaml")
    b2 = load_backend({"backend": "seq2seq", "gradient_checkpointing": False}, schema2, for_training=True,
                      init_from=tmp_path / "run" / "best")
    assert "note" in b2.tag_ids and b2.tag_ids["note"][0] != b2.tok.unk_token_id
    train(b2, recs, recs[:2], {**cfg, "training": {**cfg["training"], "epochs": 1}}, tmp_path / "run2",
          log=lambda *a: None)

    ex = Extractor(tmp_path / "run2" / "best", cfg)
    forms = forms_from_paths([str(tmp_path / "imgs")], ex.schema.num_pages)
    assert len(forms) == 10
    res = ex.extract_many(forms[:3])
    assert set(res[0].fields) == set(schema2.keys) and res[0].page_status[1] == "ok"


def test_vlm_full_finetune_roundtrip(tmp_path):
    table = _make_receipts(tmp_path)
    schema_d, _ = infer_schema(table, skip=["file"])
    write_schema_yaml(schema_d, tmp_path / "s.yaml")
    schema = load_schema(tmp_path / "s.yaml")
    cfg = {"project": {"work_dir": str(tmp_path / "work")},
           "data": {"sources": [{"name": "csv", "type": "table_paths", "table": str(table), "image_column": "file"}]},
           "split": {"ratios": {"train": 1, "val": 0, "test": 0}},
           "training": {"epochs": 1, "lr": 1e-3, "batch_size": 2, "grad_accum": 1, "num_workers": 0}}
    prepare(cfg, schema, log=lambda *a: None)
    recs = load_manifest(cfg, "train")[:4]
    ck = build_tiny_qwen2vl(tmp_path / "q")
    mcfg = {"backend": "vlm", "name": "q", "pretrained": str(ck), "hf_class": "Qwen2VLForConditionalGeneration",
            "quantization": "none", "min_pixels": 3136, "max_pixels": 12544, "max_length": 4096,
            "gradient_checkpointing": False, "lora": {"enabled": False}, "decoding": {"max_new_tokens": 16}}
    b = load_backend(mcfg, schema, for_training=True)
    trainable = {n.split(".")[1] for n, p in b.model.named_parameters() if p.requires_grad}
    assert "language_model" in trainable and "visual" not in trainable
    before = b.model.model.language_model.layers[0].mlp.up_proj.weight.detach().clone()
    train(b, recs, [], {**cfg, "model": mcfg}, tmp_path / "run", log=lambda *a: None)
    assert not torch.equal(before, b.model.model.language_model.layers[0].mlp.up_proj.weight.detach())
    assert not (tmp_path / "run" / "best" / "adapter_config.json").exists()
    ex = Extractor(tmp_path / "run" / "best")
    r = ex.extract([recs[0]["pages"][0]])
    assert set(r.fields) == set(schema.keys)
