from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path

from .config import get_path, work_dir
from .inference import FormPredictor
from .models import load_backend


def launch(cfg: dict, checkpoint: str, share: bool = False, port: int = 7860):
    demo, _, _ = build_app(cfg, checkpoint)
    demo.launch(share=share, server_port=port)


def build_app(cfg: dict, checkpoint: str):
    import gradio as gr
    import pandas as pd

    backend = load_backend(cfg.get("model", {}), None, checkpoint=checkpoint)
    schema = backend.schema
    predictor = FormPredictor(backend, cfg.get("inference", {}), get_path(cfg, "data.preprocess", {}))
    reviewed_dir = Path(get_path(cfg, "review.output_dir") or work_dir(cfg) / "reviewed")
    reviewed_dir.mkdir(parents=True, exist_ok=True)

    def extract(form_id, p1, p2, p3):
        pages = [p1, p2, p3][: schema.num_pages]
        if any(p is None for p in pages):
            raise gr.Error(f"Upload all {schema.num_pages} pages.")
        form_id = (form_id or "").strip() or _dt.datetime.now().strftime("form_%Y%m%d_%H%M%S")
        res = predictor.predict([(form_id, pages)])[0]
        flagged = {}
        for f in res.flags:
            flagged.setdefault(f["field"], []).append(f["issue"])
        rows = []
        for f in schema.fields:
            c = res.confidence.get(f.key)
            rows.append({"field": f.key, "page": f.page, "type": f.type,
                         "value": "" if res.fields.get(f.key) is None else res.fields[f.key],
                         "confidence": "" if c is None else round(c, 3),
                         "flag": "; ".join(flagged.get(f.key, []))})
        df = pd.DataFrame(rows)
        df["_order"] = (df["flag"] == "").astype(int)
        df = df.sort_values(["_order", "page"], kind="stable").drop(columns="_order")
        page_issues = [f"page {p}: {s}" for p, s in res.page_status.items() if s != "ok"]
        msg = (f"**{form_id}**: {sum(df['flag'] != '')} fields flagged for review "
               f"(listed first); {res.seconds:.1f}s per page." + (f" ⚠️ {'; '.join(page_issues)}" if page_issues else ""))
        state = {"form_id": form_id, "pred": res.fields}
        return df, msg, state, json.dumps(res.raw, ensure_ascii=False, indent=1)

    def save(table, state, p1, p2, p3, reviewer):
        if not state:
            raise gr.Error("Extract a form first.")
        df = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
        fields = {k: None for k in schema.keys}
        for _, row in df.iterrows():
            v = str(row["value"]).strip() if row["value"] is not None else ""
            fields[row["field"]] = v or None
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", state["form_id"]).strip("_")
        out = reviewed_dir / safe
        out.mkdir(parents=True, exist_ok=True)
        for k, img in enumerate([p1, p2, p3][: schema.num_pages], start=1):
            img.convert("RGB").save(out / f"page_{k}.jpg", quality=95)
        changed = [k for k in schema.keys if (fields.get(k) or None) != (state["pred"].get(k) or None)]
        (out / "ground_truth.json").write_text(json.dumps({
            "form_id": state["form_id"], "fields": fields, "model_prediction": state["pred"],
            "changed_fields": changed, "reviewer": reviewer or None, "checkpoint": str(checkpoint),
            "reviewed_at": _dt.datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        n_total = sum(1 for d in reviewed_dir.iterdir() if (d / "ground_truth.json").exists())
        return f"Saved to `{out}`: {len(changed)} field(s) corrected. {n_total} reviewed forms ready for retraining."

    with gr.Blocks(title="CBAC form review") as demo:
        gr.Markdown("## CBAC form digitisation: review\nUpload the three pages, check the flagged fields "
                    "first, correct anything wrong in the table, then save.")
        with gr.Row():
            form_id = gr.Textbox(label="Form ID / patient folder name")
            reviewer = gr.Textbox(label="Reviewer (optional)")
        with gr.Row():
            p1 = gr.Image(type="pil", label="Page 1")
            p2 = gr.Image(type="pil", label="Page 2")
            p3 = gr.Image(type="pil", label="Page 3")
        go = gr.Button("Extract", variant="primary")
        status = gr.Markdown()
        table = gr.Dataframe(interactive=True, wrap=True, label="Fields (edit the value column)")
        state = gr.State({})
        with gr.Accordion("Raw model output", open=False):
            raw = gr.Code(language="json")
        save_btn = gr.Button("Save reviewed record", variant="secondary")
        saved = gr.Markdown()
        go.click(extract, [form_id, p1, p2, p3], [table, status, state, raw])
        save_btn.click(save, [table, state, p1, p2, p3, reviewer], [saved])
    return demo, extract, save
