from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .config import get_path, load_config, resolve_path, work_dir
from .schema import load_schema


USAGE = """
  python -m formnet init-schema  --table labels.xlsx --pages 3 --page-starts "Q10" "Q30" --out schema/my_form.yaml
  python -m formnet prepare      -c configs/base.yaml
  python -m formnet run          -c configs/base.yaml -m configs/models/nougat.yaml      (prepare + train + test)
  python -m formnet train        -c configs/base.yaml -m configs/models/nougat.yaml --then-test
  python -m formnet train        -c configs/base.yaml -m configs/models/nougat.yaml --init-from runs/.../best
  python -m formnet evaluate     -c configs/base.yaml --checkpoint runs/.../best --split test
  python -m formnet predict      -c configs/base.yaml --checkpoint runs/.../best --input forms/ --out preds/
  python -m formnet compare      --a evalA/field_predictions.csv --b evalB/field_predictions.csv
  python -m formnet review       -c configs/base.yaml --checkpoint runs/.../best
  any setting: --set training.epochs=20 --set model.image_size=[1536,1152]
"""


def _cfg(args) -> dict:
    paths = [resolve_path(args.config)]
    if getattr(args, "model", None):
        paths.append(resolve_path(args.model))
    return load_config(paths, args.set)


def _schema(cfg):
    return load_schema(resolve_path(cfg.get("schema", "schema/cbac_schema.yaml")))


def _run_dir(cfg) -> Path:
    name = get_path(cfg, "run.name") or get_path(cfg, "model.name", "model")
    return work_dir(cfg) / "runs" / name


def cmd_prepare(args):
    from .data.prepare import prepare
    cfg = _cfg(args)
    prepare(cfg, _schema(cfg))


def cmd_schema_audit(args):
    from .data.table import load_ground_truth
    cfg = _cfg(args)
    schema = _schema(cfg)
    for src in get_path(cfg, "data.sources", []):
        table = src.get("table") or src.get("excel")
        if not table:
            continue
        rows, report, unused = load_ground_truth(table, schema, src.get("sheet"), int(src.get("header_row", 1)))
        print(f"\n== {src.get('name')}: {len(rows)} rows")
        for c in report:
            if c.method != "exact":
                print(f"  field {c.field:<38} {c.method:<8} {c.score:.2f}  {c.header!r}")
        print(f"\n  {len(unused)} columns not used by the schema. YAML to add (check page/type):")
        from .schema_infer import slugify
        for i, h in unused:
            print(f'  - {{key: {slugify(h)}, page: 1, type: free_text, columns: [{json.dumps(" ".join(h.split()))}]}}')


def cmd_init_schema(args):
    from .schema import load_schema as _load
    from .schema_infer import infer_schema, write_schema_yaml
    schema, notes = infer_schema(args.table, args.sheet, args.header_row, args.pages, args.page_starts, args.skip,
                                 args.name, args.document)
    write_schema_yaml(schema, args.out)
    _load(args.out)
    counts = {}
    for f in schema["fields"]:
        counts[f["type"]] = counts.get(f["type"], 0) + 1
    print(f"Wrote {args.out}: {len(schema['fields'])} fields on {schema['num_pages']} page(s); types {counts}")
    for n in notes:
        print("NOTE:", n)
    print("Review the file (types, pages, desc), then set `schema:` in your config to it.")


def _load_split(cfg, split, allow_empty=False):
    from .data.prepare import load_manifest
    recs = load_manifest(cfg, split)
    if not recs and not allow_empty:
        raise SystemExit(f"No records in split '{split}'. Run prepare, or check split ratios.")
    return recs


def cmd_train(args):
    import torch

    from .models import load_backend
    from .training import PageDataset, train
    cfg = _cfg(args)
    schema = _schema(cfg)
    run_dir = _run_dir(cfg)
    train_recs = _load_split(cfg, get_path(cfg, "training.train_split", "train"))
    val_recs = _load_split(cfg, get_path(cfg, "training.val_split", "val"), allow_empty=True)
    (run_dir).mkdir(parents=True, exist_ok=True)
    (run_dir / "config_used.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    state = None
    last = run_dir / "last"
    if args.init_from:
        backend = load_backend(cfg["model"], schema, for_training=True, init_from=args.init_from)
    elif get_path(cfg, "training.resume", True) and (last / "trainer_state.pt").exists() and not args.fresh:
        print(f"Resuming from {last}  (use --fresh to start over)")
        backend = load_backend(cfg["model"], schema, checkpoint=last, for_training=True)
        state = torch.load(last / "trainer_state.pt", map_location="cpu", weights_only=False)
    else:
        print(f"Loading base model {get_path(cfg, 'model.pretrained')} ({get_path(cfg, 'model.backend')})")
        backend = load_backend(cfg["model"], schema, for_training=True)

    pre = get_path(cfg, "data.preprocess", {}) or {}
    print("Preflight checks (sequence lengths, tokenizer coverage)...")
    samples = []
    for recs in (train_recs, val_recs):
        ds = PageDataset(recs, backend, train=False, preprocess=pre)
        for i in range(len(ds)):
            r, p = ds.items[i]
            img = ds.sample(i)[0] if backend.name == "vlm" else None
            samples.append((img, p, {k: r["gt"].get(k) for k in schema.page_keys(p)}))
    report = backend.preflight(samples)
    (run_dir / "preflight.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False)[:2000])

    summary = train(backend, train_recs, val_recs, cfg, run_dir, resume_state=state)
    print(f"\nBest checkpoint: {run_dir / 'best'}")
    if args.then_test:
        del backend
        args.checkpoint, args.split, args.zero_shot, args.out = str(run_dir / "best"), "test", False, None
        cmd_evaluate(args, cfg=cfg)
    return summary


def cmd_run(args):
    cmd_prepare(args)
    args.then_test = not args.no_test
    return cmd_train(args)


def cmd_evaluate(args, cfg=None):
    from .evaluation import evaluate, write_report
    from .inference import FormPredictor
    from .models import load_backend
    cfg = cfg or _cfg(args)
    schema = _schema(cfg)
    recs = _load_split(cfg, args.split)
    if args.zero_shot:
        backend = load_backend(cfg["model"], schema)
        out = Path(args.out or _run_dir(cfg) / f"eval_zero_shot_{args.split}")
        title = f"Zero-shot {get_path(cfg, 'model.pretrained')} on {args.split}"
    else:
        backend = load_backend(cfg.get("model", {}), schema, checkpoint=args.checkpoint)
        ck = Path(args.checkpoint)
        out = Path(args.out or ck.parent / f"eval_{ck.name}_{args.split}")
        title = f"{args.checkpoint} on {args.split}"
    pred = FormPredictor(backend, cfg.get("inference", {}), get_path(cfg, "data.preprocess", {}))
    print(f"Predicting {len(recs)} forms...")
    results = pred.predict([(r["id"], r["pages"]) for r in recs], log=print)
    ev = evaluate(recs, results, backend.schema, n_boot=int(get_path(cfg, "evaluation.bootstrap", 1000)))
    write_report(ev, out, title)
    from .inference import write_outputs
    write_outputs(results, backend.schema, out / "predictions")
    print((out / "REPORT.md").read_text(encoding="utf-8"))
    print(f"Saved to {out}")


def cmd_predict(args):
    from .inference import FormPredictor, forms_from_paths, write_outputs
    from .models import load_backend, read_checkpoint_meta
    cfg = _cfg(args)
    backend = load_backend(cfg.get("model", {}), None, checkpoint=args.checkpoint)
    forms = forms_from_paths(args.input, backend.schema.num_pages)
    if not forms:
        raise SystemExit("No forms with images found in the given input path(s).")
    print(f"Predicting {len(forms)} forms...")
    pred = FormPredictor(backend, cfg.get("inference", {}), get_path(cfg, "data.preprocess", {}))
    results = pred.predict(forms, log=print)
    meta = read_checkpoint_meta(args.checkpoint)
    out = write_outputs(results, backend.schema, args.out,
                        {"checkpoint": str(args.checkpoint), "base": meta["model"].get("pretrained"),
                         "saved_at": meta.get("saved_at")})
    n_flag = sum(1 for r in results if r.flags)
    print(f"Wrote {out}/predictions.xlsx, predictions.csv, review_flags.csv and json/  "
          f"({n_flag}/{len(results)} forms have review flags)")


def cmd_compare(args):
    from .evaluation import mcnemar

    def read(p):
        with open(p, encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))
    res = mcnemar(read(args.a), read(args.b))
    print(f"Paired fields: {res['pairs']}")
    print(f"Accuracy A = {res['acc_a']:.3%}   B = {res['acc_b']:.3%}")
    print(f"A right/B wrong = {res['a_right_b_wrong']}   B right/A wrong = {res['b_right_a_wrong']}")
    print(f"McNemar exact p = {res['p_value']:.4g}  ({'significant' if res['p_value'] < 0.05 else 'not significant'} at 0.05)")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


def cmd_review(args):
    from .app import launch
    cfg = _cfg(args)
    launch(cfg, args.checkpoint, share=args.share, port=args.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m formnet", description=USAGE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, model=True):
        p.add_argument("-c", "--config", default="configs/base.yaml")
        if model:
            p.add_argument("-m", "--model", help="model config, e.g. configs/models/nougat.yaml")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        return p

    common(sub.add_parser("prepare", help="load data sources, validate, split, cache")).set_defaults(fn=cmd_prepare)
    common(sub.add_parser("schema-audit", help="list table columns not covered by the schema")).set_defaults(
        fn=cmd_schema_audit)
    p = sub.add_parser("init-schema", help="generate a schema YAML from any labels table")
    p.add_argument("--table", required=True, help="xlsx / csv / tsv with one row per form")
    p.add_argument("--out", required=True)
    p.add_argument("--sheet")
    p.add_argument("--header-row", type=int, default=1)
    p.add_argument("--pages", type=int, default=1, help="number of page images per form")
    p.add_argument("--page-starts", nargs="*", help="first column header of page 2, 3, ...")
    p.add_argument("--skip", nargs="*", help="column headers that are not form fields")
    p.add_argument("--name")
    p.add_argument("--document", default="form", help="what the document is, used in VLM prompts")
    p.set_defaults(fn=cmd_init_schema)
    p = common(sub.add_parser("train", help="fine-tune a model"))
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start over")
    p.add_argument("--init-from", help="start from a trained checkpoint (continue fine-tuning on new data)")
    p.add_argument("--then-test", action="store_true", help="evaluate the best checkpoint on the test split")
    p.set_defaults(fn=cmd_train)
    p = common(sub.add_parser("run", help="prepare + train + evaluate on test, in one go"))
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--init-from")
    p.add_argument("--no-test", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = common(sub.add_parser("evaluate", help="score a checkpoint on a split"))
    p.add_argument("--checkpoint")
    p.add_argument("--zero-shot", action="store_true", help="evaluate the base model from -m instead")
    p.add_argument("--split", default="test")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_evaluate)
    p = common(sub.add_parser("predict", help="extract new forms"))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", nargs="+", required=True, help="form folder(s) or parent folder(s) of forms")
    p.add_argument("--out", default="predictions")
    p.set_defaults(fn=cmd_predict)
    p = sub.add_parser("compare", help="McNemar test between two evaluations")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_compare)
    p = common(sub.add_parser("review", help="human-in-the-loop review web app"))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--share", action="store_true", help="public Gradio link (needed on Colab)")
    p.add_argument("--port", type=int, default=7860)
    p.set_defaults(fn=cmd_review)

    args = ap.parse_args(argv)
    if args.cmd == "evaluate" and not args.checkpoint and not args.zero_shot:
        ap.error("evaluate needs --checkpoint or --zero-shot")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main() and 0)
