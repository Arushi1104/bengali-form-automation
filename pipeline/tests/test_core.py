import datetime as dt
from pathlib import Path

import openpyxl
import pytest
import torch

from formnet.config import PKG_ROOT
from formnet.data.table import load_ground_truth, normalize_header
from formnet.data.images import order_pages
from formnet.data.sources import match_by_name
from formnet.data.split import assign_splits
from formnet.evaluation import evaluate, mcnemar
from formnet.inference import FormResult
from formnet.models.constrained import FieldSpec, SchemaConstrainedLogitsProcessor, build_trie
from formnet.models.json_repair import parse_json_object
from formnet.normalize import canonical, clean_value
from formnet.schema import load_schema
from formnet.validate import apply_conditional_nulls, check_record

SCHEMA = load_schema(PKG_ROOT / "schema/cbac_schema.yaml")
F = SCHEMA.by_key


def test_schema_shape():
    assert [len(SCHEMA.page_fields(p)) for p in (1, 2, 3)] == [28, 43, 14]
    assert len(SCHEMA.keys) == 85


@pytest.mark.parametrize("raw,key,expected", [
    (42.0, "age", "42"), ("42 yrs", "age", "42"), ("42.0", "age", "42"),
    ("y", "shortness_of_breath", "Yes"), ("HYA", "shortness_of_breath", "Yes"), ("N", "night_sweats", "No"),
    ("NA", "night_sweats", None), (" ", "night_sweats", None), (float("nan"), "age", None),
    ("male", "sex", "M"), ("F", "sex", "F"),
    (dt.datetime(2025, 11, 6, 10, 0), "date", "06/11/2025"), ("6-11-25", "date", "06/11/2025"),
    (9876543210, "telephone", "9876543210"), ("98765 43210", "telephone", "9876543210"),
    ("  Abdul   Helim ", "patient_name", "Abdul Helim"),
])
def test_clean_value(raw, key, expected):
    assert clean_value(raw, F[key]) == expected


def test_canonical_free_text():
    assert canonical("Abdul Helim.", F["patient_name"]) == canonical("abdul  helim", F["patient_name"])
    assert canonical("Yes", F["night_sweats"]) == canonical("y", F["night_sweats"])


def test_header_normalisation_handles_dashes_and_newlines():
    a = "5. Do you undertake any\nphysical activities for minimum\nof 150 minutes in a week? (Daily\nminimum 30 minutes per day -\nFive days a week)\n"
    b = "5. Do you undertake any physical activities for minimum of 150 minutes in a week? (Daily minimum 30 minutes per day – Five days a week)"
    assert normalize_header(a) == normalize_header(b)


def _make_excel(path: Path, rows):
    wb = openpyxl.Workbook()
    ws = wb.active
    headers = []
    for f in SCHEMA.fields:
        h = f.excel[0]
        headers.append(h.replace(" ", "\n", 2) if len(h) > 30 else h)
    headers.insert(5, "General Info")
    ws.append(headers)
    for r in rows:
        vals = [r.get(f.key) for f in SCHEMA.fields]
        vals.insert(5, None)
        ws.append(vals)
    ws.append([None] * len(headers))
    wb.save(path)


def test_excel_loader(tmp_path):
    p = tmp_path / "gt.xlsx"
    _make_excel(p, [{"patient_name": "Abdul", "age": 45.0, "part_a_total": 3, "phq2_total": 2,
                     "self_screening": "yes", "date": dt.datetime(2025, 11, 6)}])
    rows, report, unused = load_ground_truth(p, SCHEMA)
    assert len(rows) == 1
    gt = rows[0]["gt"]
    assert gt["patient_name"] == "Abdul" and gt["age"] == "45" and gt["date"] == "06/11/2025"
    assert gt["part_a_total"] == "3" and gt["phq2_total"] == "2"
    assert gt["self_screening"] == "Yes"
    assert all(c.method != "missing" for c in report)
    assert [h for _, h in unused] == ["General Info"]


def test_name_matching_is_one_to_one():
    folders = [Path("ABDUL"), Path("ABDUL_HELIM"), Path("RINA BIBI (2)")]
    rows = [{"gt": {"patient_name": "Abdul Helim"}}, {"gt": {"patient_name": "Abdul"}},
            {"gt": {"patient_name": "Rina Bibi"}}]
    m = match_by_name(folders, rows, "patient_name", 0.6)
    assert {fi: ri for fi, (ri, _, _) in m.items()} == {0: 1, 1: 0, 2: 2}


def test_page_ordering():
    names = [Path(f"Image ({i}).jpg") for i in (10, 2, 1)]
    assert [p.name for p in order_pages(names)] == ["Image (1).jpg", "Image (2).jpg", "Image (10).jpg"]
    names = [Path("scan_p3.jpg"), Path("scan_p1.jpg"), Path("scan_p2.jpg")]
    assert [p.name for p in order_pages(names)] == ["scan_p1.jpg", "scan_p2.jpg", "scan_p3.jpg"]


def test_splits_are_stable_when_data_grows():
    ids = [f"p{i}" for i in range(50)]
    s1 = assign_splits(ids, {"train": .6, "val": .2, "test": .2}, 42)
    assert sorted(list(s1.values()).count(s) for s in ("train", "val", "test")) == [10, 10, 30]
    s2 = assign_splits(ids + [f"n{i}" for i in range(20)], {"train": .6, "val": .2, "test": .2}, 42, s1)
    assert all(s2[k] == v for k, v in s1.items())
    s3 = assign_splits(ids + ["x"], {"train": .6, "val": .2, "test": .2}, 42, s1, new_data_to="train")
    assert s3["x"] == "train"


@pytest.mark.parametrize("text,status,check", [
    ('{"a": "1", "b": null}', "ok", {"a": "1", "b": None}),
    ('```json\n{"a": "1",}\n```', "repaired", {"a": "1"}),
    ('Here you go: {"a": None, "b": "x"} hope it helps', "repaired", {"a": None, "b": "x"}),
    ('{"a": "1", "b": "tw', "repaired", {"a": "1"}),
    ('{"a": "1" "b": "2"}', "partial", {"a": "1", "b": "2"}),
    ("no json here", "failed", {}),
])
def test_json_repair(text, status, check):
    obj, st = parse_json_object(text)
    assert st == status
    for k, v in check.items():
        assert obj.get(k) == v


def test_constrained_grammar():
    V = 40
    num_mask = torch.zeros(V, dtype=torch.bool)
    num_mask[30:35] = True
    specs = {1: [FieldSpec("a", 10, 11, "enum", 5, trie=build_trie([[11], [20, 11], [21, 11]])),
                 FieldSpec("b", 12, 13, "charset", 3, mask=num_mask)]}
    proc = SchemaConstrainedLogitsProcessor(specs, [1], prompt_len=2, eos_id=0)
    assert proc.allowed(1, []) == [10]
    assert sorted(proc.allowed(1, [10])) == [11, 20, 21]
    assert proc.allowed(1, [10, 20]) == [11]
    assert proc.allowed(1, [10, 20, 11]) == [12]
    mask, extra = proc.allowed(1, [10, 20, 11, 12])
    assert extra == [13] and mask[30] and not mask[20]
    assert proc.allowed(1, [10, 20, 11, 12, 30, 31, 32]) == [13]
    assert proc.allowed(1, [10, 20, 11, 12, 30, 13]) == [0]
    scores = torch.zeros(2, V)
    ids = torch.tensor([[1, 2, 10], [1, 2, 10]])
    out = SchemaConstrainedLogitsProcessor(specs, [1, 1], 2, 0)(ids, scores)
    assert torch.isfinite(out[0]).sum() == 0 or (out[0] > -1e30).sum() == 3


def test_validation_and_conditional_nulls():
    rec = {k: None for k in SCHEMA.keys}
    rec.update({"part_a_q1_score": "1", "part_a_q2_score": "0", "part_a_q3_score": "0", "part_a_q4_score": "1",
                "part_a_q5_score": "1", "part_a_q6_score": "0", "part_a_total": "5", "age": "200",
                "sex": "M", "women_lump_in_breast": "No"})
    flags = check_record(rec, SCHEMA)
    issues = {f["field"]: f["issue"] for f in flags}
    assert "part_a_total" in issues and "age" in issues
    assert apply_conditional_nulls(rec, SCHEMA)["women_lump_in_breast"] is None


def test_metrics_and_mcnemar():
    recs = [{"id": "a", "gt": {k: None for k in SCHEMA.keys} | {"age": "40", "night_sweats": "No"}},
            {"id": "b", "gt": {k: None for k in SCHEMA.keys} | {"age": "50"}}]
    res = [FormResult("a", {k: None for k in SCHEMA.keys} | {"age": "40", "night_sweats": "Yes"}, {}, [],
                      {1: "ok", 2: "ok", 3: "ok"}, {}),
           FormResult("b", {k: None for k in SCHEMA.keys} | {"age": "5", "address": "x"}, {}, [],
                      {1: "ok", 2: "partial", 3: "ok"}, {})]
    ev = evaluate(recs, res, SCHEMA, n_boot=50)
    s = ev["summary"]
    assert s["n_non_null"] == 3
    assert s["field_accuracy_non_null"] == pytest.approx(1 / 3)
    assert s["hallucination_rate"] == pytest.approx(1 / (2 * 85 - 3))
    assert s["form_accuracy"] == 0 and s["page_parse_rate"] == pytest.approx(5 / 6)
    m = mcnemar(ev["rows"], [dict(r, match=True) for r in ev["rows"]])
    assert m["b_right_a_wrong"] == 3 and m["a_right_b_wrong"] == 0
