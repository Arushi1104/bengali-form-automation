import io
import shutil
import tempfile
from pathlib import Path

import yaml
from django.conf import settings
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import TestCase, override_settings
from rest_framework.authtoken.models import Token
from rest_framework.test import APIClient

from formnet.config import PKG_ROOT
from formnet.data.sources import load_sources
from formnet.models import load_backend
from formnet.schema import load_schema
from tests.fixtures import build_tiny_seq2seq, make_dataset

from .models import Document, ModelVersion, TrainingJob

TMP = Path(tempfile.mkdtemp(prefix="formnet_server_test_"))
SCHEMA = load_schema(PKG_ROOT / "schema/cbac_schema.yaml")
TINY = {"backend": "seq2seq", "name": "tiny", "pretrained": str(TMP / "tiny"), "image_size": [96, 72],
        "gradient_checkpointing": False, "decoding": {"max_value_tokens": 6, "max_short_value_tokens": 6}}


def setUpModule():
    xl, imgs = make_dataset(TMP / "data", n=6)
    build_tiny_seq2seq(TMP / "tiny")
    load_backend(TINY, SCHEMA).save(TMP / "ckpt")
    (TMP / "models").mkdir()
    (TMP / "models" / "tiny.yaml").write_text(yaml.safe_dump({
        "model": TINY, "training": {"epochs": 1, "lr": 1e-3, "batch_size": 3, "grad_accum": 1}}))
    (TMP / "base.yaml").write_text(yaml.safe_dump({
        "project": {"work_dir": str(TMP / "work")}, "schema": str(PKG_ROOT / "schema/cbac_schema.yaml"),
        "data": {"sources": [{"name": "b1", "type": "table_folders", "table": str(xl), "images_root": str(imgs)}],
                 "cache_max_side": 300},
        "training": {"num_workers": 0, "augment": 0}, "inference": {"batch_size": 3}, "evaluation": {"bootstrap": 20}}))


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def formnet_settings(**kw):
    return {**settings.FORMNET, "CONFIG": str(TMP / "base.yaml"), "MODEL_CONFIG_DIR": str(TMP / "models"),
            "DATASET_DIR": str(TMP / "dataset"), "JOBS_DIR": str(TMP / "jobs"), "POLL_SECONDS": 0.2,
            "INLINE": False, **kw}


def page_files(folder="RINA BIBI", n=3):
    root = TMP / "data" / "person_images" / folder
    return {f"page_{i}": SimpleUploadedFile(f"p{i}.jpg", (root / f"Image ({i}).jpg").read_bytes(), "image/jpeg")
            for i in range(1, n + 1)}


@override_settings(MEDIA_ROOT=str(TMP / "media"), FORMNET=formnet_settings())
class FullFlowTests(TestCase):
    def setUp(self):
        self.staff = User.objects.create_user("admin", password="pw-123456", is_staff=True)
        self.user = User.objects.create_user("asha", password="pw-123456")
        self.api = APIClient()
        self.api.credentials(HTTP_AUTHORIZATION=f"Token {Token.objects.create(user=self.staff).key}")
        self.user_api = APIClient()
        self.user_api.credentials(HTTP_AUTHORIZATION=f"Token {Token.objects.create(user=self.user).key}")

    def test_upload_extract_review_export_train(self):
        self.assertEqual(APIClient().get("/api/health/").status_code, 200)
        self.assertEqual(APIClient().get("/api/documents/").status_code, 401)

        r = self.api.post("/api/models/", {"checkpoint_path": str(TMP / "ckpt"), "name": "v1", "activate": True})
        self.assertEqual(r.status_code, 201, r.content)
        self.assertTrue(r.json()["is_active"])
        self.assertEqual(self.user_api.post("/api/models/", {"checkpoint_path": str(TMP / "ckpt")}).status_code, 403)
        s = self.user_api.get("/api/schema/").json()
        self.assertEqual((s["num_pages"], len(s["fields"])), (3, 85))

        r = self.user_api.post("/api/documents/", {"external_id": "X", **page_files(n=2)}, format="multipart")
        self.assertEqual(r.status_code, 400)
        r = self.user_api.post("/api/documents/", {"external_id": "SITA-1", **page_files()}, format="multipart")
        self.assertEqual(r.status_code, 201, r.content)
        doc_id = r.json()["id"]
        self.assertEqual(r.json()["status"], "queued")

        call_command("run_worker", "--once", "--no-training", stdout=io.StringIO())
        d = self.user_api.get(f"/api/documents/{doc_id}/").json()
        self.assertEqual(d["status"], "extracted", d["error"])
        self.assertEqual((len(d["fields"]), len(d["pages"])), (85, 3))
        img = self.user_api.get(d["pages"][0]["image_url"])
        self.assertEqual(img.status_code, 200)
        self.assertGreater(len(b"".join(img.streaming_content)), 1000)

        r = self.user_api.patch(f"/api/documents/{doc_id}/fields/",
                                {"values": {"patient_name": "Sita Ghosh", "age": "42.0", "night_sweats": "y"}},
                                format="json")
        self.assertEqual(r.status_code, 200, r.content)
        v = r.json()["values"]
        self.assertEqual((v["patient_name"], v["age"], v["night_sweats"]), ("Sita Ghosh", "42", "Yes"))
        self.assertTrue(next(f for f in r.json()["fields"] if f["key"] == "patient_name")["corrected"])
        self.assertEqual(self.user_api.patch(f"/api/documents/{doc_id}/fields/", {"values": {"nope": 1}},
                                             format="json").status_code, 400)
        r = self.user_api.post(f"/api/documents/{doc_id}/approve/", {}, format="json")
        self.assertEqual(r.json()["status"], "reviewed")
        self.assertEqual(r.json()["reviewed_by"], "asha")

        csv_text = self.user_api.get("/api/documents/export/?status=reviewed").content.decode("utf-8-sig")
        self.assertIn("Sita Ghosh", csv_text)
        self.assertEqual(self.user_api.get("/api/documents/export/?file=xlsx").content[:2], b"PK")

        self.assertEqual(self.user_api.post("/api/dataset/export/").status_code, 403)
        r = self.api.post("/api/dataset/export/")
        self.assertEqual(r.json()["documents"], 1)
        recs, _ = load_sources([{"name": "srv", "type": "json_folders", "root": r.json()["path"]}], SCHEMA)
        self.assertEqual(recs[0]["gt"]["patient_name"], "Sita Ghosh")

        self.assertEqual(self.user_api.post("/api/training-jobs/", {"model_config": "tiny.yaml"},
                                            format="json").status_code, 403)
        self.assertEqual(self.api.post("/api/training-jobs/", {"model_config": "nope.yaml"},
                                       format="json").status_code, 400)
        self.assertEqual(self.api.post("/api/training-jobs/", {"model_config": "tiny.yaml",
                                                               "overrides": ["data.sources=[]"]},
                                       format="json").status_code, 400)
        r = self.api.post("/api/training-jobs/", {"model_config": "tiny.yaml", "run_name": "v2",
                                                  "overrides": ["training.epochs=1"], "activate_on_success": True},
                          format="json")
        self.assertEqual(r.status_code, 201, r.content)
        job_id = r.json()["id"]
        call_command("run_worker", "--once", stdout=io.StringIO())
        job = TrainingJob.objects.get(pk=job_id)
        self.assertEqual(job.status, "succeeded", job.error or job.log_tail(60))
        self.assertTrue(job.result_model.is_active)
        self.assertIn("field_accuracy_non_null", job.metrics)
        self.assertIn("server_reviewed", (Path(job.log_path).parent / "config.yaml").read_text())
        self.assertIn("epoch=1", self.api.get(f"/api/training-jobs/{job_id}/log/").json()["log"])

        r = self.user_api.post("/api/documents/", page_files("PRIYA ROY"), format="multipart")
        call_command("run_worker", "--once", "--no-training", stdout=io.StringIO())
        doc2 = Document.objects.get(pk=r.json()["id"])
        self.assertEqual((doc2.status, doc2.model_version.name), ("extracted", "v2"))
        self.assertEqual(ModelVersion.objects.filter(is_active=True).count(), 1)

    def test_web_ui(self):
        ModelVersion.objects.all().delete()
        from extraction import services
        services.register_checkpoint(TMP / "ckpt", "v1", activate=True)
        c = self.client
        self.assertEqual(c.get("/").status_code, 302)
        c.force_login(self.user)
        for url in ("/", "/documents/", "/documents/upload/"):
            self.assertEqual(c.get(url).status_code, 200, url)
        self.assertEqual(c.get("/models/").status_code, 302)
        r = c.post("/documents/upload/", {"external_id": "UI-1", **page_files()})
        doc = Document.objects.get(external_id="UI-1")
        self.assertRedirects(r, f"/documents/{doc.pk}/")
        call_command("run_worker", "--once", "--no-training", stdout=io.StringIO())
        page = c.get(f"/documents/{doc.pk}/")
        self.assertContains(page, 'name="f_patient_name"')
        values = {f"f_{f.key}": f.value or "" for f in doc.fields.all()}
        values.update({"f_age": "55", "action": "approve"})
        c.post(f"/documents/{doc.pk}/", values)
        doc.refresh_from_db()
        self.assertEqual((doc.status, doc.values()["age"]), ("reviewed", "55"))
        self.assertIn(b"55", c.get("/documents/export/?status=reviewed").content)
        c.force_login(self.staff)
        for url in ("/models/", "/training/"):
            self.assertEqual(c.get(url).status_code, 200, url)
        r = c.post("/training/", {"model_config": "tiny.yaml", "overrides": "training.epochs=1", "include_reviewed": "1"})
        job = TrainingJob.objects.latest("pk")
        self.assertRedirects(r, f"/training/{job.pk}/")
        self.assertEqual((job.overrides, job.include_reviewed, job.evaluate_test), (["training.epochs=1"], True, False))
        c.post(f"/training/{job.pk}/")
        job.refresh_from_db()
        self.assertEqual(job.status, "cancelled")


@override_settings(MEDIA_ROOT=str(TMP / "media2"), FORMNET=formnet_settings(INLINE=True))
class InlineModeTests(TestCase):
    def test_upload_is_processed_in_request(self):
        from extraction import services
        services.register_checkpoint(TMP / "ckpt", "v1", activate=True)
        api = APIClient()
        api.force_authenticate(User.objects.create_user("u", password="pw-123456"))
        r = api.post("/api/documents/", page_files(), format="multipart")
        self.assertEqual(r.json()["status"], "extracted")
        self.assertEqual(len(r.json()["fields"]), 85)
        self.assertEqual(r.json()["pages"][0]["parse_status"], "ok")
