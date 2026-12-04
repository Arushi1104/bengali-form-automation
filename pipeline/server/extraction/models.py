from pathlib import Path

from django.conf import settings
from django.db import models, transaction
from django.utils import timezone


class ModelVersion(models.Model):
    name = models.CharField(max_length=200)
    checkpoint_path = models.CharField(max_length=500, unique=True)
    backend = models.CharField(max_length=50, blank=True)
    base_model = models.CharField(max_length=300, blank=True)
    schema = models.JSONField(default=dict, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    is_active = models.BooleanField(default=False)
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.name}{' (active)' if self.is_active else ''}"

    @property
    def num_pages(self) -> int:
        return int(self.schema.get("num_pages") or 1)

    @property
    def headline_metric(self):
        m = self.metrics or {}
        return m.get("field_accuracy_non_null")

    def activate(self):
        with transaction.atomic():
            ModelVersion.objects.filter(is_active=True).exclude(pk=self.pk).update(is_active=False)
            self.is_active = True
            self.save(update_fields=["is_active"])


class Document(models.Model):
    class Status(models.TextChoices):
        QUEUED = "queued"
        PROCESSING = "processing"
        EXTRACTED = "extracted"
        REVIEWED = "reviewed"
        FAILED = "failed"

    external_id = models.CharField(max_length=200, blank=True, db_index=True)
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.QUEUED, db_index=True)
    model_version = models.ForeignKey(ModelVersion, null=True, blank=True, on_delete=models.SET_NULL,
                                      related_name="documents")
    uploaded_by = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
                                    related_name="uploaded_documents")
    reviewed_by = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
                                    related_name="reviewed_documents")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    processed_at = models.DateTimeField(null=True, blank=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    n_flags = models.IntegerField(default=0)
    seconds = models.FloatField(null=True, blank=True)
    error = models.TextField(blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"#{self.pk} {self.external_id or ''} [{self.status}]"

    def values(self) -> dict:
        return {f.key: f.value for f in self.fields.all()}


def page_upload_to(instance, filename):
    ext = Path(filename).suffix.lower() or ".jpg"
    return f"documents/{timezone.now():%Y/%m}/{instance.document_id}/page_{instance.number}{ext}"


class Page(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="pages")
    number = models.PositiveIntegerField()
    image = models.ImageField(upload_to=page_upload_to)
    raw_output = models.TextField(blank=True)
    parse_status = models.CharField(max_length=20, blank=True)

    class Meta:
        ordering = ["number"]
        constraints = [models.UniqueConstraint(fields=["document", "number"], name="unique_page_number")]


class FieldValue(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="fields")
    key = models.CharField(max_length=100)
    page = models.PositiveIntegerField(default=1)
    type = models.CharField(max_length=30, blank=True)
    order = models.PositiveIntegerField(default=0)
    predicted = models.TextField(null=True, blank=True)
    value = models.TextField(null=True, blank=True)
    confidence = models.FloatField(null=True, blank=True)
    flags = models.JSONField(default=list, blank=True)
    corrected = models.BooleanField(default=False)

    class Meta:
        ordering = ["order"]
        constraints = [models.UniqueConstraint(fields=["document", "key"], name="unique_field_key")]


class TrainingJob(models.Model):
    class Status(models.TextChoices):
        QUEUED = "queued"
        RUNNING = "running"
        SUCCEEDED = "succeeded"
        FAILED = "failed"
        CANCELLED = "cancelled"

    status = models.CharField(max_length=20, choices=Status.choices, default=Status.QUEUED, db_index=True)
    model_config = models.CharField(max_length=500)
    overrides = models.JSONField(default=list, blank=True)
    run_name = models.CharField(max_length=200, blank=True)
    init_from = models.ForeignKey(ModelVersion, null=True, blank=True, on_delete=models.SET_NULL,
                                  related_name="child_jobs")
    include_reviewed = models.BooleanField(default=True)
    evaluate_test = models.BooleanField(default=True)
    activate_on_success = models.BooleanField(default=False)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    pid = models.IntegerField(null=True, blank=True)
    log_path = models.CharField(max_length=500, blank=True)
    run_dir = models.CharField(max_length=500, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    result_model = models.ForeignKey(ModelVersion, null=True, blank=True, on_delete=models.SET_NULL,
                                     related_name="produced_by")
    error = models.TextField(blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"job {self.pk} {self.run_name} [{self.status}]"

    def log_tail(self, lines: int = 200) -> str:
        p = Path(self.log_path) if self.log_path else None
        if not p or not p.exists():
            return ""
        text = p.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
        return "\n".join(text.splitlines()[-lines:])
