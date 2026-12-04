from django.urls import reverse
from rest_framework import serializers

from .models import Document, FieldValue, ModelVersion, Page, TrainingJob


class ModelVersionSerializer(serializers.ModelSerializer):
    num_pages = serializers.IntegerField(read_only=True)
    num_fields = serializers.SerializerMethodField()

    class Meta:
        model = ModelVersion
        fields = ["id", "name", "checkpoint_path", "backend", "base_model", "num_pages", "num_fields", "metrics",
                  "is_active", "notes", "created_at"]
        read_only_fields = ["backend", "base_model", "metrics", "is_active", "created_at"]

    def get_num_fields(self, obj):
        return len(obj.schema.get("fields", []))


class PageSerializer(serializers.ModelSerializer):
    image_url = serializers.SerializerMethodField()

    class Meta:
        model = Page
        fields = ["number", "image_url", "parse_status", "raw_output"]

    def get_image_url(self, obj):
        url = reverse("page-image", args=[obj.pk])
        req = self.context.get("request")
        return req.build_absolute_uri(url) if req else url


class FieldValueSerializer(serializers.ModelSerializer):
    class Meta:
        model = FieldValue
        fields = ["key", "page", "type", "value", "predicted", "confidence", "flags", "corrected"]


class DocumentListSerializer(serializers.ModelSerializer):
    model_name = serializers.CharField(source="model_version.name", read_only=True, default=None)
    uploaded_by = serializers.CharField(source="uploaded_by.username", read_only=True, default=None)
    reviewed_by = serializers.CharField(source="reviewed_by.username", read_only=True, default=None)

    class Meta:
        model = Document
        fields = ["id", "external_id", "status", "model_version", "model_name", "n_flags", "seconds",
                  "uploaded_by", "reviewed_by", "created_at", "processed_at", "reviewed_at"]


class DocumentSerializer(DocumentListSerializer):
    pages = PageSerializer(many=True, read_only=True)
    fields = FieldValueSerializer(many=True, read_only=True)
    values = serializers.SerializerMethodField()

    class Meta(DocumentListSerializer.Meta):
        fields = DocumentListSerializer.Meta.fields + ["error", "values", "fields", "pages"]

    def get_values(self, obj):
        return obj.values()


class TrainingJobSerializer(serializers.ModelSerializer):
    result_model_name = serializers.CharField(source="result_model.name", read_only=True, default=None)

    class Meta:
        model = TrainingJob
        fields = ["id", "status", "model_config", "overrides", "run_name", "init_from", "include_reviewed",
                  "evaluate_test", "activate_on_success", "created_at", "started_at", "finished_at",
                  "run_dir", "metrics", "result_model", "result_model_name", "error"]
        read_only_fields = ["status", "created_at", "started_at", "finished_at", "run_dir", "metrics",
                            "result_model", "error"]
