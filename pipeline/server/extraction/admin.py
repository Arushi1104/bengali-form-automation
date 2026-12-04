from django.contrib import admin

from .models import Document, FieldValue, ModelVersion, Page, TrainingJob


class PageInline(admin.TabularInline):
    model = Page
    extra = 0
    fields = ["number", "image", "parse_status"]


class FieldValueInline(admin.TabularInline):
    model = FieldValue
    extra = 0
    fields = ["key", "page", "type", "value", "predicted", "confidence", "flags", "corrected"]


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ["id", "external_id", "status", "model_version", "n_flags", "created_at", "reviewed_by"]
    list_filter = ["status", "model_version"]
    search_fields = ["external_id"]
    inlines = [PageInline, FieldValueInline]


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display = ["id", "name", "backend", "base_model", "is_active", "created_at"]


@admin.register(TrainingJob)
class TrainingJobAdmin(admin.ModelAdmin):
    list_display = ["id", "run_name", "model_config", "status", "created_at", "finished_at", "result_model"]
    list_filter = ["status"]
