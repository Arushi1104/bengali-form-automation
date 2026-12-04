import re

from django.core.exceptions import ValidationError as DjangoValidationError
from django.http import FileResponse, HttpResponse
from django.shortcuts import get_object_or_404
from rest_framework import mixins, permissions, status, viewsets
from rest_framework.decorators import action, api_view, permission_classes
from rest_framework.exceptions import ValidationError
from rest_framework.response import Response

from . import services
from .models import Document, ModelVersion, Page, TrainingJob
from .serializers import (DocumentListSerializer, DocumentSerializer, ModelVersionSerializer,
                          TrainingJobSerializer)


def _drf(e: DjangoValidationError):
    return ValidationError({"detail": e.messages})


def uploaded_pages(request) -> list:
    files = request.FILES.getlist("pages")
    if files:
        return files
    numbered = sorted(((int(m.group(1)), f) for k, f in request.FILES.items()
                       if (m := re.fullmatch(r"page_?(\d+)", k))), key=lambda t: t[0])
    return [f for _, f in numbered]


def filter_documents(qs, params):
    st = params.get("status")
    if st:
        qs = qs.filter(status__in=st.split(","))
    q = params.get("q")
    if q:
        qs = qs.filter(external_id__icontains=q)
    if params.get("flagged") in ("1", "true"):
        qs = qs.filter(n_flags__gt=0)
    return qs


class IsStaffOrReadOnly(permissions.BasePermission):
    def has_permission(self, request, view):
        if request.method in permissions.SAFE_METHODS:
            return bool(request.user and request.user.is_authenticated)
        return bool(request.user and request.user.is_staff)


class DocumentViewSet(mixins.ListModelMixin, mixins.RetrieveModelMixin, mixins.DestroyModelMixin,
                      viewsets.GenericViewSet):
    queryset = Document.objects.select_related("model_version", "uploaded_by", "reviewed_by")

    def get_serializer_class(self):
        return DocumentListSerializer if self.action == "list" else DocumentSerializer

    def get_queryset(self):
        qs = super().get_queryset()
        if self.action != "list":
            qs = qs.prefetch_related("pages", "fields")
        return filter_documents(qs, self.request.query_params)

    def create(self, request):
        try:
            doc = services.create_document(uploaded_pages(request), request.data.get("external_id", ""), request.user)
        except DjangoValidationError as e:
            raise _drf(e)
        doc.refresh_from_db()
        return Response(DocumentSerializer(doc, context={"request": request}).data, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=["patch", "post"])
    def fields(self, request, pk=None):
        doc = self.get_object()
        values = request.data.get("values", request.data)
        if not isinstance(values, dict):
            raise ValidationError({"detail": "send {'values': {field: value}}"})
        try:
            changed = services.save_corrections(doc, dict(values))
        except DjangoValidationError as e:
            raise _drf(e)
        doc.refresh_from_db()
        data = DocumentSerializer(doc, context={"request": request}).data
        return Response({"changed": changed, **data})

    @action(detail=True, methods=["post"])
    def approve(self, request, pk=None):
        doc = self.get_object()
        try:
            if isinstance(request.data.get("values"), dict):
                services.save_corrections(doc, request.data["values"])
            services.approve(doc, request.user)
        except DjangoValidationError as e:
            raise _drf(e)
        return Response(DocumentSerializer(doc, context={"request": request}).data)

    @action(detail=True, methods=["post"])
    def reprocess(self, request, pk=None):
        doc = services.requeue(self.get_object())
        return Response(DocumentSerializer(doc, context={"request": request}).data)

    @action(detail=False, methods=["get"])
    def export(self, request):
        headers, rows = services.documents_table(filter_documents(Document.objects.all(), request.query_params))
        kind = request.query_params.get("file", "csv")
        if kind == "xlsx":
            resp = HttpResponse(services.table_to_xlsx(headers, rows),
                                content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            resp["Content-Disposition"] = 'attachment; filename="documents.xlsx"'
            return resp
        if kind == "json":
            return Response([dict(zip(headers, r)) for r in rows])
        resp = HttpResponse(services.table_to_csv(headers, rows), content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = 'attachment; filename="documents.csv"'
        return resp


class ModelVersionViewSet(viewsets.ModelViewSet):
    queryset = ModelVersion.objects.all()
    serializer_class = ModelVersionSerializer
    permission_classes = [IsStaffOrReadOnly]
    http_method_names = ["get", "post", "patch", "delete"]

    def create(self, request):
        try:
            mv = services.register_checkpoint(request.data.get("checkpoint_path", ""), request.data.get("name"),
                                              str(request.data.get("activate", "")).lower() in ("1", "true"),
                                              request.data.get("notes", ""))
        except DjangoValidationError as e:
            raise _drf(e)
        return Response(ModelVersionSerializer(mv).data, status=status.HTTP_201_CREATED)

    def partial_update(self, request, pk=None):
        mv = self.get_object()
        for k in ("name", "notes"):
            if k in request.data:
                setattr(mv, k, request.data[k])
        mv.save()
        return Response(ModelVersionSerializer(mv).data)

    @action(detail=True, methods=["post"])
    def activate(self, request, pk=None):
        mv = self.get_object()
        mv.activate()
        return Response(ModelVersionSerializer(mv).data)

    @action(detail=True, methods=["get"])
    def schema(self, request, pk=None):
        return Response(self.get_object().schema)


class TrainingJobViewSet(mixins.ListModelMixin, mixins.RetrieveModelMixin, mixins.CreateModelMixin,
                         viewsets.GenericViewSet):
    queryset = TrainingJob.objects.select_related("result_model", "init_from")
    serializer_class = TrainingJobSerializer
    permission_classes = [permissions.IsAdminUser]

    def perform_create(self, serializer):
        try:
            services.resolve_model_config(serializer.validated_data["model_config"])
            overrides = services.validate_overrides(serializer.validated_data.get("overrides"))
        except DjangoValidationError as e:
            raise _drf(e)
        serializer.save(created_by=self.request.user, overrides=overrides)

    @action(detail=True, methods=["post"])
    def cancel(self, request, pk=None):
        job = self.get_object()
        if job.status in (TrainingJob.Status.QUEUED, TrainingJob.Status.RUNNING):
            job.status = TrainingJob.Status.CANCELLED
            job.save(update_fields=["status"])
        return Response(TrainingJobSerializer(job).data)

    @action(detail=True, methods=["get"])
    def log(self, request, pk=None):
        lines = min(int(request.query_params.get("lines", 200)), 5000)
        return Response({"status": self.get_object().status, "log": self.get_object().log_tail(lines)})

    @action(detail=False, methods=["get"], url_path="model-configs")
    def model_configs(self, request):
        return Response(services.model_config_choices())


@api_view(["POST"])
@permission_classes([permissions.IsAdminUser])
def dataset_export(request):
    path, n = services.export_dataset()
    return Response({"path": str(path), "documents": n})


@api_view(["GET"])
def active_schema(request):
    mv = services.active_model()
    if not mv:
        return Response({"detail": "no active model"}, status=status.HTTP_404_NOT_FOUND)
    return Response({"model": mv.pk, "model_name": mv.name, **mv.schema})


@api_view(["GET"])
@permission_classes([permissions.AllowAny])
def health(request):
    mv = services.active_model()
    return Response({"status": "ok", "active_model": mv.name if mv else None,
                     "inline_processing": services.fcfg("INLINE"), "documents": services.queue_stats()})


@api_view(["GET"])
def page_image(request, pk):
    page = get_object_or_404(Page, pk=pk)
    return FileResponse(page.image.open("rb"))
