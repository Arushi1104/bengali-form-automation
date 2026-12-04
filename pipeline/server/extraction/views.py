from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError
from django.core.paginator import Paginator
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from . import services
from .api import filter_documents, uploaded_pages
from .models import Document, ModelVersion, TrainingJob


@login_required
def dashboard(request):
    return render(request, "extraction/dashboard.html", {
        "active": services.active_model(), "stats": services.queue_stats(),
        "recent": Document.objects.select_related("model_version")[:10],
        "jobs": TrainingJob.objects.all()[:5],
    })


@login_required
def document_list(request):
    qs = filter_documents(Document.objects.select_related("model_version", "uploaded_by"), request.GET)
    page = Paginator(qs, 50).get_page(request.GET.get("page"))
    return render(request, "extraction/document_list.html", {
        "page": page, "statuses": Document.Status.values, "params": request.GET})


@login_required
def upload(request):
    active = services.active_model()
    if request.method == "POST":
        try:
            doc = services.create_document(uploaded_pages(request), request.POST.get("external_id", "").strip(),
                                           request.user)
            messages.success(request, f"Document #{doc.pk} uploaded" +
                             ("" if services.fcfg("INLINE") else "; it will be processed by the worker."))
            return redirect("document-detail", pk=doc.pk)
        except ValidationError as e:
            messages.error(request, " ".join(e.messages))
    pages = range(1, (active.num_pages if active else 0) + 1)
    return render(request, "extraction/upload.html", {"active": active, "pages": pages})


@login_required
def document_detail(request, pk):
    doc = get_object_or_404(Document.objects.select_related("model_version"), pk=pk)
    if request.method == "POST":
        action = request.POST.get("action", "save")
        try:
            if action == "reprocess":
                services.requeue(doc)
                messages.info(request, "Queued for re-extraction with the active model.")
            else:
                values = {f.key: request.POST.get(f"f_{f.key}", "") for f in doc.fields.all()}
                changed = services.save_corrections(doc, values)
                msg = f"Saved ({changed} change{'s' if changed != 1 else ''})."
                if action == "approve":
                    services.approve(doc, request.user)
                    msg += " Marked as reviewed."
                    nxt = Document.objects.filter(status=Document.Status.EXTRACTED).order_by("created_at").first()
                    messages.success(request, msg)
                    return redirect("document-detail", pk=nxt.pk) if nxt else redirect("document-list")
                messages.success(request, msg)
        except ValidationError as e:
            messages.error(request, " ".join(e.messages))
        return redirect("document-detail", pk=doc.pk)
    fields = list(doc.fields.all())
    if request.GET.get("order") != "form":
        fields.sort(key=lambda f: (not f.flags, f.order))
    return render(request, "extraction/document_detail.html", {
        "doc": doc, "pages": doc.pages.all(), "fields": fields,
        "corrected": sum(f.corrected for f in fields)})


@login_required
def export(request):
    headers, rows = services.documents_table(filter_documents(Document.objects.all(), request.GET))
    if request.GET.get("file") == "xlsx":
        resp = HttpResponse(services.table_to_xlsx(headers, rows),
                            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        resp["Content-Disposition"] = 'attachment; filename="documents.xlsx"'
    else:
        resp = HttpResponse(services.table_to_csv(headers, rows), content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = 'attachment; filename="documents.csv"'
    return resp


@staff_member_required
def model_list(request):
    if request.method == "POST":
        try:
            mv = services.register_checkpoint(request.POST.get("checkpoint_path", "").strip(),
                                              request.POST.get("name") or None, bool(request.POST.get("activate")))
            messages.success(request, f"Registered {mv.name}.")
        except ValidationError as e:
            messages.error(request, " ".join(e.messages))
        return redirect("model-list")
    return render(request, "extraction/model_list.html", {"models": ModelVersion.objects.all()})


@staff_member_required
@require_POST
def model_activate(request, pk):
    mv = get_object_or_404(ModelVersion, pk=pk)
    mv.activate()
    messages.success(request, f"{mv.name} is now the active model.")
    return redirect("model-list")


@staff_member_required
def training_list(request):
    if request.method == "POST":
        try:
            cfg = request.POST.get("model_config", "")
            services.resolve_model_config(cfg)
            init = request.POST.get("init_from")
            job = TrainingJob.objects.create(
                model_config=cfg, overrides=services.validate_overrides(request.POST.get("overrides", "")),
                run_name=request.POST.get("run_name", "").strip(),
                init_from=ModelVersion.objects.filter(pk=init).first() if init else None,
                include_reviewed=bool(request.POST.get("include_reviewed")),
                evaluate_test=bool(request.POST.get("evaluate_test")),
                activate_on_success=bool(request.POST.get("activate_on_success")), created_by=request.user)
            messages.success(request, f"Training job {job.pk} queued; the worker will start it.")
            return redirect("training-detail", pk=job.pk)
        except ValidationError as e:
            messages.error(request, " ".join(e.messages))
    return render(request, "extraction/training_list.html", {
        "jobs": TrainingJob.objects.select_related("result_model")[:100],
        "configs": services.model_config_choices(), "models": ModelVersion.objects.all(),
        "reviewed": Document.objects.filter(status=Document.Status.REVIEWED).count()})


@staff_member_required
def training_detail(request, pk):
    job = get_object_or_404(TrainingJob, pk=pk)
    if request.method == "POST" and job.status in (TrainingJob.Status.QUEUED, TrainingJob.Status.RUNNING):
        job.status = TrainingJob.Status.CANCELLED
        job.save(update_fields=["status"])
        messages.info(request, "Cancellation requested.")
        return redirect("training-detail", pk=pk)
    return render(request, "extraction/training_detail.html", {"job": job, "log": job.log_tail(300)})


@staff_member_required
@require_POST
def dataset_export(request):
    path, n = services.export_dataset()
    messages.success(request, f"Exported {n} reviewed documents to {path}")
    return redirect("training-list")
