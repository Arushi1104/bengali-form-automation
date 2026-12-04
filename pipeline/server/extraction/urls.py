from django.urls import path

from . import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("documents/", views.document_list, name="document-list"),
    path("documents/upload/", views.upload, name="upload"),
    path("documents/export/", views.export, name="export"),
    path("documents/<int:pk>/", views.document_detail, name="document-detail"),
    path("models/", views.model_list, name="model-list"),
    path("models/<int:pk>/activate/", views.model_activate, name="model-activate"),
    path("training/", views.training_list, name="training-list"),
    path("training/<int:pk>/", views.training_detail, name="training-detail"),
    path("training/export-dataset/", views.dataset_export, name="dataset-export"),
]
