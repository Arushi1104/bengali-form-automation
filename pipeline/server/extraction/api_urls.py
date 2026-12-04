from django.urls import include, path
from rest_framework.authtoken.views import obtain_auth_token
from rest_framework.routers import DefaultRouter

from . import api

router = DefaultRouter()
router.register("documents", api.DocumentViewSet, basename="document")
router.register("models", api.ModelVersionViewSet, basename="modelversion")
router.register("training-jobs", api.TrainingJobViewSet, basename="trainingjob")

urlpatterns = [
    path("health/", api.health, name="api-health"),
    path("auth/token/", obtain_auth_token, name="api-token"),
    path("schema/", api.active_schema, name="api-schema"),
    path("dataset/export/", api.dataset_export, name="api-dataset-export"),
    path("pages/<int:pk>/image/", api.page_image, name="page-image"),
    path("", include(router.urls)),
]
