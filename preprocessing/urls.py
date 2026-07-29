from django.urls import path
from .views import UploadFileView, PreprocessFileView, download_csv, AdvancedPreprocessFileView, DataQualityReportView, \
    BaselineModelsView, UserFilesView, FileDetailView

urlpatterns = [
    path('upload/', UploadFileView.as_view(), name='upload-file'),
    path("preprocess/<uuid:pk>/", PreprocessFileView.as_view(), name="preprocess-file"),

    path("advancedPreprocess/<uuid:pk>/", AdvancedPreprocessFileView.as_view(), name="advancedPreprocess-file"),

    path("dataQuality/<uuid:pk>/",DataQualityReportView.as_view(), name="data-quality-report"),

    path("mlmetrics/<uuid:pk>/",BaselineModelsView.as_view(), name="baseline-models"),

    path("my-files/", UserFilesView.as_view(), name="user-files"),

    path("download/<uuid:pk>/", download_csv, name="download-csv"),

    path("files/<uuid:pk>/", FileDetailView.as_view(), name="file-detail"),

]
