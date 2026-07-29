from django.urls import path
from .views import AutoPreprocessAgentView

urlpatterns = [
    path('<uuid:pk>/', AutoPreprocessAgentView.as_view()),
]
