from django.urls import path
from .views import Register,loginView,LogoutView,ForgotPasswordView,ResetPasswordView

urlpatterns = [
    path('register',Register.as_view()),
    path('login',loginView.as_view()),
    path('logout',LogoutView.as_view()),
    path('forgot-password/', ForgotPasswordView.as_view(), name='forgot-password'),
    path('reset-password/', ResetPasswordView.as_view(), name='reset-password'),

]