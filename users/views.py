from django.shortcuts import render
from django.core.mail import send_mail
from django.utils import timezone
from rest_framework import status
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.exceptions import AuthenticationFailed, NotFound
from .serializers import UserSerializer, ResetPasswordSerializer
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework.exceptions import AuthenticationFailed
from .models import User
import jwt, datetime
import random

class Register(APIView):
    def post(self, request):
        serializer = UserSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(serializer.data)


class loginView(APIView):
    def post(self, request):
        email = request.data.get('email')
        password = request.data.get('password')

        user = User.objects.filter(email=email).first()
        if not user:
            raise AuthenticationFailed('User not found')
        if not user.check_password(password):
            raise AuthenticationFailed('Incorrect password')

        refresh = RefreshToken.for_user(user)

        return Response({
            'id': user.id,
            'name': user.name,
            'refresh': str(refresh),
            'access': str(refresh.access_token),
        })

class UserView(APIView):
    def get(self, request):
        pass


class LogoutView(APIView):
    def post(self, request):
        user_id = request.data.get('userId')
        token = request.data.get('token')
        return Response({
            'message': 'Logged out successfully'
        })


class ForgotPasswordView(APIView):
    def post(self, request):
        email = request.data.get('email')
        user = User.objects.filter(email=email).first()

        if not user:
            raise NotFound('User with this email does not exist')

        # Generate OTP
        otp = random.randint(100000, 999999)

        # Save OTP and current timestamp
        user.otp = otp
        user.otp_created_at = timezone.now()
        user.save()

        # Send OTP to user's email
        send_mail(
            'Password Reset OTP',
            f'Your OTP for password reset is {otp}',
            'Kirithin@gmail.com',  # Replace with your "from" email
            [email],
            fail_silently=False,
        )

        return Response({
            'message': 'OTP sent to your email'
        })


class ResetPasswordView(APIView):
    def post(self, request):
        serializer = ResetPasswordSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        serializer.save()

        return Response({
            'message': 'Password has been reset successfully'
        }, status=status.HTTP_200_OK)