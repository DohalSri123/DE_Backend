from rest_framework import serializers
from .models import User
from django.utils import timezone
from datetime import timedelta


class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ['id', 'username', 'name', 'email', 'password']
        extra_kwargs = {'password': {'write_only': True}}  # Ensure password is write-only

    def create(self, validated_data):
        user = User.objects.create_user(
            username=validated_data['username'],
            name=validated_data['name'],
            email=validated_data['email'],
            password=validated_data['password']
        )
        return user


class ForgotPasswordSerializer(serializers.Serializer):
    email = serializers.EmailField()


class ResetPasswordSerializer(serializers.Serializer):
    email = serializers.EmailField()
    otp = serializers.IntegerField()
    new_password = serializers.CharField(write_only=True)

    def validate(self, data):
        email = data.get('email')
        otp = data.get('otp')
        user = User.objects.filter(email=email).first()

        if not user or user.otp != otp:
            raise serializers.ValidationError('Invalid OTP or email')

        # Check if OTP has expired (valid for 2 minutes)
        if timezone.now() > user.otp_created_at + timedelta(minutes=2):
            raise serializers.ValidationError('OTP has expired')

        return data

    def save(self):
        email = self.validated_data.get('email')
        new_password = self.validated_data.get('new_password')
        user = User.objects.get(email=email)

        # Set the new password
        user.set_password(new_password)

        # Clear the OTP and timestamp
        user.otp = None
        user.otp_created_at = None
        user.save()

        return user