from rest_framework import serializers
from .models import UploadedFile

class UploadedFileSerializer(serializers.ModelSerializer):
    class Meta:
        model = UploadedFile
        fields = ["id", "file", "original_name", "uploaded_at"]
        read_only_fields = ["id", "uploaded_at"]
