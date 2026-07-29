from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.test import APIRequestFactory

from preprocessing.views import DataQualityReportView
from preprocessing.models import UploadedFile  # adjust to your model
from agentic_ai.agent.controler import PreprocessingAgent


import pandas as pd


from agentic_ai.agent.PreprocessingExecutor import PreprocessingExecutor

class AutoPreprocessAgentView(APIView):
    def get(self, request, pk):

        factory = APIRequestFactory()
        fake_request = factory.get(
            "/dummy",
            {"target": request.GET.get("target")}
        )

        report_response = DataQualityReportView().get(fake_request, pk)
        report = report_response.data

        target_column = request.GET.get("target")

        agent = PreprocessingAgent(report)
        decisions = agent.run()

        # pass target to executor
        executor = PreprocessingExecutor(pk, decisions, target_column)

        processed_path = executor.run()

        return Response({
            "data_quality_report": report,
            "agent_decisions": decisions,
            "processed_dataset_path": processed_path
        })