import io
import os
import numpy as np
import pandas as pd
from rest_framework import status
from rest_framework.utils import json
from scipy import stats
from django.core.files.base import ContentFile
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404
from rest_framework.views import APIView
from rest_framework.response import Response
from .models import UploadedFile
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import PolynomialFeatures
# model pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVR
from sklearn.metrics import classification_report
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
# For Authentication
from rest_framework.permissions import IsAuthenticated
from rest_framework_simplejwt.authentication import JWTAuthentication

from django.shortcuts import get_object_or_404
from .models import UploadedFile
import math



class UploadFileView(APIView):
    authentication_classes = [JWTAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request):
        file_obj = request.FILES.get("file")
        if not file_obj:
            return Response({"error": "No file uploaded"}, status=400)

        try:
            uploaded = UploadedFile.objects.create(
                file=ContentFile(file_obj.read(), name=file_obj.name),
                original_name=file_obj.name,
                user=request.user
            )

            # Load into pandas
            if file_obj.name.endswith(".csv"):
                df = pd.read_csv(uploaded.file)
            elif file_obj.name.endswith(".xlsx"):
                df = pd.read_excel(uploaded.file)
            else:
                return Response({"error": "Unsupported file type"}, status=400)

            # Clean invalid float values
            df = df.replace([pd.NA, pd.NaT, np.inf, -np.inf], None)
            df = df.where(pd.notnull(df), None)

            preview = df.head(5).to_dict(orient="records")

            return Response({
                "id": str(uploaded.id),
                "user_id": request.user.id,
                "columns": list(df.columns),
                "preview": preview
            }, status=200)

        except Exception as e:
            return Response({"error": str(e)}, status=400)



class UserFilesView(APIView):
    authentication_classes = [JWTAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request):
        files = UploadedFile.objects.filter(user=request.user).order_by("-uploaded_at")
        data = [
            {
                "id": str(f.id),
                "original_name": f.original_name,
                "uploaded_at": f.uploaded_at
            }
            for f in files
        ]
        return Response(data, status=200)



class PreprocessFileView(APIView):
    def post(self, request, pk):
        try:
            uploaded = UploadedFile.objects.get(pk=pk)
        except UploadedFile.DoesNotExist:
            return Response({"error": "File not found"}, status=404)

        # Load DataFrame
        file_path = uploaded.file.path
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
            ext = ".csv"
        else:
            df = pd.read_excel(file_path)
            ext = ".xlsx"

        opts = request.data

        # 1. Drop specific columns/rows
        if "drop_columns" in opts:
            df = df.drop(columns=opts["drop_columns"], errors="ignore")
        if "drop_rows" in opts:
            df = df.drop(index=opts["drop_rows"], errors="ignore")

        # 2. Remove duplicates
        if opts.get("remove_duplicates", False):
            df = df.drop_duplicates()

        # 3. Handle missing values
        handle_missing = opts.get("handle_missing", None)
        if handle_missing == "drop":
            df = df.dropna()
        elif handle_missing == "mean":
            df = df.fillna(df.mean(numeric_only=True))
        elif handle_missing == "median":
            df = df.fillna(df.median(numeric_only=True))
        elif handle_missing == "mode":
            try:
                mode_vals = df.mode().iloc[0]
                df = df.fillna(mode_vals)
            except Exception:
                pass

        # 4. Handle outliers
        handle_outliers = opts.get("handle_outliers", None)
        if handle_outliers == "iqr":
            try:
                Q1 = df.quantile(0.25, numeric_only=True)
                Q3 = df.quantile(0.75, numeric_only=True)
                IQR = Q3 - Q1
                mask = ~((df.select_dtypes(include=[np.number]) < (Q1 - 1.5 * IQR)) |
                         (df.select_dtypes(include=[np.number]) > (Q3 + 1.5 * IQR))).any(axis=1)
                df = df.loc[mask.index[mask]]
            except Exception:
                pass
        elif handle_outliers == "zscore":
            try:
                num_df = df.select_dtypes(include=[np.number])
                if num_df.shape[1] > 0:
                    z_scores = np.abs(stats.zscore(num_df, nan_policy="omit"))
                    z_scores = np.nan_to_num(z_scores)
                    df = df[(z_scores < 3).all(axis=1)]
            except Exception:
                pass

        # 5. Convert data types
        if opts.get("convert_types", False):
            for col in df.columns:
                if df[col].dtype == object:
                    try:
                        df[col] = pd.to_datetime(df[col], errors="raise")
                    except Exception:
                        try:
                            df[col] = pd.to_numeric(df[col], errors="raise")
                        except Exception:
                            pass  # leave as string

        # 6. Encoding
        encoding = opts.get("encoding", None)
        if encoding and isinstance(encoding, dict):
            method = encoding.get("method", "onehot")
            columns = encoding.get("columns", [])
            valid_cols = [c for c in columns if c in df.columns]
            if valid_cols:
                if method == "onehot":
                    df = pd.get_dummies(df, columns=valid_cols, drop_first=False)
                elif method == "label":
                    le = LabelEncoder()
                    for col in valid_cols:
                        df[col] = le.fit_transform(df[col].astype(str))

        # 7. Scaling
        scaling = opts.get("scaling", None)
        if scaling:
            num_df = df.select_dtypes(include=[np.number])
            if num_df.shape[1] > 0:
                if scaling == "standard":
                    scaler = StandardScaler()
                elif scaling == "minmax":
                    scaler = MinMaxScaler()
                elif scaling == "robust":
                    scaler = RobustScaler()
                else:
                    scaler = StandardScaler()
                df[num_df.columns] = scaler.fit_transform(num_df)

        # 8. Feature selection
        feature_sel = opts.get("feature_selection", None)
        if feature_sel == "variance":
            try:
                selector = VarianceThreshold(threshold=0.0)
                num_df = df.select_dtypes(include=[np.number])
                df = df[num_df.columns[selector.fit(num_df).get_support()]]
            except Exception:
                pass
        elif feature_sel == "correlation":
            try:
                corr = df.corr(numeric_only=True).abs()
                upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
                to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]
                df = df.drop(columns=to_drop, errors="ignore")
            except Exception:
                pass
        elif feature_sel == "pca":
            try:
                num_df = df.select_dtypes(include=[np.number])
                if num_df.shape[0] > 1 and num_df.shape[1] > 0:
                    n_components = min(2, num_df.shape[0], num_df.shape[1])
                    pca = PCA(n_components=n_components)
                    pcs = pca.fit_transform(num_df)
                    df_pca = pd.DataFrame(pcs, columns=[f"PC{i + 1}" for i in range(n_components)])
                    df = pd.concat([df.reset_index(drop=True), df_pca], axis=1)
            except Exception:
                pass

        # Save processed file in DB
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        # ✅ overwrite the same UploadedFile instead of creating a new one
        uploaded.file.save(
            f"processed_{uploaded.original_name}",
            ContentFile(csv_bytes),
            save=True
        )
        uploaded.original_name = f"processed_{uploaded.original_name}"
        uploaded.save()

        preview = (
            df.head(5)
            .replace([pd.NA, pd.NaT, float("inf"), float("-inf")], None)
            .to_dict(orient="records")
        )

        return Response({
            "id": uploaded.id,
            "columns": list(df.columns),
            "preview": preview
        }, status=200)


class AdvancedPreprocessFileView(APIView):
    def post(self, request, pk):
        try:
            uploaded = UploadedFile.objects.get(pk=pk)
        except UploadedFile.DoesNotExist:
            return Response({"error": "File not found"}, status=404)

        # Load DataFrame
        file_path = uploaded.file.path
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)

        opts = request.data

        # === 1. Polynomial & Interaction Features ===
        if "polynomial_features" in opts:
            poly_opts = opts["polynomial_features"]
            degree = poly_opts.get("degree", 2)
            cols = poly_opts.get("columns", df.select_dtypes(include=[np.number]).columns.tolist())
            interaction_only = poly_opts.get("interaction_only", False)

            if cols:
                try:
                    poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)
                    poly_df = poly.fit_transform(df[cols])
                    poly_df = pd.DataFrame(poly_df, columns=poly.get_feature_names_out(cols))
                    df = pd.concat([df.reset_index(drop=True), poly_df.reset_index(drop=True)], axis=1)
                except Exception as e:
                    print("Polynomial feature error:", e)

        # === 2. Binning ===
        binning = opts.get("binning", {})
        for col, bin_opts in binning.items():
            if col not in df.columns:
                continue
            if isinstance(bin_opts, list):
                # Manual bin edges
                try:
                    df[col + "_bin"] = pd.cut(df[col], bins=bin_opts, labels=False, include_lowest=True)
                except Exception:
                    pass
            elif isinstance(bin_opts, dict):
                strategy = bin_opts.get("strategy", "uniform")
                n_bins = bin_opts.get("bins", 4)
                try:
                    if strategy == "uniform":
                        df[col + "_bin"] = pd.cut(df[col], bins=n_bins, labels=False, include_lowest=True)
                    elif strategy == "quantile":
                        df[col + "_bin"] = pd.qcut(df[col], q=n_bins, labels=False, duplicates="drop")
                except Exception:
                    pass

        # === 3. Datetime feature extraction ===
        if "datetime_features" in opts:
            dt_cols = opts["datetime_features"]
            for col in dt_cols:
                if col in df.columns:
                    try:
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                        df[f"{col}_year"] = df[col].dt.year
                        df[f"{col}_month"] = df[col].dt.month
                        df[f"{col}_day"] = df[col].dt.day
                        df[f"{col}_weekday"] = df[col].dt.weekday
                    except Exception as e:
                        print(f"Datetime feature extraction error on {col}:", e)

        # Save processed file
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        # ✅ overwrite the same UploadedFile instead of creating a new one
        uploaded.file.save(
            f"processed_{uploaded.original_name}",
            ContentFile(csv_bytes),
            save=True
        )
        uploaded.original_name = f"processed_{uploaded.original_name}"
        uploaded.save()

        preview = (
            df.head(5)
            .replace([pd.NA, pd.NaT, float("inf"), float("-inf")], None)
            .to_dict(orient="records")
        )

        return Response({
            "id": uploaded.id,
            "columns": list(df.columns),
            "preview": preview
        }, status=200)


def download_csv(request, pk):
    uploaded_file = get_object_or_404(UploadedFile, pk=pk)

    # Read file into pandas DataFrame
    file_data = uploaded_file.file.open("rb").read()
    df = pd.read_csv(io.BytesIO(file_data))

    # Convert DataFrame back to CSV
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)

    # Use actual filename from FileField
    filename = uploaded_file.file.name.split("/")[-1]

    response = HttpResponse(csv_buffer.getvalue(), content_type="text/csv")
    response['Content-Disposition'] = f'attachment; filename="{filename}"'
    return response


class DataQualityReportView(APIView):
    def get(self, request, pk):
        try:
            uploaded = UploadedFile.objects.get(pk=pk)
        except UploadedFile.DoesNotExist:
            return Response({"error": "File not found"}, status=404)

        # --- Load DataFrame ---
        file_path = uploaded.file.path
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)

        report = {}

        # --- Basic Stats ---
        report["rows"] = df.shape[0]
        report["columns"] = df.shape[1]

        # --- Feature Type Detection ---
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        report["numeric_feature_count"] = len(numeric_cols)
        report["categorical_feature_count"] = len(categorical_cols)
        report["datetime_columns"] = datetime_cols

        # --- Missing Values ---
        missing = df.isnull().sum()
        report["missing_values"] = missing[missing > 0].to_dict()
        report["completeness_score"] = round(
            (1 - (missing.sum() / (df.shape[0] * df.shape[1]))) * 100, 2
        )

        # FIX 1: Add missing_percentage (used by ml_encoding and ml_scaling in controller)
        report["missing_percentage"] = round(
            (missing.sum() / (df.shape[0] * df.shape[1])) * 100, 2
        )

        # --- Duplicate Rows ---
        dup_count = df.duplicated().sum()
        report["duplicates"] = int(dup_count)
        report["uniqueness_score"] = round(
            (1 - (dup_count / df.shape[0])) * 100, 2
        )

        # --- Outlier Detection (Z-score) ---
        report["outlier_method"] = "z_score"
        report["outlier_threshold"] = 3

        if len(numeric_cols) > 0:
            z_scores = np.abs(stats.zscore(df[numeric_cols], nan_policy="omit"))
            z_scores = np.nan_to_num(z_scores)
            outlier_rows = (z_scores > 3).any(axis=1).sum()

            report["outliers_detected"] = int(outlier_rows)
            report["outlier_percentage"] = round(
                (outlier_rows / df.shape[0]) * 100, 2
            )

            # FIX 2: Add avg_skew (used by ml_outlier and ml_scaling in controller)
            # Previously defaulted to 0, causing wrong ML model predictions
            report["avg_skew"] = round(
                float(df[numeric_cols].skew().mean()), 4
            )
        else:
            report["outliers_detected"] = 0
            report["outlier_percentage"] = 0.0
            report["avg_skew"] = 0.0

        # --- Validity Checks (negative numeric values) ---
        invalid_counts = {}
        for col in numeric_cols:
            if (df[col] < 0).any():
                invalid_counts[col] = int((df[col] < 0).sum())
        report["invalid_values"] = invalid_counts

        # --- Correlation Analysis ---
        high_corr_pairs = []
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr().abs()

            for i in range(len(corr_matrix.columns)):
                for j in range(i):
                    corr_value = corr_matrix.iloc[i, j]
                    if corr_value > 0.85:
                        high_corr_pairs.append({
                            "feature_1": corr_matrix.columns[i],
                            "feature_2": corr_matrix.columns[j],
                            "correlation": round(float(corr_value), 2)
                        })

        report["high_correlation_pairs"] = high_corr_pairs

        # FIX 3: Add avg_cardinality (used by ml_encoding in controller)
        # Previously defaulted to 0, so ML encoding model got wrong input
        if len(categorical_cols) > 0:
            report["avg_cardinality"] = round(
                float(df[categorical_cols].nunique().mean()), 2
            )
        else:
            report["avg_cardinality"] = 0.0

        # --- Class Balance (optional target column) ---
        target_col = request.GET.get("target")
        if target_col and target_col in df.columns:
            counts = df[target_col].value_counts().to_dict()
            imbalance_ratio = (
                max(counts.values()) / min(counts.values())
                if len(counts) > 1 else 1
            )

            report["class_distribution"] = counts
            report["imbalance_ratio"] = round(imbalance_ratio, 2)

        return Response(report, status=200)



class BaselineModelsView(APIView):
    def post(self, request, pk):
        target_col = request.data.get("target")
        if not target_col:
            return Response({"error": "Target column is required"}, status=400)

        try:
            uploaded = UploadedFile.objects.get(pk=pk)
        except UploadedFile.DoesNotExist:
            return Response({"error": "File not found"}, status=404)

        # Load data
        file_path = uploaded.file.path
        df = pd.read_csv(file_path) if file_path.endswith(".csv") else pd.read_excel(file_path)

        if target_col not in df.columns:
            return Response({"error": f"Target column '{target_col}' not found"}, status=400)

        # Features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Decide task type
        task_type = "regression"
        if y.nunique() <= 20:  # Heuristic: few unique values => classification
            task_type = "classification"


        # Encode target if categorical
        if task_type == "classification" and not pd.api.types.is_numeric_dtype(y):
            y = LabelEncoder().fit_transform(y)

        # Encode categorical features
        X = pd.get_dummies(X, drop_first=True)

        # Impute missing values
        imputer = SimpleImputer(strategy="median")
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        results = {}

        if task_type == "regression":
            models = {
                "LinearRegression": LinearRegression(),
                "DecisionTree": DecisionTreeRegressor(),
                "RandomForest": RandomForestRegressor(),
                "KNN": KNeighborsRegressor(),
                "SVR": SVR()
            }
            for name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    rmse = np.sqrt(mean_squared_error(y_test, preds))
                    results[name] = {
                        "RMSE": rmse,
                        "MAE": mean_absolute_error(y_test, preds),
                        "R2": r2_score(y_test, preds)
                    }
                except Exception as e:
                    results[name] = {"error": str(e)}

        else:  # classification
            models = {
                "LogisticRegression": LogisticRegression(max_iter=1000),
                "DecisionTree": DecisionTreeClassifier(),
                "RandomForest": RandomForestClassifier(),
                "KNN": KNeighborsClassifier(),
                "NaiveBayes": GaussianNB()
            }
            for name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    metrics = {
                        "Accuracy": accuracy_score(y_test, preds),
                        "Precision": precision_score(y_test, preds, average="binary" if len(set(y))==2 else "weighted"),
                        "Recall": recall_score(y_test, preds, average="binary" if len(set(y))==2 else "weighted"),
                        "F1": f1_score(y_test, preds, average="binary" if len(set(y))==2 else "weighted")
                    }
                    # ROC-AUC for binary only
                    if len(set(y)) == 2 and hasattr(model, "predict_proba"):
                        probs = model.predict_proba(X_test)[:, 1]
                        metrics["ROC_AUC"] = roc_auc_score(y_test, probs)
                    results[name] = metrics
                except Exception as e:
                    results[name] = {"error": str(e)}

        return Response(results, status=200)


class FileDetailView(APIView):
    def get(self, request, pk):
        # Get file by ID
        uploaded = get_object_or_404(UploadedFile, pk=pk)
        file_path = uploaded.file.path

        # Read file
        try:
            if file_path.endswith(".csv"):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
        except Exception as e:
            return HttpResponse(
                json.dumps({"error": str(e)}),
                content_type="application/json",
                status=status.HTTP_400_BAD_REQUEST
            )

        # ✅ Clean up all invalid numeric values
        df = df.replace([np.inf, -np.inf], np.nan)

        # ✅ Convert everything to string — safe for JSON
        df = df.astype(str)

        # ✅ Prepare preview (first 10 rows)
        preview = df.head(10).to_dict(orient="records")

        response_data = {
            "id": str(uploaded.id),
            "original_name": uploaded.original_name,
            "columns": list(df.columns),
            "preview": preview
        }

        # ✅ Serialize manually with the built-in `json` (safe)
        response_json = json.dumps(response_data, allow_nan=False)

        return HttpResponse(
            response_json,
            content_type="application/json",
            status=status.HTTP_200_OK
        )