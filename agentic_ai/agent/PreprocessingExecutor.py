import numpy as np
import pandas as pd
from django.core.files.base import ContentFile
from preprocessing.models import UploadedFile
from statsmodels.stats.outliers_influence import variance_inflation_factor


class PreprocessingExecutor:

    def __init__(self, dataset_uuid, decisions, target_column):
        self.dataset_uuid = dataset_uuid
        self.decisions = decisions
        self.target_column = target_column
        self.dataset = None
        self.dataset_obj = None

    # =========================
    # LOAD DATASET
    # =========================
    def load_dataset(self):
        self.dataset_obj = UploadedFile.objects.get(pk=self.dataset_uuid)
        file_path = self.dataset_obj.file.path

        if file_path.endswith(".csv"):
            self.dataset = pd.read_csv(file_path)
        else:
            self.dataset = pd.read_excel(file_path)

    # =========================
    # 1️⃣ MISSING VALUES
    # =========================
    def apply_missing(self):
        decision = self.decisions.get("missing_strategy", {})

        if not decision.get("apply"):
            return

        for col in self.dataset.columns:
            if self.dataset[col].dtype == "object":
                self.dataset[col].fillna(
                    self.dataset[col].mode()[0], inplace=True
                )
            else:
                self.dataset[col].fillna(
                    self.dataset[col].median(), inplace=True
                )

    # =========================
    # 2️⃣ DUPLICATES
    # =========================
    def apply_duplicates(self):
        decision = self.decisions.get("duplicates", {})

        if decision.get("drop"):
            self.dataset.drop_duplicates(inplace=True)

    # =========================
    # 3️⃣ OUTLIERS (IQR Cap)
    # FIX: Changed from Z-score to IQR capping.
    # Z-score only catches extreme outliers (|z| > 3) and leaves
    # moderate outliers untouched. IQR is the standard robust method
    # that correctly caps all outlier values.
    # =========================
    def apply_outliers(self):
        decision = self.decisions.get("outliers", {})

        if decision.get("method") != "apply":
            return

        numeric_cols = self.dataset.select_dtypes(
            include=["float64", "int64"]
        ).columns

        for col in numeric_cols:
            Q1 = self.dataset[col].quantile(0.25)
            Q3 = self.dataset[col].quantile(0.75)
            IQR = Q3 - Q1

            # Skip constant columns
            if IQR == 0:
                continue

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            # Cap values at IQR bounds instead of dropping
            self.dataset[col] = self.dataset[col].clip(
                lower=lower_bound,
                upper=upper_bound
            )

    # =========================
    # 4️⃣ DATETIME FEATURES
    # =========================
    def apply_datetime_features(self):
        decision = self.decisions.get("datetime_features", {})

        if not decision.get("apply"):
            return

        columns = decision.get("columns", [])

        for col in columns:
            self.dataset[col] = pd.to_datetime(self.dataset[col], errors="coerce")

            self.dataset[f"{col}_year"] = self.dataset[col].dt.year
            self.dataset[f"{col}_month"] = self.dataset[col].dt.month
            self.dataset[f"{col}_day"] = self.dataset[col].dt.day
            self.dataset[f"{col}_weekday"] = self.dataset[col].dt.weekday

            if decision.get("drop_original"):
                self.dataset.drop(columns=[col], inplace=True)

    # =========================
    # 5️⃣ FEATURE ENGINEERING (Placeholder)
    # =========================
    def apply_feature_engineering(self):
        decision = self.decisions.get("feature_engineering", {})

        if not decision.get("enabled"):
            return

        numeric_cols = self.dataset.select_dtypes(
            include=["float64", "int64"]
        ).columns

        if len(numeric_cols) >= 2:
            self.dataset["interaction_feature"] = (
                self.dataset[numeric_cols[0]] *
                self.dataset[numeric_cols[1]]
            )

    # =========================
    # 6️⃣ POLYNOMIAL FEATURES
    # =========================
    def apply_polynomial(self):
        decision = self.decisions.get("polynomial_features", {})

        if not decision.get("apply"):
            return

        from sklearn.preprocessing import PolynomialFeatures

        degree = decision.get("degree", 2)

        numeric_cols = self.dataset.select_dtypes(
            include=["float64", "int64"]
        ).columns

        poly = PolynomialFeatures(degree=degree, include_bias=False)
        poly_data = poly.fit_transform(self.dataset[numeric_cols])

        poly_df = pd.DataFrame(
            poly_data,
            columns=poly.get_feature_names_out(numeric_cols)
        )

        self.dataset = pd.concat(
            [self.dataset.drop(columns=numeric_cols), poly_df],
            axis=1
        )

    # =========================
    # 7️⃣ ENCODING
    # =========================
    def apply_smart_encoding(self, cardinality_threshold=10):
        categorical_cols = self.dataset.select_dtypes(include=["object"]).columns

        for col in categorical_cols:
            unique_count = self.dataset[col].nunique()

            # Low cardinality → One-hot
            if unique_count <= cardinality_threshold:
                dummies = pd.get_dummies(
                    self.dataset[col],
                    prefix=col,
                    drop_first=True
                )
                self.dataset = pd.concat(
                    [self.dataset.drop(columns=[col]), dummies],
                    axis=1
                )

            # High cardinality → Frequency encoding
            else:
                freq = self.dataset[col].value_counts(normalize=True)
                self.dataset[col] = self.dataset[col].map(freq)

    # =========================
    # 8️⃣ SCALING
    # =========================
    def apply_scaling(self):
        decision = self.decisions.get("scaling", {})
        method = decision.get("method")

        if not method:
            return

        numeric_cols = self.dataset.select_dtypes(
            include=["float64", "int64"]
        ).columns

        for col in numeric_cols:
            mean = self.dataset[col].mean()
            std = self.dataset[col].std()

            if std == 0:
                continue

            if method == "standard":
                self.dataset[col] = (
                    self.dataset[col] - mean
                ) / std

            elif method == "robust":
                median = self.dataset[col].median()
                iqr = (
                    self.dataset[col].quantile(0.75)
                    - self.dataset[col].quantile(0.25)
                )
                if iqr == 0:
                    continue
                self.dataset[col] = (
                    self.dataset[col] - median
                ) / iqr

    # =========================
    # SAVE DATASET
    # =========================
    def save_dataset(self):
        csv_bytes = self.dataset.to_csv(index=False).encode("utf-8")

        self.dataset_obj.file.save(
            f"processed_{self.dataset_obj.original_name}",
            ContentFile(csv_bytes),
            save=True
        )

        self.dataset_obj.original_name = (
            f"processed_{self.dataset_obj.original_name}"
        )
        self.dataset_obj.save()

        return self.dataset_obj.file.path

    # =========================
    # VIF
    # =========================
    def apply_vif(self, threshold=10):
        numeric_df = self.dataset.select_dtypes(include=["float64", "int64"])

        if numeric_df.shape[1] < 2:
            return

        while True:
            vif_data = pd.Series(
                [variance_inflation_factor(numeric_df.values, i)
                 for i in range(numeric_df.shape[1])],
                index=numeric_df.columns
            )

            max_vif = vif_data.max()

            if max_vif > threshold:
                drop_col = vif_data.idxmax()
                self.dataset.drop(columns=[drop_col], inplace=True)
                numeric_df = self.dataset.select_dtypes(
                    include=["float64", "int64"]
                )
            else:
                break

    # =========================
    # PROBLEM TYPE DETECTION
    # =========================
    def detect_problem_type(self):
        target = self.dataset[self.target_column]

        if target.dtype == "object":
            return "classification"

        unique_values = target.nunique()

        if unique_values <= 10:
            return "classification"

        return "regression"

    # =========================
    # SKEWNESS HANDLER
    # =========================
    def handle_skewness(self, threshold=1):
        numeric_cols = self.dataset.select_dtypes(
            include=["float64", "int64"]
        ).columns

        for col in numeric_cols:
            skew_value = self.dataset[col].skew()

            if abs(skew_value) > threshold:
                self.dataset[col] = np.log1p(self.dataset[col])

    # =========================
    # MAIN RUNNER
    # FIX: Corrected execution order.
    #
    # OLD (wrong) order:
    #   apply_outliers()      ← only sees raw columns
    #   apply_encoding()      ← creates NEW numeric cols (freq-encoded)
    #   apply_scaling()       ← shifts IQR boundaries
    #
    # NEW (correct) order:
    #   apply_encoding()      ← all numeric cols now exist
    #   apply_outliers()      ← IQR caps ALL numeric cols including encoded ones
    #   apply_scaling()       ← scales already-capped data
    #   apply_vif()           ← runs last after full numeric set is ready
    # =========================
    def run(self):

        self.load_dataset()

        # Protect target column
        if self.target_column not in self.dataset.columns:
            raise ValueError("Target column not found in dataset")

        # Detect problem type
        problem_type = self.detect_problem_type()
        print("Detected problem type:", problem_type)

        # Separate target
        y = self.dataset[self.target_column]
        X = self.dataset.drop(columns=[self.target_column])
        self.dataset = X

        # -----------------------------
        # COMMON PREPROCESSING
        # -----------------------------
        self.apply_missing()
        self.apply_duplicates()
        self.apply_datetime_features()

        # -----------------------------
        # TASK SPECIFIC PREPROCESSING
        # -----------------------------
        if problem_type == "classification":

            print("Running classification preprocessing")

            # Step 1: Encode first so all numeric columns exist
            self.apply_smart_encoding()

            # Step 2: Cap outliers on ALL numeric cols (including newly encoded ones)
            self.apply_outliers()

            # Step 3: Scale after outliers are capped
            self.apply_scaling()

            # Step 4: VIF last, after full numeric set is ready
            self.apply_vif()

        elif problem_type == "regression":

            print("Running regression preprocessing")

            # Step 1: Encode first
            self.apply_smart_encoding()

            # Step 2: Cap outliers on ALL numeric cols
            self.apply_outliers()

            # Step 3: Scale after outliers are capped
            self.apply_scaling()

            # Step 4: VIF
            self.apply_vif()

            # Step 5: Handle skewness last (log transform after scaling)
            self.handle_skewness()

        # -----------------------------
        # ADD TARGET BACK
        # -----------------------------
        self.dataset[self.target_column] = y

        return self.save_dataset()