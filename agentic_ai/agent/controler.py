import os
import joblib
import numpy as np


class PreprocessingAgent:
    def __init__(self, report):
        self.report = report
        self.decisions = {}

        # -------------------------------
        # Load ML models
        # -------------------------------
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        MODEL_DIR = os.path.join(BASE_DIR, "models")

        self.scaling_model = joblib.load(os.path.join(MODEL_DIR, "scaling.pkl"))
        self.encoding_model = joblib.load(os.path.join(MODEL_DIR, "encoding.pkl"))
        self.outlier_model = joblib.load(os.path.join(MODEL_DIR, "outlier.pkl"))

    # =========================================================
    # 1️⃣ MISSING VALUES (Rule Based)
    # =========================================================
    def decide_missing_values(self):
        missing_cols = self.report.get("missing_values", {})

        if missing_cols:
            self.decisions["missing_strategy"] = {
                "apply": True,
                "method": "median_or_mode",
                "columns": list(missing_cols.keys()),
                "source": "rule"
            }
        else:
            self.decisions["missing_strategy"] = {
                "apply": False,
                "source": "rule"
            }

    # =========================================================
    # 2️⃣ DUPLICATES (Rule Based)
    # =========================================================
    def decide_duplicates(self):
        duplicates = self.report.get("duplicates", 0)

        self.decisions["duplicates"] = {
            "drop": duplicates > 0,
            "source": "rule"
        }

    # =========================================================
    # 3️⃣ OUTLIERS (Hybrid)
    # =========================================================
    def rule_outlier(self):
        outlier_pct = self.report.get("outlier_percentage", 0)
        return "apply" if outlier_pct > 5 else "ignore"

    def ml_outlier(self):
        rows = self.report.get("rows", 0)
        numeric = self.report.get("numeric_feature_count", 0)
        outlier_pct = self.report.get("outlier_percentage", 0)
        skew = self.report.get("avg_skew", 0)

        features = np.array([[rows, numeric, outlier_pct, skew]])
        prediction = self.outlier_model.predict(features)[0]
        confidence = np.max(self.outlier_model.predict_proba(features))

        return ("apply" if prediction == 1 else "ignore"), confidence

    def decide_outliers(self):
        rule_decision = self.rule_outlier()
        ml_decision, ml_conf = self.ml_outlier()

        if rule_decision == ml_decision:
            final = rule_decision
            source = "rule_and_ml_agree"
        elif ml_conf > 0.75:
            final = ml_decision
            source = "ml_high_confidence"
        else:
            final = rule_decision
            source = "rule_preferred"

        self.decisions["outliers"] = {
            "method": final,
            "rule_decision": rule_decision,
            "ml_decision": ml_decision,
            "ml_confidence": round(float(ml_conf), 3),
            "final_source": source
        }

    # =========================================================
    # 4️⃣ CORRELATION (Rule Based)
    # =========================================================
    def decide_correlation(self):
        self.decisions["correlation_analysis"] = {
            "check": True,
            "threshold": 0.85,
            "action": "suggest_feature_reduction",
            "auto_drop": False,
            "source": "rule"
        }

    # =========================================================
    # 5️⃣ FEATURE ENGINEERING (Rule Based)
    # =========================================================
    def decide_feature_engineering(self):
        self.decisions["feature_engineering"] = {
            "enabled": True,
            "reason": "Structured tabular data detected",
            "source": "rule"
        }

    # =========================================================
    # 6️⃣ DATETIME FEATURES (Rule Based)
    # =========================================================
    def decide_datetime_features(self):
        datetime_cols = self.report.get("datetime_columns", [])

        if datetime_cols:
            self.decisions["datetime_features"] = {
                "apply": True,
                "columns": datetime_cols,
                "extract": ["year", "month", "day", "weekday"],
                "drop_original": True,
                "source": "rule"
            }
        else:
            self.decisions["datetime_features"] = {
                "apply": False,
                "source": "rule"
            }

    # =========================================================
    # 7️⃣ POLYNOMIAL FEATURES (Rule Based)
    # =========================================================
    def decide_polynomial_features(self):
        rows = self.report.get("rows", 0)
        numeric_count = self.report.get("numeric_feature_count", 0)

        if rows > 500 and numeric_count >= 2:
            self.decisions["polynomial_features"] = {
                "apply": False,
                "degree": 2,
                "reason": "Enabled only for linear models",
                "source": "rule"
            }
        else:
            self.decisions["polynomial_features"] = {
                "apply": False,
                "source": "rule"
            }

    # =========================================================
    # 8️⃣ ENCODING (Hybrid)
    # =========================================================
    def rule_encoding(self):
        categorical_count = self.report.get("categorical_feature_count", 0)
        return "one_hot" if categorical_count > 0 else "none"

    def ml_encoding(self):
        rows = self.report.get("rows", 0)
        cat_count = self.report.get("categorical_feature_count", 0)
        cardinality = self.report.get("avg_cardinality", 0)
        missing = self.report.get("missing_percentage", 0)

        features = np.array([[rows, cat_count, cardinality, missing]])
        prediction = self.encoding_model.predict(features)[0]
        confidence = np.max(self.encoding_model.predict_proba(features))

        mapping = {0: "none", 1: "one_hot", 2: "label"}

        return mapping[prediction], confidence

    def decide_encoding(self):
        rule_decision = self.rule_encoding()
        ml_decision, ml_conf = self.ml_encoding()

        if rule_decision == ml_decision:
            final = rule_decision
            source = "rule_and_ml_agree"
        elif ml_conf > 0.75:
            final = ml_decision
            source = "ml_high_confidence"
        else:
            final = rule_decision
            source = "rule_preferred"

        self.decisions["encoding"] = {
            "method": final,
            "rule_decision": rule_decision,
            "ml_decision": ml_decision,
            "ml_confidence": round(float(ml_conf), 3),
            "final_source": source
        }

    # =========================================================
    # 9️⃣ SCALING (Hybrid)
    # =========================================================
    def rule_scaling(self):
        outliers = self.report.get("outlier_percentage", 0)
        numeric_count = self.report.get("numeric_feature_count", 0)

        if numeric_count == 0:
            return "none"

        return "robust" if outliers > 5 else "standard"

    def ml_scaling(self):
        rows = self.report.get("rows", 0)
        missing = self.report.get("missing_percentage", 0)
        outliers = self.report.get("outlier_percentage", 0)
        skew = self.report.get("avg_skew", 0)

        features = np.array([[rows, missing, outliers, skew]])
        prediction = self.scaling_model.predict(features)[0]
        confidence = np.max(self.scaling_model.predict_proba(features))

        mapping = {0: "none", 1: "standard", 2: "robust"}

        return mapping[prediction], confidence

    def decide_scaling(self):
        rule_decision = self.rule_scaling()
        ml_decision, ml_conf = self.ml_scaling()

        if rule_decision == ml_decision:
            final = rule_decision
            source = "rule_and_ml_agree"
        elif ml_conf > 0.75:
            final = ml_decision
            source = "ml_high_confidence"
        else:
            final = rule_decision
            source = "rule_preferred"

        self.decisions["scaling"] = {
            "method": final,
            "rule_decision": rule_decision,
            "ml_decision": ml_decision,
            "ml_confidence": round(float(ml_conf), 3),
            "final_source": source
        }

    # =========================================================
    # 🚀 MAIN RUNNER (ALL INCLUDED)
    # =========================================================
    def run(self):
        self.decide_missing_values()
        self.decide_duplicates()
        self.decide_outliers()
        self.decide_correlation()
        self.decide_feature_engineering()
        self.decide_datetime_features()
        self.decide_polynomial_features()
        self.decide_encoding()
        self.decide_scaling()

        return self.decisions
