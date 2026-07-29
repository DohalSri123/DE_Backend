import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler


class PreprocessingEngine:

    def __init__(self, df, decisions):
        self.df = df.copy()
        self.decisions = decisions

    # -----------------------------------
    # Missing
    # -----------------------------------
    def handle_missing(self):
        strategy = self.decisions.get("missing_strategy", {})

        if strategy.get("apply"):
            for col in strategy.get("columns", []):
                if self.df[col].dtype == "object":
                    self.df[col].fillna(self.df[col].mode()[0], inplace=True)
                else:
                    self.df[col].fillna(self.df[col].median(), inplace=True)

    # -----------------------------------
    # Duplicates
    # -----------------------------------
    def handle_duplicates(self):
        if self.decisions.get("duplicates", {}).get("drop"):
            self.df.drop_duplicates(inplace=True)

    # -----------------------------------
    # Outliers (IQR Capping)
    # -----------------------------------
    def handle_outliers(self):
        if self.decisions.get("outliers", {}).get("method") == "apply":
            numeric_cols = self.df.select_dtypes(include=np.number).columns

            for col in numeric_cols:
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1

                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR

                self.df[col] = np.clip(self.df[col], lower, upper)

    # -----------------------------------
    # Encoding
    # -----------------------------------
    def handle_encoding(self):
        if self.decisions.get("encoding", {}).get("method") == "one_hot":
            categorical_cols = self.df.select_dtypes(include="object").columns
            self.df = pd.get_dummies(self.df, columns=categorical_cols, drop_first=True)

    # -----------------------------------
    # Scaling
    # -----------------------------------
    def handle_scaling(self):
        method = self.decisions.get("scaling", {}).get("method")
        numeric_cols = self.df.select_dtypes(include=np.number).columns

        if method == "standard":
            scaler = StandardScaler()
            self.df[numeric_cols] = scaler.fit_transform(self.df[numeric_cols])

        elif method == "robust":
            scaler = RobustScaler()
            self.df[numeric_cols] = scaler.fit_transform(self.df[numeric_cols])

    # -----------------------------------
    # RUN
    # -----------------------------------
    def run(self):
        self.handle_missing()
        self.handle_duplicates()
        self.handle_outliers()
        self.handle_encoding()
        self.handle_scaling()

        return self.df