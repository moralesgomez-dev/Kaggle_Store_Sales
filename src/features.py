"""
Feature engineering for time series forecasting.
"""
import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "DATA")

holidays = pd.read_csv(os.path.join(DATA_PATH, "holidays_events.csv"))
oil = pd.read_csv(os.path.join(DATA_PATH, "oil.csv"))

holidays["date"] = pd.to_datetime(holidays["date"])
oil["date"] = pd.to_datetime(oil["date"])

class FeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Custom transformer for creating time series features.
    
    Features created:
    - Calendar features (year, month, day, etc.)
    - Lag features (1, 7, 14, 30 days)
    - Rolling statistics (mean, std)
    - Cyclic encoding (sin/cos for seasonality)
    - External factors (oil prices, holidays)
    """
    
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["date"] = pd.to_datetime(X["date"])
        X = X.sort_values("date")

        X["year"] = X["date"].dt.year
        X["month"] = X["date"].dt.month
        X["day"] = X["date"].dt.day
        X["dayofweek"] = X["date"].dt.dayofweek
        X["weekofyear"] = X["date"].dt.isocalendar().week.astype(int)
        X["dayofyear"] = X["date"].dt.dayofyear

        if "sales" in X.columns:
            X["sales_log"] = np.log1p(X["sales"])

            for lag in [1, 7, 14, 30]:
                X[f"lag_{lag}"] = (
                    X.groupby(["store_nbr", "family"])["sales_log"]
                    .shift(lag)
                )

            for window in [7, 14, 30]:
                X[f"roll_mean_{window}"] = (
                    X.groupby(["store_nbr", "family"])["sales_log"]
                    .transform(lambda x: x.rolling(window).mean())
                )
                X[f"roll_std_{window}"] = (
                    X.groupby(["store_nbr", "family"])["sales_log"]
                    .transform(lambda x: x.rolling(window).std())
                )

        X["month_sin"] = np.sin(2 * np.pi * X["month"] / 12)
        X["month_cos"] = np.cos(2 * np.pi * X["month"] / 12)
        
        X["dayofweek_sin"] = np.sin(2 * np.pi * X["dayofweek"] / 7)
        X["dayofweek_cos"] = np.cos(2 * np.pi * X["dayofweek"] / 7)

        oil_resampled = oil.set_index("date").resample("D").ffill()
        X = X.merge(oil_resampled.reset_index(), on="date", how="left")
        X["dcoilwtico"] = X["dcoilwtico"].fillna(method="ffill").fillna(method="bfill")

        holidays_flag = (
            holidays[holidays["transferred"] == False]
            .groupby("date")
            .size()
            .rename("is_holiday")
            .reset_index()
        )
        X = X.merge(holidays_flag, on="date", how="left")
        X["is_holiday"] = X["is_holiday"].fillna(0).astype(int)

        X = X.drop(columns=["date"])

        return X

def make_pipeline(model):
    """
    Create a complete ML pipeline with feature engineering.
    
    Args:
        model: Sklearn-compatible model
        
    Returns:
        Pipeline with feature engineering and model
    """
    cat_cols = ["store_nbr", "family"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        ],
        remainder="passthrough"
    )

    pipe = Pipeline(steps=[
        ("features", FeatureTransformer()),
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe