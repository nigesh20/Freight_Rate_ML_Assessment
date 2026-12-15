"""
Model definitions for freight rate prediction.

Includes:
- MeanBaseline: naive mean RPM * distance
- RidgeRateModel: regularized linear model on engineered features (extrapolates time trend)
- HistGBRModel: scikit-learn HistGradientBoostingRegressor predicting RPM
- XGBRateModel: XGBoost Regressor predicting RPM
- HybridResidualEnsemble: Stage-1 Ridge parametric backbone (capturing smooth
  distance curve + linear time trend) + Stage-2 XGBoost & HistGBR residual
  learners (capturing non-linear spatial, weight, and calendar interactions).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

LINEAR_BACKBONE_COLS = [
    "distance",
    "log_distance",
    "inv_distance",
    "sqrt_distance",
    "weight_k",
    "is_heavy",
    "market_index",
    "market_index_daily",
    "eq_Flatbed",
    "eq_Reefer",
    "mi_x_flatbed",
    "mi_x_reefer",
    "dow_sin",
    "dow_cos",
    "days_since_start",
    "pickup_rpm_enc",
    "delivery_rpm_enc",
]


class MeanBaseline(BaseEstimator, RegressorMixin):
    """Predicts global training mean RPM multiplied by distance."""

    def fit(self, X: pd.DataFrame, y_rpm: np.ndarray) -> "MeanBaseline":
        self.mean_rpm_ = float(np.mean(y_rpm))
        return self

    def predict_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.mean_rpm_, dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_rpm(X) * X["distance"].values


class RidgeRateModel(BaseEstimator, RegressorMixin):
    """Standardized Ridge Regression predicting RPM, multiplied by distance."""

    def __init__(self, alpha: float = 10.0, cols: list[str] | None = None):
        self.alpha = alpha
        self.cols = cols

    def fit(self, X: pd.DataFrame, y_rpm: np.ndarray) -> "RidgeRateModel":
        self.feature_cols_ = self.cols if self.cols is not None else list(X.columns)
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X[self.feature_cols_].values)
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(Xs, y_rpm)
        return self

    def predict_rpm(self, X: pd.DataFrame) -> np.ndarray:
        Xs = self.scaler_.transform(X[self.feature_cols_].values)
        return self.model_.predict(Xs)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_rpm(X) * X["distance"].values


class HistGBRModel(BaseEstimator, RegressorMixin):
    """HistGradientBoostingRegressor predicting RPM, multiplied by distance."""

    def __init__(
        self,
        max_iter: int = 400,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 63,
        min_samples_leaf: int = 30,
        l2_regularization: float = 1.0,
        random_state: int = 42,
    ):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y_rpm: np.ndarray) -> "HistGBRModel":
        self.feature_cols_ = list(X.columns)
        self.model_ = HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=self.random_state,
        )
        self.model_.fit(X[self.feature_cols_].values, y_rpm)
        return self

    def predict_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[self.feature_cols_].values)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_rpm(X) * X["distance"].values


class XGBRateModel(BaseEstimator, RegressorMixin):
    """XGBoost Regressor predicting RPM, multiplied by distance."""

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.04,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 2.0,
        min_child_weight: int = 10,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y_rpm: np.ndarray) -> "XGBRateModel":
        self.feature_cols_ = list(X.columns)
        self.model_ = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            min_child_weight=self.min_child_weight,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model_.fit(X[self.feature_cols_].values, y_rpm)
        return self

    def predict_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X[self.feature_cols_].values)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_rpm(X) * X["distance"].values


class TreeEnsembleModel(BaseEstimator, RegressorMixin):
    """
    Weighted ensemble of HistGradientBoostingRegressor and XGBoost Regressor
    predicting rate-per-mile (RPM), multiplied by distance.

    Combines two distinct GBDT implementations (histogram leaf-wise vs depth-wise)
    for lower variance and strong generalization without runaway linear extrapolation
    on temporal boundaries.
    """

    def __init__(self, hgbr_weight: float = 0.55, random_state: int = 42):
        self.hgbr_weight = hgbr_weight
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y_rpm: np.ndarray) -> "TreeEnsembleModel":
        self.hgbr_ = HistGBRModel(
            max_iter=450,
            learning_rate=0.045,
            max_leaf_nodes=63,
            min_samples_leaf=30,
            l2_regularization=1.5,
            random_state=self.random_state,
        )
        self.xgb_ = XGBRateModel(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.5,
            min_child_weight=12,
            random_state=self.random_state,
        )
        self.hgbr_.fit(X, y_rpm)
        self.xgb_.fit(X, y_rpm)
        return self

    def predict_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return (
            self.hgbr_weight * self.hgbr_.predict_rpm(X)
            + (1.0 - self.hgbr_weight) * self.xgb_.predict_rpm(X)
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_rpm(X) * X["distance"].values
