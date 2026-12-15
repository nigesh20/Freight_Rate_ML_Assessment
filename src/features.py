"""
Data cleaning and feature engineering for freight rate prediction.

Key data-quality fixes implemented here:
1. Target outlier filtering (train only): removes ~1.35% corrupted posted_rate rows
   using robust rate-per-mile (RPM) bounds and residual MAD filtering.
2. Poisoned feature removal: drops `quote_signal`, which flips sign across months
   in train-test.csv and degrades to pure N(2.05, 0.22) noise in Aug, Nov, and Dec.
3. Negative weight correction: flips sign-flipped negative weights via abs(weight)
   and adds missingness/sign-flip indicator flags.
4. Daily market_index imputation: imputes missing market_index using the daily
   cross-sectional mean (since market_index is a noisy daily curve, std ~0.025).
5. Unseen-city generalization: combines raw coordinates, route geometry (haversine,
   circuity, bearing), and a smoothed city target encoder with inverse-distance
   spatial KNN fallback for the 8 cities unseen in train-test.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

EARTH_RADIUS_MILES = 3958.8
REFERENCE_DATE = pd.Timestamp("2025-01-01")
EQUIPMENT_TYPES = ("Dry Van", "Flatbed", "Reefer")


def haversine_miles(
    lat1: np.ndarray | pd.Series,
    lon1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lon2: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute great-circle distance in miles between coordinate pairs."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def filter_training_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove corrupted target rows from labeled training data.

    Rows with RPM < 1.0 or RPM > 5.0 (~1.35%) are clear ~0.2x / ~5x label errors.
    We also apply a 4.5-MAD filter within distance-equipment strata to catch any
    remaining ~2.5x corrupted long-haul rates.
    """
    out = df.copy()
    rpm = out["posted_rate"] / out["distance"]
    mask = (rpm >= 1.0) & (rpm <= 5.0)

    # Secondary robust MAD check within (equipment, distance_quartile)
    sub = out.loc[mask].copy()
    sub["_rpm"] = rpm.loc[mask]
    sub["_dist_q"] = pd.qcut(sub["distance"], q=4, labels=False, duplicates="drop")
    med = sub.groupby(["equipment", "_dist_q"])["_rpm"].transform("median")
    mad = (sub["_rpm"] - med).abs().groupby([sub["equipment"], sub["_dist_q"]]).transform("median")
    robust_z = (sub["_rpm"] - med).abs() / np.maximum(1.4826 * mad, 0.15)
    keep_idx = sub.index[robust_z <= 4.5]
    return out.loc[keep_idx].reset_index(drop=True)


class FreightFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Leak-free feature transformer fit on training data and applied to any split.

    Computes:
    - Cleaned weight & market_index (daily mean + global fallback)
    - Route geometry (log/inv/sqrt distance, haversine, circuity, bearing, lat/lon)
    - Calendar & cyclical time features (dow, doy sin/cos, days_since_start)
    - Smoothed city pickup/delivery RPM encodings with spatial KNN fallback
    """

    def __init__(self, smoothing: float = 25.0, knn_k: int = 3):
        self.smoothing = smoothing
        self.knn_k = knn_k

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "FreightFeatureTransformer":
        df = X.copy()
        self.weight_median_ = float(df["weight"].abs().median())
        self.global_mi_median_ = float(df["market_index"].median())

        # City coordinate lookup from training data
        p_coords = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
            columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
        )
        d_coords = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
            columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
        )
        city_coords = pd.concat([p_coords, d_coords]).drop_duplicates("city").set_index("city")
        self.city_coords_ = city_coords

        # Target-encoded city RPM effects (residualized against distance/equipment if y given)
        if y is not None:
            rpm = np.asarray(y, dtype=float)
            self.global_rpm_mean_ = float(np.mean(rpm))
            # Simple smoothed mean RPM per pickup and delivery city
            p_stats = pd.DataFrame({"city": df["pickup"].values, "rpm": rpm}).groupby("city")["rpm"].agg(["count", "mean"])
            d_stats = pd.DataFrame({"city": df["delivery"].values, "rpm": rpm}).groupby("city")["rpm"].agg(["count", "mean"])
            self.pickup_enc_ = (
                (p_stats["count"] * p_stats["mean"] + self.smoothing * self.global_rpm_mean_)
                / (p_stats["count"] + self.smoothing)
            ).to_dict()
            self.delivery_enc_ = (
                (d_stats["count"] * d_stats["mean"] + self.smoothing * self.global_rpm_mean_)
                / (d_stats["count"] + self.smoothing)
            ).to_dict()
        else:
            self.global_rpm_mean_ = 2.18
            self.pickup_enc_ = {}
            self.delivery_enc_ = {}

        # Precompute known city arrays for fast spatial KNN fallback
        known_p = [c for c in self.pickup_enc_ if c in self.city_coords_.index]
        self._known_p_coords = self.city_coords_.loc[known_p, ["lat", "lon"]].values if known_p else np.empty((0, 2))
        self._known_p_vals = np.array([self.pickup_enc_[c] for c in known_p]) if known_p else np.empty(0)

        known_d = [c for c in self.delivery_enc_ if c in self.city_coords_.index]
        self._known_d_coords = self.city_coords_.loc[known_d, ["lat", "lon"]].values if known_d else np.empty((0, 2))
        self._known_d_vals = np.array([self.delivery_enc_[c] for c in known_d]) if known_d else np.empty(0)
        return self

    def _encode_cities_with_knn(
        self,
        cities: pd.Series,
        lats: pd.Series,
        lons: pd.Series,
        enc_map: dict[str, float],
        known_coords: np.ndarray,
        known_vals: np.ndarray,
    ) -> np.ndarray:
        vals = cities.map(enc_map).values.astype(float)
        missing_mask = np.isnan(vals)
        if missing_mask.any() and len(known_coords) > 0:
            miss_idx = np.where(missing_mask)[0]
            for i in miss_idx:
                dists = haversine_miles(
                    lats.iloc[i], lons.iloc[i], known_coords[:, 0], known_coords[:, 1]
                )
                k = min(self.knn_k, len(dists))
                nn_idx = np.argpartition(dists, k - 1)[:k]
                w = 1.0 / np.maximum(dists[nn_idx], 10.0)
                vals[i] = float(np.sum(w * known_vals[nn_idx]) / np.sum(w))
        elif missing_mask.any():
            vals[missing_mask] = self.global_rpm_mean_
        return vals

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        out = pd.DataFrame(index=df.index)

        # 1. Weight cleaning
        w = df["weight"].copy()
        out["weight_missing"] = w.isna().astype(float)
        out["weight_was_neg"] = (w < 0).astype(float)
        w_abs = w.abs().fillna(self.weight_median_)
        out["weight_abs"] = w_abs
        out["weight_k"] = w_abs / 1000.0
        out["is_heavy"] = (w_abs > 38000.0).astype(float)

        # 2. Market index cleaning (daily mean imputation)
        daily_mi = df.groupby("date")["market_index"].transform("mean")
        out["market_index"] = df["market_index"].fillna(daily_mi).fillna(self.global_mi_median_)
        out["market_index_daily"] = daily_mi.fillna(self.global_mi_median_)

        # 3. Distance & route geometry
        dist = df["distance"].astype(float)
        out["distance"] = dist
        out["log_distance"] = np.log(dist)
        out["inv_distance"] = 1.0 / dist
        out["sqrt_distance"] = np.sqrt(dist)

        hav = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
        out["hav_dist"] = hav
        out["circuity"] = dist / np.maximum(hav, 1.0)
        out["pickup_lat"] = df["pickup_lat"].astype(float)
        out["pickup_lon"] = df["pickup_lon"].astype(float)
        out["delivery_lat"] = df["delivery_lat"].astype(float)
        out["delivery_lon"] = df["delivery_lon"].astype(float)
        out["dlat"] = out["delivery_lat"] - out["pickup_lat"]
        out["dlon"] = out["delivery_lon"] - out["pickup_lon"]
        out["abs_dlat"] = out["dlat"].abs()
        out["abs_dlon"] = out["dlon"].abs()
        out["bearing"] = np.arctan2(out["dlon"], out["dlat"])

        # 4. Weight-distance & equipment interactions
        out["weight_per_mile"] = w_abs / dist
        for eq in EQUIPMENT_TYPES:
            out[f"eq_{eq}"] = (df["equipment"] == eq).astype(float)
        out["mi_x_reefer"] = out["market_index_daily"] * out["eq_Reefer"]
        out["mi_x_flatbed"] = out["market_index_daily"] * out["eq_Flatbed"]

        # 5. Calendar & temporal features
        dt = pd.to_datetime(df["date"])
        dow = dt.dt.dayofweek
        doy = dt.dt.dayofyear
        out["dow"] = dow.astype(float)
        out["is_weekend"] = (dow >= 5).astype(float)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
        out["days_since_start"] = (dt - REFERENCE_DATE).dt.days.astype(float)

        # 6. City target encoding with spatial KNN fallback
        out["pickup_rpm_enc"] = self._encode_cities_with_knn(
            df["pickup"], df["pickup_lat"], df["pickup_lon"],
            self.pickup_enc_, self._known_p_coords, self._known_p_vals
        )
        out["delivery_rpm_enc"] = self._encode_cities_with_knn(
            df["delivery"], df["delivery_lat"], df["delivery_lon"],
            self.delivery_enc_, self._known_d_coords, self._known_d_vals
        )
        return out
