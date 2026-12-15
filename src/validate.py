"""
Validation suite comparing models across:
1. Expanding-window chronological CV (4 monthly folds: Jul, Aug, Sep, Oct 2025)
2. 2-month chronological holdout (Jan-Aug -> Sep-Oct 2025, matching Nov-Dec horizon)
3. Spatial cold-start holdout (8 held-out cities in Sep-Oct 2025)
4. Ablation: why naive random split + quote_signal is misleading
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from src.features import FreightFeatureTransformer, filter_training_outliers
from src.models import (
    HistGBRModel,
    MeanBaseline,
    RidgeRateModel,
    TreeEnsembleModel,
    XGBRateModel,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1e-6)) * 100.0)
    r2 = r2_score(y_true, y_pred)
    bias = float(np.mean(y_pred - y_true))
    return {"MAE": mae, "RMSE": rmse, "MAPE%": mape, "R2": r2, "Bias": bias}


def get_model_builders():
    return {
        "MeanBaseline": lambda: MeanBaseline(),
        "RidgeBackbone": lambda: RidgeRateModel(alpha=25.0),
        "HistGBR": lambda: HistGBRModel(),
        "XGBoost": lambda: XGBRateModel(),
        "TreeEnsemble": lambda: TreeEnsembleModel(),
    }


def run_expanding_cv(clean_df: pd.DataFrame) -> pd.DataFrame:
    folds = [
        ("2025-07-01", "2025-08-01", "Jul"),
        ("2025-08-01", "2025-09-01", "Aug"),
        ("2025-09-01", "2025-10-01", "Sep"),
        ("2025-10-01", "2025-11-01", "Oct"),
    ]
    rows = []
    for start_val, end_val, label in folds:
        tr = clean_df[clean_df["date"] < start_val].reset_index(drop=True)
        va = clean_df[(clean_df["date"] >= start_val) & (clean_df["date"] < end_val)].reset_index(drop=True)
        y_tr_rpm = (tr["posted_rate"] / tr["distance"]).values
        y_va_rate = va["posted_rate"].values

        feat = FreightFeatureTransformer().fit(tr, y_tr_rpm)
        X_tr = feat.transform(tr)
        X_va = feat.transform(va)

        for name, builder in get_model_builders().items():
            model = builder().fit(X_tr, y_tr_rpm)
            pred = model.predict(X_va)
            m = compute_metrics(y_va_rate, pred)
            m["Fold"] = label
            m["Model"] = name
            rows.append(m)
    return pd.DataFrame(rows)


def run_holdout_and_coldstart(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = clean_df[clean_df["date"] < "2025-09-01"].reset_index(drop=True)
    va = clean_df[clean_df["date"] >= "2025-09-01"].reset_index(drop=True)

    # Spatial cold-start: hold out 8 cities from training to mimic validation.csv
    rng = np.random.default_rng(42)
    all_cities = sorted(set(tr["pickup"]).union(set(tr["delivery"])))
    held_out_cities = set(rng.choice(all_cities, size=8, replace=False))

    tr_spatial = tr[~tr["pickup"].isin(held_out_cities) & ~tr["delivery"].isin(held_out_cities)].reset_index(drop=True)
    va_cold = va[va["pickup"].isin(held_out_cities) | va["delivery"].isin(held_out_cities)].reset_index(drop=True)

    # 1. Standard 2-month chronological holdout
    y_tr_rpm = (tr["posted_rate"] / tr["distance"]).values
    y_va_rate = va["posted_rate"].values
    feat = FreightFeatureTransformer().fit(tr, y_tr_rpm)
    X_tr, X_va = feat.transform(tr), feat.transform(va)

    holdout_rows = []
    for name, builder in get_model_builders().items():
        model = builder().fit(X_tr, y_tr_rpm)
        pred = model.predict(X_va)
        m = compute_metrics(y_va_rate, pred)
        m["Model"] = name
        holdout_rows.append(m)

    # 2. Spatial cold-start holdout
    y_trs_rpm = (tr_spatial["posted_rate"] / tr_spatial["distance"]).values
    y_vac_rate = va_cold["posted_rate"].values
    feat_s = FreightFeatureTransformer().fit(tr_spatial, y_trs_rpm)
    X_trs, X_vac = feat_s.transform(tr_spatial), feat_s.transform(va_cold)

    cold_rows = []
    for name, builder in get_model_builders().items():
        model = builder().fit(X_trs, y_trs_rpm)
        pred = model.predict(X_vac)
        m = compute_metrics(y_vac_rate, pred)
        m["Model"] = name
        cold_rows.append(m)

    return pd.DataFrame(holdout_rows), pd.DataFrame(cold_rows)


def run_quote_signal_ablation(clean_df: pd.DataFrame) -> None:
    """Demonstrates why random split + quote_signal gives illusory accuracy."""
    # Random 5-fold CV (1 fold) WITH quote_signal
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(kf.split(clean_df))
    tr_r, va_r = clean_df.iloc[tr_idx].reset_index(drop=True), clean_df.iloc[va_idx].reset_index(drop=True)
    y_tr_rpm = (tr_r["posted_rate"] / tr_r["distance"]).values
    feat_r = FreightFeatureTransformer().fit(tr_r, y_tr_rpm)
    X_tr_r, X_va_r = feat_r.transform(tr_r), feat_r.transform(va_r)
    X_tr_r["quote_signal"] = tr_r["quote_signal"].values
    X_va_r["quote_signal"] = va_r["quote_signal"].values
    m_rand = XGBRateModel().fit(X_tr_r, y_tr_rpm)
    m1 = compute_metrics(va_r["posted_rate"].values, m_rand.predict(X_va_r))

    # Chronological August holdout (where quote_signal is pure noise, like Nov-Dec)
    tr_a = clean_df[clean_df["date"] < "2025-08-01"].reset_index(drop=True)
    va_a = clean_df[(clean_df["date"] >= "2025-08-01") & (clean_df["date"] < "2025-09-01")].reset_index(drop=True)
    y_tra_rpm = (tr_a["posted_rate"] / tr_a["distance"]).values
    feat_a = FreightFeatureTransformer().fit(tr_a, y_tra_rpm)
    X_tra, X_vaa = feat_a.transform(tr_a), feat_a.transform(va_a)
    X_tra["quote_signal"] = tr_a["quote_signal"].values
    X_vaa["quote_signal"] = va_a["quote_signal"].values
    m_aug = XGBRateModel().fit(X_tra, y_tra_rpm)
    m2 = compute_metrics(va_a["posted_rate"].values, m_aug.predict(X_vaa))

    print("\n=== QUOTE_SIGNAL ABLATION ===")
    print(f"Random split WITH quote_signal       : MAE=${m1['MAE']:.2f}, RMSE=${m1['RMSE']:.2f}, R2={m1['R2']:.5f}")
    print(f"Aug 2025 holdout WITH quote_signal   : MAE=${m2['MAE']:.2f}, RMSE=${m2['RMSE']:.2f}, R2={m2['R2']:.5f}")


def main():
    raw = pd.read_csv("train-test.csv")
    clean = filter_training_outliers(raw)
    print(f"Loaded {len(raw):,} rows -> {len(clean):,} clean rows ({len(raw)-len(clean):,} outliers removed)")

    cv_df = run_expanding_cv(clean)
    print("\n=== 1. EXPANDING-WINDOW CHRONOLOGICAL CV (Mean across Jul, Aug, Sep, Oct) ===")
    summary_cv = cv_df.groupby("Model")[["MAE", "RMSE", "MAPE%", "R2", "Bias"]].mean().sort_values("MAE")
    print(summary_cv.round(4))

    hold_df, cold_df = run_holdout_and_coldstart(clean)
    print("\n=== 2. 2-MONTH CHRONOLOGICAL HOLDOUT (Train Jan-Aug -> Val Sep-Oct) ===")
    print(hold_df.set_index("Model").sort_values("MAE").round(4))

    print("\n=== 3. SPATIAL COLD-START HOLDOUT (8 unseen cities in Sep-Oct) ===")
    print(cold_df.set_index("Model").sort_values("MAE").round(4))

    run_quote_signal_ablation(clean)


if __name__ == "__main__":
    main()
