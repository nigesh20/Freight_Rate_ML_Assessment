# Freight Rate Prediction Challenge

End-to-end machine learning pipeline for predicting spot truckload freight rates (`posted_rate`) on `validation.csv` (12,000 loads, Nov–Dec 2025) and `december-chart-inputs.csv` (31 daily loads, Dec 2025).

## Project Structure

- `src/features.py` — Data-quality cleaning, target outlier filtering, `quote_signal` removal, route geometry, calendar features, and smoothed city target encoding with spatial KNN fallback.
- `src/models.py` — Baseline (`MeanBaseline`, `RidgeRateModel`) and gradient-boosted models (`HistGBRModel`, `XGBRateModel`, `TreeEnsembleModel`).
- `src/validate.py` — Chronological expanding-window CV (Jul–Oct), 2-month holdout (Sep–Oct), spatial cold-start holdout (8 unseen cities), and `quote_signal` ablation.
- `train_and_predict.py` — Trains the final `TreeEnsembleModel` on all clean `train-test.csv` data and outputs `validation_predictions.csv`, updated `december-chart-inputs.csv`, and charts in `outputs/`.
- `src/build_report.py` — Generates `Freight_Rate_Assessment_Report.pdf`.

## Setup & Run Instructions

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Run validation & model comparison suite
python -m src.validate

# 2. Train final model & generate predictions + charts
python train_and_predict.py

# 3. Build PDF assessment report
python -m src.build_report
```

## Key Findings & Methodology

1. **Poisoned `quote_signal` Trap**: In `train-test.csv`, `quote_signal` has `+0.95` correlation with `RPM` in Jan–Mar/Jun/Sep, `-0.98` (inverted) in Apr/May/Jul/Oct, and `~0.00` (pure Gaussian noise `N(2.05, 0.22)`) in Aug, Nov, and Dec. Dropping `quote_signal` prevents catastrophic generalization collapse.
2. **Data-Quality Fixes**:
   - Filtered `678` corrupted target rows (`1.41%` of `train-test.csv`) with extreme/corrupted `RPM`.
   - Corrected `292` (train) and `145` (val) sign-flipped negative `weight` values via `abs(weight)` with indicator flags.
   - Imputed missing `market_index` (`0.78%` train, `2.08%` val) using daily cross-sectional mean.
   - Handled `8` unseen cities in `validation.csv` (~12% of validation rows) via coordinates, route geometry, and spatial KNN fallback encoding.
3. **Validation Results**:
   - **Expanding-Window Chronological CV (Jul–Oct)**: `TreeEnsemble` achieves **MAE = `$58.13`**, **RMSE = `$84.53`**, **MAPE = `2.44%`**, **R² = `0.9958`** (vs. `MeanBaseline` MAE `$221.64`).
   - **Spatial Cold-Start Holdout (8 unseen cities)**: **MAE = `$71.67`**, **R² = `0.9947`**.
