"""
Train final freight rate prediction model on all clean development data
and generate:
1. validation_predictions.csv (12,000 rows matching template)
2. december-chart-inputs.csv (filled predicted_rate column for Dec 1-31, 2025)
3. Diagnostic & December prediction charts in outputs/
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.features import FreightFeatureTransformer, filter_training_outliers
from src.models import TreeEnsembleModel

OUTPUT_DIR = Path("outputs")


def prepare_december_features(
    dec_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Enrich december-chart-inputs.csv with city coordinates and daily market_index
    from validation.csv (Dec 2025) so it matches the full feature schema.
    """
    out = dec_df.copy()
    all_ref = pd.concat(
        [
            train_df[["pickup", "pickup_lat", "pickup_lon"]],
            val_df[["pickup", "pickup_lat", "pickup_lon"]],
        ]
    ).drop_duplicates("pickup").set_index("pickup")

    out["pickup_lat"] = out["pickup"].map(all_ref["pickup_lat"])
    out["pickup_lon"] = out["pickup"].map(all_ref["pickup_lon"])
    out["delivery_lat"] = out["delivery"].map(all_ref["pickup_lat"])
    out["delivery_lon"] = out["delivery"].map(all_ref["pickup_lon"])

    # Daily mean market_index for December 2025 from validation.csv
    dec_daily_mi = val_df.groupby("date")["market_index"].mean()
    out["market_index"] = out["date"].map(dec_daily_mi)
    return out


def plot_december_chart(dec_df: pd.DataFrame, out_path: Path) -> None:
    """Generate the December 2025 prediction chart (Lexington -> Fort Wayne)."""
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    dates = pd.to_datetime(dec_df["date"])
    rates = dec_df["predicted_rate"].values

    ax.plot(dates, rates, marker="o", linewidth=2.2, markersize=5.5, color="#1f6feb", label="Predicted Rate ($)")
    ax.fill_between(dates, rates.min() * 0.985, rates, alpha=0.10, color="#1f6feb")

    # Shade weekends
    for d in dates:
        if d.dayofweek >= 5:
            ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="#94a3b8", alpha=0.14)

    # Annotate Christmas
    xmas = pd.Timestamp("2025-12-25")
    xmas_rate = float(dec_df.loc[dec_df["date"] == "2025-12-25", "predicted_rate"].iloc[0])
    ax.set_ylim(rates.min() - 10, rates.max() + 10)
    ax.annotate(
        f"Christmas\n(${xmas_rate:.2f})",
        xy=(xmas, xmas_rate),
        xytext=(xmas - pd.Timedelta(days=3.5), xmas_rate + 3.2),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        fontsize=9,
        fontweight="bold",
        color="#dc2626",
    )

    ax.set_title(
        "December 2025 Predicted Freight Rate: Lexington -> Fort Wayne (360 mi, Dry Van, 32,000 lbs)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Date (Shaded = Weekends)", fontsize=10)
    ax.set_ylabel("Predicted Rate (USD)", fontsize=10)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_quote_signal_trap(raw_train: pd.DataFrame, val_df: pd.DataFrame, out_path: Path) -> None:
    """Visualize why quote_signal is a regime-flipping / poisoned leakage feature."""
    clean = filter_training_outliers(raw_train)
    clean["rpm"] = clean["posted_rate"] / clean["distance"]
    clean["ym"] = clean["date"].str[:7]

    months = sorted(clean["ym"].unique())
    corrs = [clean.loc[clean["ym"] == m, "rpm"].corr(clean.loc[clean["ym"] == m, "quote_signal"]) for m in months]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    colors = ["#16a34a" if c > 0.5 else ("#dc2626" if c < -0.5 else "#64748b") for c in corrs]
    axes[0].bar(months, corrs, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Monthly Corr(RPM, quote_signal) in train-test.csv", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Pearson Correlation")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].set_ylim(-1.1, 1.1)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel B: Mean quote_signal by equipment across Jan, Apr, Aug (train) and Nov, Dec (val)
    comb = pd.concat([
        clean[["date", "equipment", "quote_signal"]],
        val_df[["date", "equipment", "quote_signal"]],
    ])
    comb["ym"] = comb["date"].str[:7]
    piv = comb.pivot_table(index="ym", columns="equipment", values="quote_signal", aggfunc="mean")
    piv.plot(ax=axes[1], marker="o", linewidth=1.8)
    axes[1].axvline(9.5, color="black", linestyle="--", linewidth=1.2, label="Train | Val Split")
    axes[1].set_title("Mean quote_signal by Equipment (Jan–Dec 2025)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Mean quote_signal")
    axes[1].set_xlabel("Month")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_data_quality(raw_train: pd.DataFrame, out_path: Path) -> None:
    """Visualize RPM target outliers and negative weight sign-flips."""
    rpm = raw_train["posted_rate"] / raw_train["distance"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), dpi=160)

    axes[0].hist(np.clip(rpm, 0, 8), bins=70, color="#2563eb", alpha=0.8, edgecolor="white")
    axes[0].axvline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Clean bounds [1.0, 5.0]")
    axes[0].axvline(5.0, color="#dc2626", linestyle="--", linewidth=1.4)
    axes[0].set_title("Rate-Per-Mile (RPM) Distribution & Corrupted Outliers", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("posted_rate / distance ($/mi, clipped at 8)")
    axes[0].set_ylabel("Load Count")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    w = raw_train["weight"].dropna()
    axes[1].hist(w, bins=60, color="#0d9488", alpha=0.8, edgecolor="white")
    axes[1].axvline(0, color="#dc2626", linestyle="--", linewidth=1.4, label="Zero weight (292 negative rows)")
    axes[1].set_title("Weight Distribution (Sign-Flip Errors < 0)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Weight (lbs)")
    axes[1].set_ylabel("Load Count")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    raw_train = pd.read_csv("train-test.csv")
    val_df = pd.read_csv("validation.csv")
    tmpl_df = pd.read_csv("validation-predictions-template.csv")
    dec_df = pd.read_csv("december-chart-inputs.csv")

    # 1. Clean training data
    clean_train = filter_training_outliers(raw_train)
    y_train_rpm = (clean_train["posted_rate"] / clean_train["distance"]).values

    # 2. Fit feature transformer & final ensemble on all clean data
    feat = FreightFeatureTransformer().fit(clean_train, y_train_rpm)
    X_train = feat.transform(clean_train)
    X_val = feat.transform(val_df)

    model = TreeEnsembleModel().fit(X_train, y_train_rpm)

    # 3. Predict validation.csv and save validation_predictions.csv
    val_preds = np.clip(model.predict(X_val), 50.0, None)
    pred_map = dict(zip(val_df["load_id"], np.round(val_preds, 2)))

    out_val = tmpl_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(pred_map)
    assert out_val["predicted_rate"].isna().sum() == 0, "Missing predictions!"
    assert len(out_val) == 12000, f"Expected 12000 rows, got {len(out_val)}"
    out_val.to_csv("validation_predictions.csv", index=False)
    print(f"Saved validation_predictions.csv ({len(out_val):,} rows, mean=${out_val['predicted_rate'].mean():.2f})")

    # 4. Predict december-chart-inputs.csv
    dec_enriched = prepare_december_features(dec_df, raw_train, val_df)
    X_dec = feat.transform(dec_enriched)
    dec_preds = np.round(np.clip(model.predict(X_dec), 50.0, None), 2)
    dec_out = dec_df.copy()
    dec_out["predicted_rate"] = dec_preds
    dec_out.to_csv("december-chart-inputs.csv", index=False)
    dec_out.to_csv(OUTPUT_DIR / "december_predictions.csv", index=False)
    print(f"Updated december-chart-inputs.csv (31 days, mean=${dec_preds.mean():.2f}, min=${dec_preds.min():.2f}, max=${dec_preds.max():.2f})")

    # 5. Generate charts
    plot_december_chart(dec_out, OUTPUT_DIR / "candidate_december.png")
    plot_quote_signal_trap(raw_train, val_df, OUTPUT_DIR / "eda_quote_signal_trap.png")
    plot_data_quality(raw_train, OUTPUT_DIR / "eda_data_quality.png")
    print("Saved charts to outputs/")


if __name__ == "__main__":
    main()
