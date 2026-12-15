"""
Build a clean 3-page PDF report (Freight_Rate_Assessment_Report.pdf)
summarizing data quality findings, validation strategy, model comparison,
and the December 2025 prediction chart.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages


def add_text_page(pdf: PdfPages, title: str, sections: list[tuple[str, str]]) -> None:
    fig = plt.figure(figsize=(8.5, 11), dpi=150)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
    ax.axis("off")

    y = 0.97
    ax.text(0.0, y, title, fontsize=16, fontweight="bold", color="#0f172a", va="top")
    y -= 0.035
    ax.plot([0, 1], [y, y], color="#cbd5e1", linewidth=1.2, transform=ax.transAxes)
    y -= 0.025

    for heading, body in sections:
        ax.text(0.0, y, heading, fontsize=11.5, fontweight="bold", color="#1e40af", va="top")
        y -= 0.026
        ax.text(
            0.0, y, body,
            fontsize=9.3, color="#1e293b", va="top", linespacing=1.42,
            family="sans-serif",
        )
        n_lines = body.count("\n") + 1
        y -= 0.021 * n_lines + 0.022

    pdf.savefig(fig)
    plt.close(fig)


def add_image_page(
    pdf: PdfPages,
    title: str,
    img_paths: list[tuple[str, Path]],
    footer: str = "",
) -> None:
    n = len(img_paths)
    fig = plt.figure(figsize=(8.5, 11), dpi=150)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=14, fontweight="bold", color="#0f172a", y=0.96)

    for idx, (caption, path) in enumerate(img_paths):
        top = 0.88 - idx * (0.80 / n)
        height = (0.72 / n)
        ax = fig.add_axes([0.06, top - height, 0.88, height])
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(caption, fontsize=10.5, fontweight="bold", color="#334155", pad=6)

    if footer:
        fig.text(0.07, 0.04, footer, fontsize=9, color="#334155", va="bottom", linespacing=1.4)

    pdf.savefig(fig)
    plt.close(fig)


def main():
    out_pdf = Path("Freight_Rate_Assessment_Report.pdf")
    with PdfPages(out_pdf) as pdf:
        # Page 1: Methodology & Validation Strategy
        add_text_page(
            pdf,
            "Freight Rate Prediction — Validation & Modeling Report",
            [
                (
                    "1. Validation Split & Anti-Leakage Strategy",
                    "• Temporal Regime: train-test.csv spans Jan 1 – Oct 31, 2025 (48,000 loads), while\n"
                    "  validation.csv spans Nov 1 – Dec 31, 2025 (12,000 loads). Random K-fold splitting leaks\n"
                    "  future market regimes and over-credits unstable signals.\n"
                    "• Expanding-Window Chronological CV: 4 monthly forward folds (Jul, Aug, Sep, Oct)\n"
                    "  trained strictly on prior months, plus a 2-month chronological holdout (Jan–Aug -> Sep–Oct)\n"
                    "  matching the exact 2-month horizon of validation.csv.\n"
                    "• Spatial Cold-Start Holdout: validation.csv introduces 8 unseen cities (~12% of loads).\n"
                    "  We held out 8 cities during Sep–Oct evaluation to verify cold-start generalization."
                ),
                (
                    "2. Key Data-Quality Findings & Remediation",
                    "• Poisoned quote_signal: Correlates +0.95 with RPM in Jan–Mar/Jun/Sep, flips to -0.98\n"
                    "  in Apr/May/Jul/Oct, and degrades to pure N(2.05, 0.22) noise in Aug, Nov, and Dec.\n"
                    "  Dropped completely. Ablation: including it gives illusory $25.88 random-CV MAE\n"
                    "  but collapses to $84.65 MAE on Aug 2025 (vs. $32.78 without it).\n"
                    "• Corrupted Target Outliers: 678 rows (1.41%) in train-test.csv had ~0.2x or ~5x\n"
                    "  corrupted posted_rate; filtered from training using RPM bounds [1.0, 5.0] + 4.5-MAD.\n"
                    "• Sign-Flipped Weights: 292 train / 145 val rows had negative weight (-5k to -47.5k lbs);\n"
                    "  corrected via abs(weight) + indicator flag; missing weights imputed with train median.\n"
                    "• Missing market_index: Imputed via daily cross-sectional mean (daily std ~0.025)."
                ),
                (
                    "3. Model Selection & Validation Results",
                    "• Target Formulation: Predicting rate-per-mile (RPM = posted_rate / distance) and\n"
                    "  multiplying by distance normalizes heteroscedastic variance across 70–3,440 mi hauls.\n"
                    "• Final Model (TreeEnsemble): 55% HistGradientBoosting + 45% XGBoost predicting RPM,\n"
                    "  using route geometry (haversine, circuity, bearing), cyclical calendar features,\n"
                    "  daily market_index, and smoothed city encodings with spatial KNN fallback.\n\n"
                    "  Model                | Expanding CV MAE | RMSE    | MAPE  | R2     | Cold-Start MAE\n"
                    "  -------------------------------------------------------------------------------------\n"
                    "  MeanBaseline         | $221.64          | $331.24 | 9.36% | 0.9401 | $231.50\n"
                    "  RidgeBackbone        |  $92.97          | $128.13 | 3.81% | 0.9900 |  $84.56\n"
                    "  XGBoost              |  $58.80          |  $85.88 | 2.46% | 0.9957 |  $72.47\n"
                    "  TreeEnsemble (Final) |  $58.13          |  $84.53 | 2.44% | 0.9958 |  $71.67\n"
                    "  HistGBR              |  $57.52          |  $83.63 | 2.42% | 0.9959 |  $71.43"
                ),
            ],
        )

        # Page 2: EDA & Data Quality Charts
        add_image_page(
            pdf,
            "Exploratory Data Analysis & Data-Quality Diagnostics",
            [
                ("Regime-Flipping quote_signal Trap (Jan–Dec 2025)", Path("outputs/eda_quote_signal_trap.png")),
                ("Target RPM Outliers & Negative Weight Sign-Flips", Path("outputs/eda_data_quality.png")),
            ],
        )

        # Page 3: Fixed December Prediction Chart
        add_image_page(
            pdf,
            "December 2025 Prediction Chart (Lexington -> Fort Wayne)",
            [
                ("Daily Predicted Freight Rate (360 mi, Dry Van, 32,000 lbs)", Path("outputs/candidate_december.png")),
            ],
            footer=(
                "Summary: Across Dec 1–31, 2025, predicted rates for Lexington -> Fort Wayne range from\n"
                "$809.92 (weekend troughs) to $829.79 (Christmas / mid-week peaks), with a monthly mean of\n"
                "$819.36 — consistent with historical Dry Van 360-mile pricing and daily market_index dynamics."
            ),
        )

    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
