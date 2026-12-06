"""Build the result charts shown in README.md from saved outputs (no retraining).

Reads outputs/experiments/*.csv, outputs/metrics/* and the training labels; writes PNGs to docs/images/.

Usage:
    python scripts/make_readme_charts.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make belt_defect importable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve

from belt_defect import config
from belt_defect.preprocessing import load_training_data

OUT_DIR = config.PROJECT_ROOT / "docs" / "images"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#0B6B3A"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def model_comparison():
    """Shuffled-CV F1 vs time-holdout F1 for each model family and the final blend."""
    rows = []
    for name in ["model_comparison.csv", "lightgbm_ensemble_experiments.csv"]:
        text = (config.EXPERIMENTS_DIR / name).read_text().strip().splitlines()
        # model_comparison.csv holds two header blocks; keep every non-header row
        header = text[0].split(",")
        rows += [dict(zip(header, line.split(","))) for line in text if not line.startswith("Model,")]
    df = pd.DataFrame(rows)[["Model", "CV_F1", "Time_F1"]]
    df[["CV_F1", "Time_F1"]] = df[["CV_F1", "Time_F1"]].astype(float)
    labels = {
        "LogReg": "Logistic regression", "RandomForest": "Random forest", "ExtraTrees": "Extra trees",
        "HistGB": "HistGradientBoosting", "XGBoost": "XGBoost", "CatBoost": "CatBoost",
        "LightGBM": "LightGBM", "lgb_base+cat+lr": "Final blend\n(LightGBM + CatBoost + LogReg)",
    }
    df = df[df.Model.isin(labels)].drop_duplicates("Model").set_index("Model").loc[list(labels)]

    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(df))
    h = 0.36
    ax.barh(y - h / 2 - 0.01, df.CV_F1, h, color=BLUE, label="Shuffled 5-fold CV (all 10,000 rows)")
    ax.barh(y + h / 2 + 0.01, df.Time_F1, h, color=ORANGE, label="Time-based holdout (latest 2,000 rows)")
    for i, (cv, tm) in enumerate(zip(df.CV_F1, df.Time_F1)):
        ax.text(cv + 0.005, i - h / 2, f"{cv:.3f}", va="center", fontsize=9, color=INK)
        ax.text(tm + 0.005, i + h / 2, f"{tm:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [labels[m] for m in df.index])
    ax.invert_yaxis()
    ax.set_xlim(0.35, 0.82)
    ax.set_xlabel("F1 score (defect class)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=9)
    ax.set_title("Model families compared: the blend is best on both validation schemes",
                 loc="left", fontsize=12, color=INK, pad=30)
    fig.savefig(OUT_DIR / "model_comparison.png")
    plt.close(fig)


def threshold_and_pr(y, oof):
    """F1 / precision / recall across thresholds, with the chosen threshold marked."""
    metrics = json.loads((config.METRICS_DIR / "oof_metrics.json").read_text())
    precision, recall, thresholds = precision_recall_curve(y, oof)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(thresholds, f1[:-1], color=GREEN, lw=2, label="F1")
    ax.plot(thresholds, precision[:-1], color=BLUE, lw=2, label="Precision")
    ax.plot(thresholds, recall[:-1], color=ORANGE, lw=2, label="Recall")
    t = metrics["threshold"]
    ax.axvline(t, color=MUTED, lw=1, ls="--")
    ax.text(t + 0.01, 0.08, f"chosen threshold {t:.3f}\nF1 {metrics['F1']:.3f} · P {metrics['Precision']:.3f}"
            f" · R {metrics['Recall']:.3f}", fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Decision threshold on blended defect probability")
    ax.set_ylabel("Score (out-of-fold)")
    ax.set_title("Threshold choice: lowest threshold within 0.01 F1 of the best (leans to recall)",
                 loc="left", fontsize=12, color=INK, pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=9)
    fig.savefig(OUT_DIR / "threshold_tradeoff.png")
    plt.close(fig)
    assert abs(f1_score(y, oof >= t) - metrics["F1"]) < 1e-9, "saved OOF probabilities don't match metrics"


def defect_trend(train):
    """Monthly defect rate in training data plus predicted share for the test period."""
    monthly = train.set_index(config.DATE_COLUMN)[config.LABEL_COLUMN].resample("MS").mean() * 100
    test = pd.read_csv(config.TEST_INPUTS_PATH, parse_dates=[config.DATE_COLUMN])
    flags = pd.read_csv(config.SUBMISSION_PATH)
    test = test.merge(flags, on=config.ID_COLUMN)
    test["flag"] = (test[config.TARGET_COLUMN] == "Yes").astype(int)
    test_monthly = test.set_index(config.DATE_COLUMN)["flag"].resample("MS").mean() * 100

    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(monthly.index, monthly.values, color=BLUE, lw=2, marker="o", ms=4, label="Actual defect rate (training)")
    ax.plot(test_monthly.index, test_monthly.values, color=ORANGE, lw=2, marker="o", ms=4,
            label="Share flagged by model (test period)")
    ax.set_ylabel("% of maintenance records")
    ax.set_ylim(bottom=0)
    ax.set_title("Monthly defect rate: the spring 2025 peak is the highest so far", loc="left", fontsize=12,
                 color=INK)
    ax.annotate("late May only\n(200 records)", (test_monthly.index[0], test_monthly.iloc[0]), xytext=(-95, -5),
                textcoords="offset points", fontsize=8, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(OUT_DIR / "defect_trend.png")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = load_training_data(config.TRAIN_PATH)
    y = train[config.LABEL_COLUMN].values
    oof = np.load(config.METRICS_DIR / "oof_probabilities.npy")
    model_comparison()
    threshold_and_pr(y, oof)
    defect_trend(train)
    print(f"Wrote charts to {OUT_DIR}")


if __name__ == "__main__":
    main()
