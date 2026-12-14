from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MASTER_DIR = Path(r"Results/MASTER_FINAL_EVALUATION")
SUMMARY_FILE = MASTER_DIR / "Master_Uncertainty_Summary.csv"
DECILE_FILE = MASTER_DIR / "Master_Uncertainty_Deciles.csv"

OUT_DIR = Path(r"Results/Publication_Figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_BASE = OUT_DIR / "Figure_05_Uncertainty_Error_Relationship"

DPI = 600
FONT_SIZE = 15

METHOD_ORDER = [
    "ResNet34",
    "DINOv3",
    "Equal fusion",
    "UQ fusion",
]

DISPLAY_NAMES = {
    "ResNet34": "U-Net–ResNet34",
    "DINOv3": "DINOv3",
    "Equal fusion": "Equal fusion",
    "UQ fusion": "UQ fusion",
}

COLORS = {
    "ResNet34": "#4C78A8",
    "DINOv3": "#59A14F",
    "Equal fusion": "#A7A7A7",
    "UQ fusion": "#E45756",
}


def load_data():
    for path in [SUMMARY_FILE, DECILE_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing file:\n{path}\nRun master_final_evaluation.py first."
            )

    summary = pd.read_csv(SUMMARY_FILE)
    deciles = pd.read_csv(DECILE_FILE)

    summary_required = [
        "model", "mean_entropy_correct", "mean_entropy_error",
        "AUROC", "AUPRC", "error_rate",
    ]
    decile_required = [
        "model", "decile", "mean_entropy", "error_rate", "pixel_count",
    ]

    missing = [c for c in summary_required if c not in summary.columns]
    if missing:
        raise RuntimeError(f"Missing summary columns: {missing}")

    missing = [c for c in decile_required if c not in deciles.columns]
    if missing:
        raise RuntimeError(f"Missing decile columns: {missing}")

    summary = summary[summary["model"].isin(METHOD_ORDER)].copy()
    deciles = deciles[deciles["model"].isin(METHOD_ORDER)].copy()

    missing_methods = [
        method for method in METHOD_ORDER
        if method not in set(summary["model"])
    ]
    if missing_methods:
        raise RuntimeError(f"Missing methods: {missing_methods}")

    for method in METHOD_ORDER:
        d = deciles[deciles["model"] == method]
        if len(d) != 10:
            raise RuntimeError(
                f"{method} should have 10 uncertainty deciles, found {len(d)}."
            )

    summary["model"] = pd.Categorical(
        summary["model"], categories=METHOD_ORDER, ordered=True
    )
    summary = summary.sort_values("model").reset_index(drop=True)

    return summary, deciles


def main():
    summary, deciles = load_data()

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "legend.fontsize": FONT_SIZE - 2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(13.5, 5.3),
        gridspec_kw={"width_ratios": [1.0, 1.25]}
    )

    # Panel A: entropy of correct vs incorrect predictions
    ax = axes[0]
    x = np.arange(len(METHOD_ORDER))
    width = 0.34

    correct = summary["mean_entropy_correct"].to_numpy(float)
    error = summary["mean_entropy_error"].to_numpy(float)

    bars_correct = ax.bar(
        x - width / 2,
        correct,
        width,
        color="#D9D9D9",
        edgecolor="black",
        linewidth=0.7,
        label="Correct pixels",
    )
    bars_error = ax.bar(
        x + width / 2,
        error,
        width,
        color=[COLORS[m] for m in METHOD_ORDER],
        edgecolor="black",
        linewidth=0.7,
        label="Incorrect pixels",
    )

    for bars, values in [
        (bars_correct, correct),
        (bars_error, error),
    ]:
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=FONT_SIZE - 3,
            )

    for i, row in summary.iterrows():
        ymax = max(correct[i], error[i])
        ax.text(
            i,
            min(ymax + 0.12, 0.94),
            f"AUROC={row['AUROC']:.2f}",
            ha="center",
            va="bottom",
            fontsize=FONT_SIZE - 3,
            fontweight="bold",
        )

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Normalized predictive entropy")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [DISPLAY_NAMES[m] for m in METHOD_ORDER],
        rotation=18,
        ha="right",
    )
    ax.set_title(
        "(a) Uncertainty of correct and incorrect predictions",
        loc="left",
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.legend(
        loc="upper left",
        frameon=False,
        ncol=1,
    )

    # Panel B: error rate by uncertainty decile
    ax = axes[1]

    for method in METHOD_ORDER:
        d = (
            deciles[deciles["model"] == method]
            .sort_values("decile")
        )

        x_decile = d["decile"].to_numpy(int)
        error_pct = 100 * d["error_rate"].to_numpy(float)

        ax.plot(
            x_decile,
            error_pct,
            marker="o",
            markersize=6,
            linewidth=2.2,
            color=COLORS[method],
            label=DISPLAY_NAMES[method],
        )

    ax.set_xlim(0.7, 10.3)
    ax.set_xticks(np.arange(1, 11))
    ax.set_xlabel("Predictive uncertainty decile")
    ax.set_ylabel("Pixel error rate (%)")
    ax.set_title(
        "(b) Error concentration across uncertainty deciles",
        loc="left",
    )
    ax.grid(
        axis="both",
        linestyle="--",
        linewidth=0.7,
        alpha=0.25,
    )
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.legend(
        loc="upper left",
        frameon=False,
        ncol=1,
    )

    ax.text(
        0.02,
        0.1,
        "Low uncertainty",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FONT_SIZE - 3,
    )
    ax.text(
        0.98,
        0.02,
        "High uncertainty",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=FONT_SIZE - 3,
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.99,
        bottom=0.20,
        top=0.91,
        wspace=0.27,
    )

    for ext in [".png", ".pdf", ".svg"]:
        kwargs = {
            "bbox_inches": "tight",
            "facecolor": "white",
        }
        if ext == ".png":
            kwargs["dpi"] = DPI
        fig.savefig(OUT_BASE.with_suffix(ext), **kwargs)

    plt.close(fig)

    print("Figure 5 created successfully.")
    print(f"PNG: {OUT_BASE.with_suffix('.png')}")
    print(f"PDF: {OUT_BASE.with_suffix('.pdf')}")
    print(f"SVG: {OUT_BASE.with_suffix('.svg')}")

    print("\nUncertainty summary used")
    for _, row in summary.iterrows():
        method = str(row["model"])
        print(
            f"{DISPLAY_NAMES[method]:<18} "
            f"H(correct)={row['mean_entropy_correct']:.4f} | "
            f"H(error)={row['mean_entropy_error']:.4f} | "
            f"AUROC={row['AUROC']:.4f} | "
            f"AUPRC={row['AUPRC']:.4f} | "
            f"Error={100 * row['error_rate']:.2f}%"
        )

    print("\nHighest uncertainty decile")
    for method in METHOD_ORDER:
        row = (
            deciles[
                (deciles["model"] == method)
                & (deciles["decile"] == 10)
            ]
            .iloc[0]
        )
        print(
            f"{DISPLAY_NAMES[method]:<18} "
            f"Entropy={row['mean_entropy']:.4f} | "
            f"Error={100 * row['error_rate']:.2f}%"
        )


if __name__ == "__main__":
    main()