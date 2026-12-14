from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MASTER_DIR = Path(r"Results/MASTER_FINAL_EVALUATION")
OVERALL_FILE = MASTER_DIR / "Master_Overall_Metrics.csv"
CLASS_FILE = MASTER_DIR / "Master_Class_Metrics.csv"

OUT_DIR = Path(r"Results/Publication_Figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_BASE = OUT_DIR / "Figure_04_Segmentation_Performance"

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

CLASS_ORDER = ["Coral", "BrownAlgae", "Sand"]
CLASS_DISPLAY = {
    "Coral": "Coral",
    "BrownAlgae": "Brown algae",
    "Sand": "Sand",
}

COLORS = {
    "ResNet34": "#4C78A8",
    "DINOv3": "#59A14F",
    "Equal fusion": "#A7A7A7",
    "UQ fusion": "#E45756",
}


def load_data():
    for path in [OVERALL_FILE, CLASS_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing master evaluation file:\n{path}\n"
                "Run master_final_evaluation.py first."
            )

    overall = pd.read_csv(OVERALL_FILE)
    class_df = pd.read_csv(CLASS_FILE)

    required_overall = ["model", "pixel_accuracy", "mIoU", "mDice"]
    required_class = ["model", "class", "IoU", "Dice", "Precision", "Recall"]

    missing = [c for c in required_overall if c not in overall.columns]
    if missing:
        raise RuntimeError(f"Missing overall columns: {missing}")

    missing = [c for c in required_class if c not in class_df.columns]
    if missing:
        raise RuntimeError(f"Missing class columns: {missing}")

    overall = overall[overall["model"].isin(METHOD_ORDER)].copy()
    class_df = class_df[
        class_df["model"].isin(METHOD_ORDER)
        & class_df["class"].isin(CLASS_ORDER)
    ].copy()

    missing_methods = [
        m for m in METHOD_ORDER
        if m not in set(overall["model"])
    ]
    if missing_methods:
        raise RuntimeError(f"Missing methods: {missing_methods}")

    for method in METHOD_ORDER:
        classes = set(class_df[class_df["model"] == method]["class"])
        missing_classes = [c for c in CLASS_ORDER if c not in classes]
        if missing_classes:
            raise RuntimeError(
                f"{method} missing classes: {missing_classes}"
            )

    overall["model"] = pd.Categorical(
        overall["model"], METHOD_ORDER, ordered=True
    )
    overall = overall.sort_values("model").reset_index(drop=True)

    return overall, class_df


def value_label(ax, x, y, text, dy=0.012):
    ax.text(
        x, y + dy, text,
        ha="center", va="bottom",
        fontsize=FONT_SIZE - 2,
        fontweight="bold",
    )


def main():
    overall, class_df = load_data()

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
        1, 2, figsize=(13.2, 5.3),
        gridspec_kw={"width_ratios": [0.9, 1.35]}
    )

    ax = axes[0]
    x = np.arange(len(METHOD_ORDER))
    miou = overall["mIoU"].to_numpy(dtype=float)

    bars = ax.bar(
        x,
        miou,
        width=0.68,
        color=[COLORS[m] for m in METHOD_ORDER],
        edgecolor="white",
        linewidth=1.0,
    )

    for i, bar in enumerate(bars):
        value_label(
            ax,
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{miou[i]:.3f}",
        )

    ymin = max(0, np.floor((miou.min() - 0.06) * 10) / 10)
    ymax = min(1.0, np.ceil((miou.max() + 0.06) * 10) / 10)

    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Mean intersection over union (mIoU)")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [DISPLAY_NAMES[m] for m in METHOD_ORDER],
        rotation=18,
        ha="right",
    )
    ax.set_title("(a) Overall segmentation performance", loc="left")
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax = axes[1]
    x = np.arange(len(CLASS_ORDER))
    width = 0.19
    offsets = np.linspace(-1.5, 1.5, len(METHOD_ORDER)) * width

    for offset, method in zip(offsets, METHOD_ORDER):
        subset = (
            class_df[class_df["model"] == method]
            .set_index("class")
            .reindex(CLASS_ORDER)
        )
        values = subset["IoU"].to_numpy(dtype=float)

        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.8,
            label=DISPLAY_NAMES[method],
        )

        for bar, value in zip(bars, values):
            if value >= 0.15:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.012,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=FONT_SIZE - 4,
                    rotation=90,
                )

    all_iou = class_df["IoU"].to_numpy(dtype=float)
    ymin = max(0, np.floor((all_iou.min() - 0.08) * 10) / 10)

    ax.set_ylim(ymin, 1.0)
    ax.set_ylabel("Class-wise IoU")
    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_DISPLAY[c] for c in CLASS_ORDER])
    ax.set_title("(b) Class-specific segmentation performance", loc="left")
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.0, 1.17),
        ncol=4,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.3,
        handletextpad=0.4,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.99,
        bottom=0.20,
        top=0.84,
        wspace=0.30,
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

    print("Figure 4 created successfully.")
    print(f"PNG: {OUT_BASE.with_suffix('.png')}")
    print(f"PDF: {OUT_BASE.with_suffix('.pdf')}")
    print(f"SVG: {OUT_BASE.with_suffix('.svg')}")

    print("\nOverall metrics used")
    for _, row in overall.iterrows():
        print(
            f"{DISPLAY_NAMES[str(row['model'])]:<18} "
            f"Acc={row['pixel_accuracy']:.4f} "
            f"mIoU={row['mIoU']:.4f} "
            f"mDice={row['mDice']:.4f}"
        )

    print("\nClass IoU used")
    for method in METHOD_ORDER:
        subset = (
            class_df[class_df["model"] == method]
            .set_index("class")
            .reindex(CLASS_ORDER)
        )
        values = " | ".join(
            f"{CLASS_DISPLAY[c]}={subset.loc[c, 'IoU']:.4f}"
            for c in CLASS_ORDER
        )
        print(f"{DISPLAY_NAMES[method]:<18} {values}")


if __name__ == "__main__":
    main()