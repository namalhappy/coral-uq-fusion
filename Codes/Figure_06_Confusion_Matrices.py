from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MASTER_DIR = Path(r"Results/MASTER_FINAL_EVALUATION")
CONFUSION_FILE = MASTER_DIR / "Master_Confusion_Matrices.csv"
OVERALL_FILE = MASTER_DIR / "Master_Overall_Metrics.csv"

OUT_DIR = Path(r"Results/Publication_Figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_BASE = OUT_DIR / "Figure_06_Confusion_Matrices"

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
CLASS_DISPLAY = ["Coral", "Brown algae", "Sand"]
PANEL_LABELS = ["(a)", "(b)", "(c)", "(d)"]


def load_data():
    for path in [CONFUSION_FILE, OVERALL_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing file:\n{path}\nRun master_final_evaluation.py first."
            )

    confusion = pd.read_csv(CONFUSION_FILE)
    overall = pd.read_csv(OVERALL_FILE)

    required_confusion = [
        "model",
        "true_class",
        "predicted_class",
        "count",
        "row_percentage",
    ]
    required_overall = [
        "model",
        "pixel_accuracy",
        "mIoU",
        "mDice",
    ]

    missing = [
        c for c in required_confusion
        if c not in confusion.columns
    ]
    if missing:
        raise RuntimeError(f"Missing confusion columns: {missing}")

    missing = [
        c for c in required_overall
        if c not in overall.columns
    ]
    if missing:
        raise RuntimeError(f"Missing overall columns: {missing}")

    confusion = confusion[
        confusion["model"].isin(METHOD_ORDER)
    ].copy()
    overall = overall[
        overall["model"].isin(METHOD_ORDER)
    ].copy()

    for method in METHOD_ORDER:
        sub = confusion[confusion["model"] == method]

        if len(sub) != NUM_EXPECTED_CELLS:
            raise RuntimeError(
                f"{method}: expected {NUM_EXPECTED_CELLS} confusion cells, "
                f"found {len(sub)}"
            )

        true_classes = set(sub["true_class"])
        pred_classes = set(sub["predicted_class"])

        if true_classes != set(CLASS_ORDER):
            raise RuntimeError(
                f"{method}: unexpected true classes {true_classes}"
            )

        if pred_classes != set(CLASS_ORDER):
            raise RuntimeError(
                f"{method}: unexpected predicted classes {pred_classes}"
            )

    return confusion, overall


def matrix_for_method(df, method):
    sub = df[df["model"] == method].copy()

    matrix = (
        sub.pivot(
            index="true_class",
            columns="predicted_class",
            values="row_percentage",
        )
        .reindex(index=CLASS_ORDER, columns=CLASS_ORDER)
        .to_numpy(dtype=float)
    )

    row_sums = matrix.sum(axis=1)

    if not np.allclose(row_sums, 100.0, atol=0.05):
        raise RuntimeError(
            f"{method}: rows do not sum to 100%: {row_sums}"
        )

    return matrix


def main():
    confusion, overall = load_data()

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10.8, 9.0),
        sharex=True,
        sharey=True,
    )

    im = None

    for idx, (ax, method) in enumerate(
        zip(axes.flat, METHOD_ORDER)
    ):
        matrix = matrix_for_method(confusion, method)

        im = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=100,
            interpolation="nearest",
            aspect="equal",
        )

        metric_row = overall[
            overall["model"] == method
        ].iloc[0]

        ax.set_title(
            f"{PANEL_LABELS[idx]} {DISPLAY_NAMES[method]}\n"
            f"mIoU = {metric_row['mIoU']:.3f}",
            loc="left",
            pad=10,
        )

        ax.set_xticks(np.arange(len(CLASS_ORDER)))
        ax.set_yticks(np.arange(len(CLASS_ORDER)))
        ax.set_xticklabels(CLASS_DISPLAY)
        ax.set_yticklabels(CLASS_DISPLAY)

        for i in range(len(CLASS_ORDER)):
            for j in range(len(CLASS_ORDER)):
                value = matrix[i, j]
                color = "white" if value >= 50 else "black"

                ax.text(
                    j,
                    i,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=FONT_SIZE - 1,
                    fontweight="bold" if i == j else "normal",
                )

        ax.set_xticks(
            np.arange(-0.5, len(CLASS_ORDER), 1),
            minor=True,
        )
        ax.set_yticks(
            np.arange(-0.5, len(CLASS_ORDER), 1),
            minor=True,
        )

        ax.grid(
            which="minor",
            color="white",
            linewidth=1.5,
        )
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="both", length=0)

        for spine in ax.spines.values():
            spine.set_visible(False)

    axes[0, 0].set_ylabel("Ground-truth class")
    axes[1, 0].set_ylabel("Ground-truth class")

    axes[1, 0].set_xlabel("Predicted class")
    axes[1, 1].set_xlabel("Predicted class")

    cbar_ax = fig.add_axes([0.91, 0.18, 0.018, 0.64])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Ground-truth pixels (%)", rotation=270, labelpad=24)
    cbar.set_ticks([0, 20, 40, 60, 80, 100])
    cbar.ax.set_yticklabels(
        ["0", "20", "40", "60", "80", "100"]
    )
    cbar.outline.set_linewidth(0.7)

    fig.subplots_adjust(
        left=0.11,
        right=0.88,
        bottom=0.10,
        top=0.96,
        wspace=0.20,
        hspace=0.25,
    )

    for ext in [".png", ".pdf", ".svg"]:
        kwargs = {
            "bbox_inches": "tight",
            "facecolor": "white",
        }
        if ext == ".png":
            kwargs["dpi"] = DPI

        fig.savefig(
            OUT_BASE.with_suffix(ext),
            **kwargs,
        )

    plt.close(fig)

    print("Figure 6 created successfully.")
    print(f"PNG: {OUT_BASE.with_suffix('.png')}")
    print(f"PDF: {OUT_BASE.with_suffix('.pdf')}")
    print(f"SVG: {OUT_BASE.with_suffix('.svg')}")

    print("\nConfusion matrices used")

    for method in METHOD_ORDER:
        matrix = matrix_for_method(confusion, method)
        metric_row = overall[
            overall["model"] == method
        ].iloc[0]

        print(
            f"\n{DISPLAY_NAMES[method]} "
            f"(mIoU={metric_row['mIoU']:.4f})"
        )

        for i, class_name in enumerate(CLASS_DISPLAY):
            values = " | ".join(
                f"{CLASS_DISPLAY[j]}={matrix[i, j]:.2f}%"
                for j in range(len(CLASS_ORDER))
            )
            print(f"True {class_name:<12}: {values}")


NUM_EXPECTED_CELLS = len(CLASS_ORDER) ** 2


if __name__ == "__main__":
    main()