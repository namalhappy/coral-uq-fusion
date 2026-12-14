from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


MASTER_DIR = Path(r"Results/MASTER_FINAL_EVALUATION")
METRICS_FILE = MASTER_DIR / "Master_Per_Image_Metrics.csv"
MANIFEST_FILE = MASTER_DIR / "Master_Test_Set_Manifest.csv"
PRED_DIR = MASTER_DIR / "predictions"

OUT_DIR = Path(r"Results/Publication_Figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_BASE = OUT_DIR / "Figure_07_Qualitative_Segmentation"

DPI = 600
FONT_SIZE = 15
IMAGE_SIZE = 512

CLASS_NAMES = ["Coral", "Brown algae", "Sand"]
CLASS_COLORS = np.array([
    [231, 111, 81],
    [112, 84, 62],
    [233, 196, 106],
], dtype=np.uint8)

IGNORE_COLOR = np.array([235, 235, 235], dtype=np.uint8)

COLUMN_TITLES = [
    "RGB image",
    "Ground truth",
    "U-Net–ResNet34",
    "DINOv3",
    "Equal fusion",
    "UQ fusion",
]


def zone_display_name(zone):
    z = str(zone).lower()

    if "brown" in z:
        return "Brown-algae zone"
    if "mixed" in z:
        return "Mixed zone"
    if "coral" in z:
        return "Coral zone"

    return str(zone).replace("_", " ")


def zone_sort_key(zone):
    z = str(zone).lower()

    if "brown" in z:
        return 0
    if "coral" in z:
        return 1
    if "mixed" in z:
        return 2

    return 99


def load_data():
    for path in [METRICS_FILE, MANIFEST_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing master file:\n{path}\n"
                "Run master_final_evaluation.py first."
            )

    metrics = pd.read_csv(METRICS_FILE)
    manifest = pd.read_csv(MANIFEST_FILE)

    required_metrics = [
        "sample_id",
        "zone",
        "resnet34_mIoU",
        "dinov3_mIoU",
        "equal_fusion_mIoU",
        "uq_fusion_mIoU",
    ]

    missing = [c for c in required_metrics if c not in metrics.columns]
    if missing:
        raise RuntimeError(f"Missing metric columns: {missing}")

    if "image" not in manifest.columns:
        raise RuntimeError("Master test manifest has no 'image' column.")

    df = metrics.merge(
        manifest[["sample_id", "image"]],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )

    if df["image"].isna().any():
        raise RuntimeError("Some test samples could not be linked to RGB images.")

    return df


# Frozen to the original publication selection (not reselected on a new GPU).
PUBLICATION_CASE_IDS = ("BA_tile_0025", "CO_tile_0019", "MX_tile_0086")


def select_representative_cases(df):
    selected = []
    for sid in PUBLICATION_CASE_IDS:
        matches = df[df["sample_id"] == sid]
        if len(matches) != 1:
            raise RuntimeError(f"Expected exactly one held-out case {sid}")
        row = matches.iloc[0].copy()
        group = df[df["zone"] == row["zone"]]
        median = group["uq_fusion_mIoU"].median()
        row["zone_median_uq_mIoU"] = median
        row["distance_to_median"] = abs(row["uq_fusion_mIoU"] - median)
        selected.append(row)
    selected = pd.DataFrame(selected)
    if selected["zone"].nunique() != 3:
        raise RuntimeError("Publication cases must represent three distinct zones")
    selected.to_csv(OUT_DIR / "Figure_07_Selected_Cases.csv", index=False)
    return selected


def load_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Could not read RGB image:\n{path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )

    return image


def colorize(mask, valid=None):
    rgb = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8,
    )

    for c in range(3):
        rgb[mask == c] = CLASS_COLORS[c]

    if valid is not None:
        rgb[~valid] = IGNORE_COLOR

    return rgb


def load_predictions(sample_id):
    path = PRED_DIR / f"{sample_id}.npz"

    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file:\n{path}")

    data = np.load(path)

    required = [
        "target",
        "valid",
        "resnet_prob",
        "dino_prob",
        "equal_prob",
        "uq_prob",
    ]

    missing = [key for key in required if key not in data.files]
    if missing:
        raise RuntimeError(
            f"{sample_id}: missing prediction arrays {missing}"
        )

    target = data["target"]
    valid = data["valid"].astype(bool)

    predictions = {
        "ResNet34": data["resnet_prob"].argmax(axis=0),
        "DINOv3": data["dino_prob"].argmax(axis=0),
        "Equal fusion": data["equal_prob"].argmax(axis=0),
        "UQ fusion": data["uq_prob"].argmax(axis=0),
    }

    return target, valid, predictions


def add_panel_label(ax, label):
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZE - 2,
        fontweight="bold",
        color="white",
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "black",
            "edgecolor": "none",
            "alpha": 0.65,
        },
    )


def main():
    df = load_data()
    selected = select_representative_cases(df)

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    n_rows = len(selected)
    n_cols = len(COLUMN_TITLES)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16.0, 8.2),
    )

    panel_number = 0

    for row_idx, (_, row) in enumerate(selected.iterrows()):
        sid = row["sample_id"]
        rgb = load_rgb(row["image"])
        target, valid, preds = load_predictions(sid)

        panels = [
            rgb,
            colorize(target, valid),
            colorize(preds["ResNet34"], valid),
            colorize(preds["DINOv3"], valid),
            colorize(preds["Equal fusion"], valid),
            colorize(preds["UQ fusion"], valid),
        ]

        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            panel_label = f"({chr(ord('a') + panel_number)})"
            add_panel_label(ax, panel_label)
            panel_number += 1

            if row_idx == 0:
                ax.set_title(
                    COLUMN_TITLES[col_idx],
                    pad=10,
                    fontweight="bold",
                )

        axes[row_idx, 0].set_ylabel(
            zone_display_name(row["zone"]),
            fontsize=FONT_SIZE,
            fontweight="bold",
            rotation=90,
            labelpad=12,
        )

        uq_value = row["uq_fusion_mIoU"]
        median_value = row["zone_median_uq_mIoU"]

        axes[row_idx, -1].text(
            0.98,
            0.02,
            f"mIoU = {uq_value:.3f}",
            transform=axes[row_idx, -1].transAxes,
            ha="right",
            va="bottom",
            fontsize=FONT_SIZE - 3,
            color="white",
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "black",
                "edgecolor": "none",
                "alpha": 0.65,
            },
        )

        print(
            f"{zone_display_name(row['zone']):<18} "
            f"{sid:<18} "
            f"UQ mIoU={uq_value:.4f} | "
            f"zone median={median_value:.4f}"
        )

    legend_handles = [
        Patch(
            facecolor=CLASS_COLORS[i] / 255.0,
            edgecolor="none",
            label=CLASS_NAMES[i],
        )
        for i in range(3)
    ]

    legend_handles.append(
        Patch(
            facecolor=IGNORE_COLOR / 255.0,
            edgecolor="none",
            label="Ignored annotation",
        )
    )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        frameon=False,
        fontsize=FONT_SIZE - 1,
        handlelength=1.4,
        columnspacing=2.0,
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.995,
        top=0.93,
        bottom=0.10,
        wspace=0.025,
        hspace=0.055,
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

    print("\nFigure 7 created successfully.")
    print(f"PNG: {OUT_BASE.with_suffix('.png')}")
    print(f"PDF: {OUT_BASE.with_suffix('.pdf')}")
    print(f"SVG: {OUT_BASE.with_suffix('.svg')}")
    print(
        "Selection record: "
        f"{OUT_DIR / 'Figure_07_Selected_Cases.csv'}"
    )


if __name__ == "__main__":
    main()