from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_FILE = Path(
    r"Results/MASTER_FINAL_EVALUATION/Master_Class_Complementarity.csv"
)
OUT_DIR = Path(r"Results/Publication_Figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_BASE = OUT_DIR / "Figure_03_Model_Complementarity"

FONT_SIZE = 15
DPI = 600
CLASS_ORDER = ["Coral", "BrownAlgae", "Sand"]
DISPLAY_NAMES = {
    "Coral": "Coral",
    "BrownAlgae": "Brown algae",
    "Sand": "Sand",
}

COLORS = {
    "both_correct": "#4C78A8",
    "resnet_only": "#F2CF5B",
    "dino_only": "#59A14F",
    "both_wrong": "#D9D9D9",
}

LABELS = {
    "both_correct": "Both correct",
    "resnet_only": "ResNet34 only",
    "dino_only": "DINOv3 only",
    "both_wrong": "Both wrong",
}


def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing master evaluation file:\n{INPUT_FILE}\n"
            "Run master_final_evaluation.py first."
        )

    df = pd.read_csv(INPUT_FILE)
    required = [
        "class",
        "both_correct_percent",
        "resnet_only_percent",
        "dino_only_percent",
        "both_wrong_percent",
        "oracle_recall_percent",
        "pixels",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    df = df.set_index("class").reindex(CLASS_ORDER).reset_index()

    if df["class"].isna().any():
        raise RuntimeError("One or more expected classes are missing.")

    cols = [
        "both_correct_percent",
        "resnet_only_percent",
        "dino_only_percent",
        "both_wrong_percent",
    ]
    totals = df[cols].sum(axis=1)

    if not np.allclose(totals, 100.0, atol=0.05):
        raise RuntimeError(
            "Complementarity percentages do not sum to 100%:\n"
            f"{totals.to_string(index=False)}"
        )

    return df


def format_inside_label(value):
    if value < 2.0:
        return ""
    if value < 10.0:
        return f"{value:.1f}"
    return f"{value:.1f}%"


def main():
    df = load_data()

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE - 2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig, ax = plt.subplots(figsize=(9.2, 4.8))

    y = np.arange(len(df))
    left = np.zeros(len(df))

    components = [
        ("both_correct", "both_correct_percent"),
        ("resnet_only", "resnet_only_percent"),
        ("dino_only", "dino_only_percent"),
        ("both_wrong", "both_wrong_percent"),
    ]

    for key, column in components:
        values = df[column].to_numpy(dtype=float)

        bars = ax.barh(
            y,
            values,
            left=left,
            height=0.58,
            color=COLORS[key],
            edgecolor="white",
            linewidth=1.1,
            label=LABELS[key],
        )

        for i, (bar, value) in enumerate(zip(bars, values)):
            label = format_inside_label(value)
            if not label:
                continue

            x = left[i] + value / 2
            text_color = "white" if key in {"both_correct", "dino_only"} else "black"

            ax.text(
                x,
                bar.get_y() + bar.get_height() / 2,
                label,
                ha="center",
                va="center",
                fontsize=FONT_SIZE - 2,
                color=text_color,
                fontweight="bold",
            )

        left += values

    for i, row in df.iterrows():
        oracle = float(row["oracle_recall_percent"])
        ax.text(
            102.0,
            i,
            f"Oracle\n{oracle:.1f}%",
            ha="left",
            va="center",
            fontsize=FONT_SIZE - 2,
            fontweight="bold",
            linespacing=1.0,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY_NAMES[c] for c in CLASS_ORDER])
    ax.invert_yaxis()

    ax.set_xlim(0, 112)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 20)])
    ax.set_xlabel("Ground-truth pixels")

    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.7,
        alpha=0.25,
        zorder=0,
    )
    ax.set_axisbelow(True)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", width=0.8)

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.16),
        ncol=4,
        frameon=False,
        columnspacing=1.4,
        handlelength=1.4,
        handletextpad=0.5,
    )

    for handle in legend.legend_handles:
        handle.set_linewidth(0)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.91])

    fig.savefig(
        OUT_BASE.with_suffix(".png"),
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        OUT_BASE.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        OUT_BASE.with_suffix(".svg"),
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("Figure 3 created successfully.")
    print(f"PNG: {OUT_BASE.with_suffix('.png')}")
    print(f"PDF: {OUT_BASE.with_suffix('.pdf')}")
    print(f"SVG: {OUT_BASE.with_suffix('.svg')}")

    print("\nValues used")
    for _, row in df.iterrows():
        print(
            f"{DISPLAY_NAMES[row['class']]:<12} | "
            f"Both={row['both_correct_percent']:.2f}% | "
            f"ResNet={row['resnet_only_percent']:.2f}% | "
            f"DINO={row['dino_only_percent']:.2f}% | "
            f"Wrong={row['both_wrong_percent']:.2f}% | "
            f"Oracle={row['oracle_recall_percent']:.2f}% | "
            f"n={int(row['pixels']):,}"
        )


if __name__ == "__main__":
    main()