from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT_FILE = Path(
    r"Results/InputRepresentation_Selected276/ablation_summary_ranked.csv"
)
OUT_DIR = Path(r"Results/Publication_Figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_BASE = OUT_DIR / "Figure_08_Input_Representation_Ablation"

DPI = 600
FONT_SIZE = 15

EXPERIMENT_ORDER = [
    "E1_RGB",
    "E2_Lab",
    "E3_HSV",
    "E4_nRGB",
    "E5_RGB_Lab",
    "E6_RGB_nRGB",
    "E7_RGB_Lab_Gradient",
    "E8_RGB_Lab_LBP",
    "E9_RGB_Lab_Entropy",
    "E10_RGB_Lab_Gabor_Entropy",
    "E11_RGB_Lab_nRGB_Texture",
]

DISPLAY_NAMES = {
    "E1_RGB": "E1  RGB",
    "E2_Lab": "E2  Lab",
    "E3_HSV": "E3  HSV",
    "E4_nRGB": "E4  normalized RGB",
    "E5_RGB_Lab": "E5  RGB + Lab",
    "E6_RGB_nRGB": "E6  RGB + normalized RGB",
    "E7_RGB_Lab_Gradient": "E7  RGB + Lab + gradient",
    "E8_RGB_Lab_LBP": "E8  RGB + Lab + LBP",
    "E9_RGB_Lab_Entropy": "E9  RGB + Lab + entropy",
    "E10_RGB_Lab_Gabor_Entropy": "E10 RGB + Lab + Gabor + entropy",
    "E11_RGB_Lab_nRGB_Texture": "E11 RGB + Lab + nRGB + texture",
}

VAL_COLOR = "#A7A7A7"
TEST_COLOR = "#4C78A8"
BEST_COLOR = "#E45756"
POSITIVE_COLOR = "#59A14F"
NEGATIVE_COLOR = "#A7A7A7"


def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing ablation file:\n{INPUT_FILE}\n"
            "Complete train_input_representation_ablation.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        "experiment",
        "input_channels",
        "best_val_mIoU",
        "test_mIoU",
        "test_mDice",
    ]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    missing_exp = [
        exp for exp in EXPERIMENT_ORDER
        if exp not in set(df["experiment"])
    ]

    if missing_exp:
        raise RuntimeError(
            "Ablation is incomplete. Missing experiments:\n"
            + "\n".join(missing_exp)
        )

    df = (
        df.set_index("experiment")
        .reindex(EXPERIMENT_ORDER)
        .reset_index()
    )

    if df[
        ["best_val_mIoU", "test_mIoU", "test_mDice"]
    ].isna().any().any():
        raise RuntimeError("NaN values found in ablation results.")

    return df


def main():
    df = load_data()

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 2,
        "legend.fontsize": FONT_SIZE - 2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    val = df["best_val_mIoU"].to_numpy(float)
    test = df["test_mIoU"].to_numpy(float)
    channels = df["input_channels"].to_numpy(int)

    best_idx = int(np.argmax(val))
    rgb_test = float(
        df.loc[df["experiment"] == "E1_RGB", "test_mIoU"].iloc[0]
    )
    delta = 100 * (test - rgb_test)

    labels = [DISPLAY_NAMES[e] for e in EXPERIMENT_ORDER]
    y = np.arange(len(df))

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.8, 7.4),
        gridspec_kw={"width_ratios": [1.35, 0.85]},
    )

    # Panel A
    ax = axes[0]
    height = 0.34

    val_colors = [
        BEST_COLOR if i == best_idx else VAL_COLOR
        for i in range(len(df))
    ]

    ax.barh(
        y - height / 2,
        val,
        height=height,
        color=val_colors,
        edgecolor="white",
        linewidth=0.8,
        label="Validation mIoU",
    )
    ax.barh(
        y + height / 2,
        test,
        height=height,
        color=TEST_COLOR,
        edgecolor="white",
        linewidth=0.8,
        label="Test mIoU",
    )

    for i in range(len(df)):
        ax.text(
            val[i] + 0.003,
            y[i] - height / 2,
            f"{val[i]:.3f}",
            va="center",
            ha="left",
            fontsize=FONT_SIZE - 4,
            fontweight="bold" if i == best_idx else "normal",
        )

        ax.text(
            test[i] + 0.003,
            y[i] + height / 2,
            f"{test[i]:.3f}",
            va="center",
            ha="left",
            fontsize=FONT_SIZE - 4,
        )

    xmin = min(val.min(), test.min()) - 0.04
    xmax = max(val.max(), test.max()) + 0.07

    xmin = max(0, np.floor(xmin * 20) / 20)
    xmax = min(1, np.ceil(xmax * 20) / 20)

    ax.set_xlim(xmin, xmax)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean intersection over union (mIoU)")
    ax.set_title(
        "(a) Performance across input representations",
        loc="left",
    )
    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.7,
        alpha=0.25,
    )
    ax.set_axisbelow(True)

    ax.legend(
        loc="lower right",
        frameon=False,
    )

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.tick_params(axis="y", length=0)

    # Channel-count labels
    for i, ch in enumerate(channels):
        ax.text(
            xmin + 0.002,
            y[i],
            f"{ch} ch",
            ha="left",
            va="center",
            fontsize=FONT_SIZE - 5,
            color="dimgray",
        )

    # Panel B
    ax = axes[1]

    delta_colors = [
        POSITIVE_COLOR if d > 0 else NEGATIVE_COLOR
        for d in delta
    ]

    bars = ax.barh(
        y,
        delta,
        height=0.55,
        color=delta_colors,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.9,
    )

    max_abs = max(abs(delta.min()), abs(delta.max()))
    xlim = max(0.5, np.ceil((max_abs + 0.3) * 2) / 2)

    ax.set_xlim(-xlim, xlim)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta$ test mIoU relative to RGB (percentage points)")
    ax.set_title(
        "(b) Gain or loss relative to RGB",
        loc="left",
    )
    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.7,
        alpha=0.25,
    )
    ax.set_axisbelow(True)

    for i, (bar, value) in enumerate(zip(bars, delta)):
        if abs(value) < 0.005:
            label = "0.00"
        else:
            label = f"{value:+.2f}"

        offset = 0.04 * xlim

        if value >= 0:
            x_text = value + offset
            ha = "left"
        else:
            x_text = value - offset
            ha = "right"

        ax.text(
            x_text,
            bar.get_y() + bar.get_height() / 2,
            label,
            ha=ha,
            va="center",
            fontsize=FONT_SIZE - 3,
            fontweight="bold" if i == best_idx else "normal",
        )

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.tick_params(axis="y", length=0)

    # Best-validation annotation
    best_exp = df.iloc[best_idx]["experiment"]

    axes[0].text(
        0.99,
        0.015,
        f"Best representation selected by validation mIoU: "
        f"{DISPLAY_NAMES[best_exp].strip()}",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=FONT_SIZE - 3,
        fontweight="bold",
    )

    fig.subplots_adjust(
        left=0.235,
        right=0.99,
        bottom=0.11,
        top=0.94,
        wspace=0.16,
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

    output = df.copy()
    output["test_delta_vs_RGB_percentage_points"] = delta
    output["selected_by_validation"] = False
    output.loc[best_idx, "selected_by_validation"] = True

    output.to_csv(
        OUT_DIR / "Figure_08_Ablation_Data.csv",
        index=False,
    )

    print("Figure 8 created successfully.")
    print(f"PNG: {OUT_BASE.with_suffix('.png')}")
    print(f"PDF: {OUT_BASE.with_suffix('.pdf')}")
    print(f"SVG: {OUT_BASE.with_suffix('.svg')}")

    print("\nInput representation ablation")
    print(
        f"{'Experiment':<32}"
        f"{'Ch':>4}"
        f"{'Val mIoU':>12}"
        f"{'Test mIoU':>12}"
        f"{'Delta':>10}"
    )

    for i, row in df.iterrows():
        marker = "*" if i == best_idx else " "
        print(
            f"{marker}{DISPLAY_NAMES[row['experiment']]:<31}"
            f"{int(row['input_channels']):>4}"
            f"{row['best_val_mIoU']:>12.4f}"
            f"{row['test_mIoU']:>12.4f}"
            f"{delta[i]:>+9.2f} pp"
        )

    print(
        f"\nBest by validation mIoU: "
        f"{DISPLAY_NAMES[best_exp].strip()}"
    )
    print(
        f"Validation mIoU: {df.iloc[best_idx]['best_val_mIoU']:.4f}"
    )
    print(
        f"Test mIoU: {df.iloc[best_idx]['test_mIoU']:.4f}"
    )


if __name__ == "__main__":
    main()