from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


# ============================================================
# FIGURE 2
# Dataset representation and semantic annotations
#
# Rows:
#   1. Coral-rich training example
#   2. Brown-algae-rich training example
#   3. Sand-rich training example
#
# Columns:
#   RGB image
#   Coral annotation
#   Brown algae annotation
#   Sand annotation
#   Combined ground truth
#
# Selection is OBJECTIVE:
#   Highest fraction of the corresponding class among
#   available TRAINING images.
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

CODE_DIR = Path(__file__).resolve().parent
ROOT = (CODE_DIR / "..").resolve()

MASTER_DIR = (
    ROOT
    / "Results"
    / "MASTER_FINAL_EVALUATION"
)

MANIFEST_FILE = (
    MASTER_DIR
    / "MASTER_EVALUATION_MANIFEST.json"
)

SPLIT_FILE = (
    ROOT
    / "Results"
    / "coral_segmentation"
    / "dataset_split.csv"
)

OUTPUT_DIR = (
    MASTER_DIR
    / "Publication_Figures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_BASE = (
    OUTPUT_DIR
    / "Figure_02_Dataset_Representation"
)

SELECTION_FILE = (
    OUTPUT_DIR
    / "Figure_02_Selected_Examples.csv"
)


# ============================================================
# 2. SETTINGS
# ============================================================

FONT_SIZE = 15
IGNORE_INDEX = 255

CLASS_NAMES = [
    "Coral",
    "Brown algae",
    "Sand",
]

CLASS_COLUMNS = [
    "coral_fraction",
    "brown_algae_fraction",
    "sand_fraction",
]

CLASS_COLORS = [
    "#E76F51",  # Coral
    "#70543E",  # Brown algae
    "#E9C46A",  # Sand
]

WHITE = "#FFFFFF"


# ============================================================
# 3. LOAD MASTER MANIFEST
# ============================================================

if not MANIFEST_FILE.exists():

    raise FileNotFoundError(
        f"Could not find:\n{MANIFEST_FILE}"
    )


with open(
    MANIFEST_FILE,
    "r",
    encoding="utf-8",
) as f:

    manifest = json.load(f)


DATASET_ROOT = Path(
    manifest[
        "dataset_root"
    ]
)

IMAGE_SIZE = int(
    manifest.get(
        "image_size",
        512,
    )
)


print("=" * 80)
print("FIGURE 2 — DATASET REPRESENTATION")
print("=" * 80)

print()
print("Dataset:")
print(DATASET_ROOT)

print()
print("Split file:")
print(SPLIT_FILE)


if not DATASET_ROOT.exists():

    raise FileNotFoundError(
        f"Dataset root does not exist:\n"
        f"{DATASET_ROOT}"
    )


if not SPLIT_FILE.exists():

    raise FileNotFoundError(
        f"Could not find split file:\n"
        f"{SPLIT_FILE}"
    )


# ============================================================
# 4. LOAD DATASET SPLIT
# ============================================================

split_df = pd.read_csv(
    SPLIT_FILE
)


required_columns = {
    "split",
    "zone",
    "project",
    "filename",
}


missing = (
    required_columns
    - set(
        split_df.columns
    )
)


if missing:

    raise RuntimeError(
        "dataset_split.csv is missing "
        f"columns: {missing}"
    )


# Use TRAINING images only for Figure 2
train_df = split_df[
    split_df[
        "split"
    ]
    .astype(str)
    .str.lower()
    .eq("train")
].copy()


train_df = train_df.reset_index(
    drop=True
)


print()
print(
    "Training images available:",
    len(train_df),
)


# ============================================================
# 5. PATH RECONSTRUCTION
# ============================================================

def find_mask_root(
    project_dir,
):

    candidates = [

        project_dir
        / "QUPath_Data"
        / "ground_truth"
        / "masks_visbile_byclass",

        project_dir
        / "QUPath_Data"
        / "ground_truth"
        / "masks_visible_byclass",

        project_dir
        / "QuPath_Data"
        / "ground_truth"
        / "masks_visbile_byclass",

        project_dir
        / "QuPath_Data"
        / "ground_truth"
        / "masks_visible_byclass",
    ]


    for candidate in candidates:

        if candidate.exists():

            return candidate


    return None


def reconstruct_record(
    row,
):

    zone = str(
        row[
            "zone"
        ]
    )

    project = str(
        row[
            "project"
        ]
    )

    filename = str(
        row[
            "filename"
        ]
    )


    project_dir = (
        DATASET_ROOT
        / zone
        / project
    )


    image_path = (
        project_dir
        / "Exported_PNG"
        / filename
    )


    if not image_path.exists():

        return None


    mask_root = find_mask_root(
        project_dir
    )


    if mask_root is None:

        return None


    mask_dir = (
        mask_root
        / filename
    )


    coral_path = (
        mask_dir
        / f"{filename}_Coral.tif"
    )

    algae_path = (
        mask_dir
        / f"{filename}_BrownAlgae.tif"
    )

    sand_path = (
        mask_dir
        / f"{filename}_Sand.tif"
    )


    if not all(
        [
            coral_path.exists(),
            algae_path.exists(),
            sand_path.exists(),
        ]
    ):

        return None


    return {
        "zone":
            zone,

        "project":
            project,

        "filename":
            filename,

        "image":
            image_path,

        "coral_mask":
            coral_path,

        "brown_algae_mask":
            algae_path,

        "sand_mask":
            sand_path,
    }


# ============================================================
# 6. IMAGE / MASK READERS
# ============================================================

def read_rgb(
    path,
):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR,
    )


    if image is None:

        raise RuntimeError(
            f"Could not read image:\n"
            f"{path}"
        )


    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )


    image = cv2.resize(
        image,
        (
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        interpolation=cv2.INTER_LINEAR,
    )


    return image


def read_mask(
    path,
):

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED,
    )


    if mask is None:

        raise RuntimeError(
            f"Could not read mask:\n"
            f"{path}"
        )


    if mask.ndim == 3:

        mask = np.max(
            mask,
            axis=2,
        )


    mask = (
        mask > 0
    ).astype(
        np.uint8
    )


    mask = cv2.resize(
        mask,
        (
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        interpolation=cv2.INTER_NEAREST,
    )


    return mask


# ============================================================
# 7. AUDIT TRAINING IMAGES
# ============================================================

records = []


print()
print("Auditing training annotations...")


for _, row in train_df.iterrows():

    record = reconstruct_record(
        row
    )


    if record is None:

        continue


    coral = read_mask(
        record[
            "coral_mask"
        ]
    )

    algae = read_mask(
        record[
            "brown_algae_mask"
        ]
    )

    sand = read_mask(
        record[
            "sand_mask"
        ]
    )


    # Same priority convention used in training:
    # Coral -> BrownAlgae -> Sand

    target = np.full(
        (
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        IGNORE_INDEX,
        dtype=np.uint8,
    )


    target[
        coral > 0
    ] = 0

    target[
        algae > 0
    ] = 1

    target[
        sand > 0
    ] = 2


    valid_pixels = (
        target
        != IGNORE_INDEX
    )


    n_valid = int(
        np.sum(
            valid_pixels
        )
    )


    if n_valid == 0:

        continue


    class_counts = [
        int(
            np.sum(
                target
                == class_id
            )
        )

        for class_id in range(
            3
        )
    ]


    record.update(
        {
            "coral_fraction":
                class_counts[
                    0
                ]
                / n_valid,

            "brown_algae_fraction":
                class_counts[
                    1
                ]
                / n_valid,

            "sand_fraction":
                class_counts[
                    2
                ]
                / n_valid,

            "valid_pixels":
                n_valid,
        }
    )


    records.append(
        record
    )


audit_df = pd.DataFrame(
    records
)


if len(
    audit_df
) < 3:

    raise RuntimeError(
        "Fewer than three usable annotated "
        "training images were found."
    )


print(
    "Usable training images:",
    len(
        audit_df
    ),
)


# ============================================================
# 8. OBJECTIVE REPRESENTATIVE SELECTION
# ============================================================

selected_rows = []

used_filenames = set()


for class_name, score_column in zip(
    CLASS_NAMES,
    CLASS_COLUMNS,
):

    candidates = (
        audit_df
        .sort_values(
            score_column,
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


    chosen = None


    for _, candidate in candidates.iterrows():

        filename = candidate[
            "filename"
        ]


        if filename not in used_filenames:

            chosen = candidate

            used_filenames.add(
                filename
            )

            break


    if chosen is None:

        raise RuntimeError(
            f"Could not find a unique "
            f"{class_name} example."
        )


    selected_rows.append(
        {
            "Selection":
                f"{class_name}-rich",

            "filename":
                chosen[
                    "filename"
                ],

            "zone":
                chosen[
                    "zone"
                ],

            "project":
                chosen[
                    "project"
                ],

            "coral_fraction":
                chosen[
                    "coral_fraction"
                ],

            "brown_algae_fraction":
                chosen[
                    "brown_algae_fraction"
                ],

            "sand_fraction":
                chosen[
                    "sand_fraction"
                ],

            "image":
                str(
                    chosen[
                        "image"
                    ]
                ),

            "coral_mask":
                str(
                    chosen[
                        "coral_mask"
                    ]
                ),

            "brown_algae_mask":
                str(
                    chosen[
                        "brown_algae_mask"
                    ]
                ),

            "sand_mask":
                str(
                    chosen[
                        "sand_mask"
                    ]
                ),
        }
    )


selected_df = pd.DataFrame(
    selected_rows
)


selected_df.to_csv(
    SELECTION_FILE,
    index=False,
)


print()
print("=" * 80)
print("SELECTED REPRESENTATIVE EXAMPLES")
print("=" * 80)

print(
    selected_df[
        [
            "Selection",
            "filename",
            "coral_fraction",
            "brown_algae_fraction",
            "sand_fraction",
        ]
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.3f}",
    )
)


# ============================================================
# 9. COLOR MAPS
# ============================================================

semantic_cmap = ListedColormap(
    [
        CLASS_COLORS[
            0
        ],
        CLASS_COLORS[
            1
        ],
        CLASS_COLORS[
            2
        ],
        WHITE,
    ]
)


semantic_norm = BoundaryNorm(
    [
        -0.5,
        0.5,
        1.5,
        2.5,
        3.5,
    ],
    semantic_cmap.N,
)


def binary_color_map(
    class_color,
):

    return ListedColormap(
        [
            WHITE,
            class_color,
        ]
    )


# ============================================================
# 10. PUBLICATION STYLE
# ============================================================

plt.rcParams.update(
    {
        "font.family":
            "Arial",

        "font.size":
            FONT_SIZE,

        "axes.titlesize":
            FONT_SIZE,

        "axes.labelsize":
            FONT_SIZE,

        "xtick.labelsize":
            FONT_SIZE,

        "ytick.labelsize":
            FONT_SIZE,

        "legend.fontsize":
            FONT_SIZE,

        "pdf.fonttype":
            42,

        "ps.fonttype":
            42,
    }
)


# ============================================================
# 11. CREATE FIGURE
# ============================================================

fig, axes = plt.subplots(
    3,
    5,
    figsize=(
        15.5,
        9.2,
    ),
)


column_titles = [
    "RGB image",
    "Coral annotation",
    "Brown algae annotation",
    "Sand annotation",
    "Combined ground truth",
]


# ============================================================
# 12. DRAW REPRESENTATIVE EXAMPLES
# ============================================================

for row_index, row in selected_df.iterrows():

    rgb = read_rgb(
        row[
            "image"
        ]
    )


    coral = read_mask(
        row[
            "coral_mask"
        ]
    )


    algae = read_mask(
        row[
            "brown_algae_mask"
        ]
    )


    sand = read_mask(
        row[
            "sand_mask"
        ]
    )


    # --------------------------------------------------------
    # Build combined ground truth
    # --------------------------------------------------------

    target = np.full(
        (
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        IGNORE_INDEX,
        dtype=np.uint8,
    )


    target[
        coral > 0
    ] = 0

    target[
        algae > 0
    ] = 1

    target[
        sand > 0
    ] = 2


    target_display = target.copy()


    target_display[
        target_display
        == IGNORE_INDEX
    ] = 3


    # --------------------------------------------------------
    # RGB image
    # --------------------------------------------------------

    axes[
        row_index,
        0
    ].imshow(
        rgb
    )


    # --------------------------------------------------------
    # Coral mask
    # --------------------------------------------------------

    axes[
        row_index,
        1
    ].imshow(
        coral,
        cmap=binary_color_map(
            CLASS_COLORS[
                0
            ]
        ),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )


    # --------------------------------------------------------
    # Brown algae mask
    # --------------------------------------------------------

    axes[
        row_index,
        2
    ].imshow(
        algae,
        cmap=binary_color_map(
            CLASS_COLORS[
                1
            ]
        ),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )


    # --------------------------------------------------------
    # Sand mask
    # --------------------------------------------------------

    axes[
        row_index,
        3
    ].imshow(
        sand,
        cmap=binary_color_map(
            CLASS_COLORS[
                2
            ]
        ),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )


    # --------------------------------------------------------
    # Combined ground truth
    # --------------------------------------------------------

    axes[
        row_index,
        4
    ].imshow(
        target_display,
        cmap=semantic_cmap,
        norm=semantic_norm,
        interpolation="nearest",
    )


    # --------------------------------------------------------
    # Row label
    # --------------------------------------------------------

    axes[
        row_index,
        0
    ].text(
        -0.08,
        0.50,
        (
            f"{row['Selection']}\n"
            f"{row['filename']}"
        ),
        transform=axes[
            row_index,
            0
        ].transAxes,
        ha="right",
        va="center",
        fontsize=FONT_SIZE,
    )


# ============================================================
# 13. COLUMN TITLES
# ============================================================

for col_index, title in enumerate(
    column_titles
):

    axes[
        0,
        col_index
    ].set_title(
        title,
        fontsize=FONT_SIZE,
        fontweight="bold",
        pad=10,
    )


# ============================================================
# 14. REMOVE AXES
# ============================================================

for ax in axes.ravel():

    ax.set_xticks(
        []
    )

    ax.set_yticks(
        []
    )


    for spine in ax.spines.values():

        spine.set_visible(
            False
        )


# ============================================================
# 15. CLASS LEGEND
# ============================================================

legend_handles = [

    Patch(
        facecolor=CLASS_COLORS[
            0
        ],
        edgecolor="none",
        label="Coral",
    ),

    Patch(
        facecolor=CLASS_COLORS[
            1
        ],
        edgecolor="none",
        label="Brown algae",
    ),

    Patch(
        facecolor=CLASS_COLORS[
            2
        ],
        edgecolor="none",
        label="Sand",
    ),
]


fig.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(
        0.55,
        0.015,
    ),
    ncol=3,
    frameon=False,
    fontsize=FONT_SIZE,
    columnspacing=2.5,
    handlelength=1.8,
)


# ============================================================
# 16. LAYOUT
# ============================================================

fig.subplots_adjust(
    left=0.15,
    right=0.985,
    top=0.92,
    bottom=0.09,
    wspace=0.035,
    hspace=0.06,
)


# ============================================================
# 17. SAVE
# ============================================================

fig.savefig(
    OUTPUT_BASE.with_suffix(
        ".png"
    ),
    dpi=600,
    bbox_inches="tight",
    facecolor="white",
)


fig.savefig(
    OUTPUT_BASE.with_suffix(
        ".pdf"
    ),
    bbox_inches="tight",
    facecolor="white",
)


fig.savefig(
    OUTPUT_BASE.with_suffix(
        ".svg"
    ),
    bbox_inches="tight",
    facecolor="white",
)


plt.show()


# ============================================================
# 18. DONE
# ============================================================

print()
print("=" * 80)
print("FIGURE 2 GENERATED")
print("=" * 80)

print()
print("Selected examples:")

print(
    selected_df[
        [
            "Selection",
            "filename",
            "coral_fraction",
            "brown_algae_fraction",
            "sand_fraction",
        ]
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.3f}",
    )
)


print()
print("Saved:")

print(
    OUTPUT_BASE.with_suffix(
        ".png"
    )
)

print(
    OUTPUT_BASE.with_suffix(
        ".pdf"
    )
)

print(
    OUTPUT_BASE.with_suffix(
        ".svg"
    )
)

print()
print("Selection record:")

print(
    SELECTION_FILE
)