from pathlib import Path
from collections import Counter

import pandas as pd
import cv2
import numpy as np


# ============================================================
# DATASET AUDIT
# ============================================================

DATASET_ROOT = Path(
    r"data/Dataset2_updated_260825/Dataset2_updated_260825"
)

OUTPUT_DIR = Path(
    r"Results/dataset_audit_260825"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CLASS DEFINITIONS
# ============================================================

CLASS_SUFFIXES = {
    "Coral": "Coral",
    "BrownAlgae": "BrownAlgae",
    "Sand": "Sand",
}


# ============================================================
# FIND MASK ROOT
# ============================================================

def find_mask_root(project_dir):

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

    for path in candidates:
        if path.exists():
            return path

    return None


# ============================================================
# COUNT POSITIVE PIXELS IN MASK
# ============================================================

def count_mask_pixels(path):

    if path is None:
        return 0

    if not path.exists():
        return 0

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED,
    )

    if mask is None:
        return 0

    if mask.ndim == 3:
        mask = np.max(
            mask,
            axis=2,
        )

    return int(
        np.sum(
            mask > 0
        )
    )


# ============================================================
# BASIC CHECK
# ============================================================

print("=" * 90)
print("DATASET2_UPDATED_260825 — COMPLETE AUDIT")
print("=" * 90)

print()
print("Dataset root:")
print(DATASET_ROOT)

if not DATASET_ROOT.exists():
    raise FileNotFoundError(
        f"Dataset does not exist:\n{DATASET_ROOT}"
    )


# ============================================================
# FIND ALL EXPORTED_PNG DIRECTORIES
# ============================================================

exported_dirs = sorted(
    DATASET_ROOT.rglob(
        "Exported_PNG"
    )
)

print()
print(
    "Exported_PNG folders found:",
    len(exported_dirs),
)

print()


# ============================================================
# AUDIT EACH PROJECT
# ============================================================

all_records = []
project_summary = []


for exported_dir in exported_dirs:

    project_dir = exported_dir.parent

    try:
        relative = project_dir.relative_to(
            DATASET_ROOT
        )
    except Exception:
        relative = project_dir

    parts = relative.parts

    zone = (
        parts[-2]
        if len(parts) >= 2
        else ""
    )

    project = project_dir.name

    images = sorted(
        exported_dir.glob(
            "*.png"
        )
    )

    mask_root = find_mask_root(
        project_dir
    )

    # Count every TIFF under the mask root
    if mask_root is not None:
        all_tifs = list(
            mask_root.rglob(
                "*.tif"
            )
        )
    else:
        all_tifs = []

    n_any_mask = 0
    n_all_three = 0
    n_no_mask = 0

    n_coral = 0
    n_algae = 0
    n_sand = 0

    print("-" * 90)
    print(
        f"{zone} / {project}"
    )
    print(
        f"Images: {len(images)}"
    )

    if mask_root is None:
        print(
            "Mask directory: NOT FOUND"
        )
    else:
        print(
            f"Mask directory: {mask_root}"
        )
        print(
            f"TIFF files: {len(all_tifs)}"
        )

    for image_path in images:

        filename = image_path.name

        coral_path = None
        algae_path = None
        sand_path = None

        if mask_root is not None:

            image_mask_dir = (
                mask_root
                / filename
            )

            coral_candidate = (
                image_mask_dir
                / f"{filename}_Coral.tif"
            )

            algae_candidate = (
                image_mask_dir
                / f"{filename}_BrownAlgae.tif"
            )

            sand_candidate = (
                image_mask_dir
                / f"{filename}_Sand.tif"
            )

            if coral_candidate.exists():
                coral_path = coral_candidate

            if algae_candidate.exists():
                algae_path = algae_candidate

            if sand_candidate.exists():
                sand_path = sand_candidate


        has_coral = (
            coral_path is not None
        )

        has_algae = (
            algae_path is not None
        )

        has_sand = (
            sand_path is not None
        )


        mask_count = sum(
            [
                has_coral,
                has_algae,
                has_sand,
            ]
        )


        if has_coral:
            n_coral += 1

        if has_algae:
            n_algae += 1

        if has_sand:
            n_sand += 1


        if mask_count > 0:
            n_any_mask += 1

        if mask_count == 3:
            n_all_three += 1

        if mask_count == 0:
            n_no_mask += 1


        # ----------------------------------------------------
        # Count actual positive pixels
        # ----------------------------------------------------

        coral_pixels = count_mask_pixels(
            coral_path
        )

        algae_pixels = count_mask_pixels(
            algae_path
        )

        sand_pixels = count_mask_pixels(
            sand_path
        )


        all_records.append(
            {
                "zone":
                    zone,

                "project":
                    project,

                "filename":
                    filename,

                "image_path":
                    str(image_path),

                "mask_root_found":
                    mask_root is not None,

                "has_coral_mask":
                    has_coral,

                "has_brown_algae_mask":
                    has_algae,

                "has_sand_mask":
                    has_sand,

                "number_of_masks":
                    mask_count,

                "has_any_mask":
                    mask_count > 0,

                "has_all_three_masks":
                    mask_count == 3,

                "coral_positive_pixels":
                    coral_pixels,

                "brown_algae_positive_pixels":
                    algae_pixels,

                "sand_positive_pixels":
                    sand_pixels,

                "coral_mask":
                    (
                        str(coral_path)
                        if coral_path
                        else ""
                    ),

                "brown_algae_mask":
                    (
                        str(algae_path)
                        if algae_path
                        else ""
                    ),

                "sand_mask":
                    (
                        str(sand_path)
                        if sand_path
                        else ""
                    ),
            }
        )


    project_summary.append(
        {
            "zone":
                zone,

            "project":
                project,

            "images":
                len(images),

            "tif_files":
                len(all_tifs),

            "images_with_any_mask":
                n_any_mask,

            "images_with_all_three_masks":
                n_all_three,

            "images_without_masks":
                n_no_mask,

            "images_with_coral_mask":
                n_coral,

            "images_with_brown_algae_mask":
                n_algae,

            "images_with_sand_mask":
                n_sand,

            "mask_root":
                (
                    str(mask_root)
                    if mask_root
                    else ""
                ),
        }
    )


# ============================================================
# DATAFRAMES
# ============================================================

inventory_df = pd.DataFrame(
    all_records
)

project_df = pd.DataFrame(
    project_summary
)


# ============================================================
# GLOBAL COUNTS
# ============================================================

total_images = len(
    inventory_df
)

total_projects = len(
    project_df
)

total_any_mask = int(
    inventory_df[
        "has_any_mask"
    ].sum()
)

total_all_three = int(
    inventory_df[
        "has_all_three_masks"
    ].sum()
)

total_no_mask = int(
    (
        ~inventory_df[
            "has_any_mask"
        ]
    ).sum()
)

total_coral_masks = int(
    inventory_df[
        "has_coral_mask"
    ].sum()
)

total_algae_masks = int(
    inventory_df[
        "has_brown_algae_mask"
    ].sum()
)

total_sand_masks = int(
    inventory_df[
        "has_sand_mask"
    ].sum()
)


# ============================================================
# DUPLICATE FILE NAMES
# ============================================================

filename_counts = Counter(
    inventory_df[
        "filename"
    ]
)

duplicate_names = {
    name: count
    for name, count
    in filename_counts.items()
    if count > 1
}


# ============================================================
# PRINT PROJECT SUMMARY
# ============================================================

print()
print()
print("=" * 90)
print("PROJECT SUMMARY")
print("=" * 90)

print()

if len(project_df) > 0:

    print(
        project_df[
            [
                "zone",
                "project",
                "images",
                "images_with_any_mask",
                "images_with_all_three_masks",
                "images_without_masks",
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# PRINT GLOBAL SUMMARY
# ============================================================

print()
print()
print("=" * 90)
print("GLOBAL DATASET SUMMARY")
print("=" * 90)

print()

print(
    f"Projects / Exported_PNG folders : "
    f"{total_projects}"
)

print(
    f"TOTAL PNG IMAGES                : "
    f"{total_images}"
)

print()
print(
    f"Images with at least one mask   : "
    f"{total_any_mask}"
)

print(
    f"Images with all three masks     : "
    f"{total_all_three}"
)

print(
    f"Images with NO masks            : "
    f"{total_no_mask}"
)

print()
print(
    f"Images with Coral mask          : "
    f"{total_coral_masks}"
)

print(
    f"Images with BrownAlgae mask     : "
    f"{total_algae_masks}"
)

print(
    f"Images with Sand mask           : "
    f"{total_sand_masks}"
)


# ============================================================
# POSITIVE CLASS PIXELS
# ============================================================

print()
print("=" * 90)
print("ANNOTATED POSITIVE PIXELS")
print("=" * 90)

print()

print(
    "Coral positive pixels:",
    f"{inventory_df['coral_positive_pixels'].sum():,}"
)

print(
    "Brown algae positive pixels:",
    f"{inventory_df['brown_algae_positive_pixels'].sum():,}"
)

print(
    "Sand positive pixels:",
    f"{inventory_df['sand_positive_pixels'].sum():,}"
)


# ============================================================
# DUPLICATES
# ============================================================

print()
print("=" * 90)
print("DUPLICATE FILENAMES")
print("=" * 90)

print()

if len(
    duplicate_names
) == 0:

    print(
        "No duplicate PNG filenames found."
    )

else:

    print(
        f"Duplicate filename count: "
        f"{len(duplicate_names)}"
    )

    for name, count in sorted(
        duplicate_names.items()
    ):

        print(
            f"{name}: {count} copies"
        )


# ============================================================
# IMAGES WITHOUT MASKS
# ============================================================

no_mask_df = inventory_df[
    ~inventory_df[
        "has_any_mask"
    ]
].copy()


print()
print("=" * 90)
print("IMAGES WITHOUT ANY MASK")
print("=" * 90)

print()

if len(
    no_mask_df
) == 0:

    print(
        "Every image has at least one mask."
    )

else:

    print(
        no_mask_df[
            [
                "zone",
                "project",
                "filename",
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# SAVE RESULTS
# ============================================================

inventory_file = (
    OUTPUT_DIR
    / "complete_dataset_inventory.csv"
)

project_file = (
    OUTPUT_DIR
    / "project_summary.csv"
)

no_mask_file = (
    OUTPUT_DIR
    / "images_without_masks.csv"
)

usable_file = (
    OUTPUT_DIR
    / "images_with_any_annotation.csv"
)


inventory_df.to_csv(
    inventory_file,
    index=False,
)

project_df.to_csv(
    project_file,
    index=False,
)

no_mask_df.to_csv(
    no_mask_file,
    index=False,
)

inventory_df[
    inventory_df[
        "has_any_mask"
    ]
].to_csv(
    usable_file,
    index=False,
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 90)
print("FILES SAVED")
print("=" * 90)

print()

print(
    inventory_file
)

print(
    project_file
)

print(
    no_mask_file
)

print(
    usable_file
)

print()
print("=" * 90)
print("AUDIT COMPLETE")
print("=" * 90)