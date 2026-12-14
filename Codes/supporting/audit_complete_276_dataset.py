from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd


# ============================================================
# COMPLETE DATASET AUDIT
#
# Robustly associates every RGB image with:
#   Coral mask
#   BrownAlgae mask
#   Sand mask
#
# Does NOT assume a fixed QUPath folder structure.
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

DATASET_ROOT = Path(
    r"data/Dataset2_updated_260825/Dataset2_updated_260825"
)

OUTPUT_DIR = Path(
    r"Results/dataset_audit_260825_complete"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. SETTINGS
# ============================================================

CLASS_SUFFIXES = {
    "Coral": "Coral",
    "BrownAlgae": "BrownAlgae",
    "Sand": "Sand",
}


# ============================================================
# 3. MASK SEARCH
# ============================================================

def find_exact_mask(
    project_dir,
    image_filename,
    class_suffix,
):
    """
    Search recursively inside ONE project only.

    This avoids ambiguity because filenames such as
    tile_0004.png can occur in multiple projects.
    """

    expected_tif = (
        f"{image_filename}_{class_suffix}.tif"
    )

    expected_tiff = (
        f"{image_filename}_{class_suffix}.tiff"
    )

    matches = []

    # Exact .tif name
    matches.extend(
        project_dir.rglob(
            expected_tif
        )
    )

    # Exact .tiff name
    matches.extend(
        project_dir.rglob(
            expected_tiff
        )
    )

    # Remove anything inside Exported_PNG just in case
    matches = [
        path
        for path in matches
        if "Exported_PNG" not in path.parts
    ]

    # Remove duplicate path objects
    matches = list(
        dict.fromkeys(
            matches
        )
    )

    return matches


# ============================================================
# 4. READ MASK AND COUNT POSITIVE PIXELS
# ============================================================

def inspect_mask(path):

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED,
    )

    if mask is None:

        raise RuntimeError(
            f"Could not read mask:\n{path}"
        )

    if mask.ndim == 3:

        mask = np.max(
            mask,
            axis=2,
        )

    binary = (
        mask > 0
    )

    return {
        "height":
            int(
                mask.shape[0]
            ),

        "width":
            int(
                mask.shape[1]
            ),

        "positive_pixels":
            int(
                binary.sum()
            ),

        "total_pixels":
            int(
                binary.size
            ),

        "positive_fraction":
            float(
                binary.mean()
            ),
    }


# ============================================================
# 5. FIND ALL PROJECTS
# ============================================================

exported_dirs = sorted(
    DATASET_ROOT.rglob(
        "Exported_PNG"
    )
)


print("=" * 100)
print("COMPLETE 276-IMAGE DATASET AUDIT")
print("=" * 100)

print()
print("Dataset:")
print(DATASET_ROOT)

print()
print(
    "Exported_PNG folders:",
    len(exported_dirs)
)


# ============================================================
# 6. BUILD COMPLETE INVENTORY
# ============================================================

records = []

ambiguous_records = []

missing_records = []


for exported_dir in exported_dirs:

    project_dir = (
        exported_dir.parent
    )

    relative = (
        project_dir.relative_to(
            DATASET_ROOT
        )
    )

    parts = relative.parts

    if len(parts) >= 2:

        zone = parts[-2]

    else:

        zone = "Unknown"


    project = (
        project_dir.name
    )


    images = sorted(
        exported_dir.glob(
            "*.png"
        )
    )


    print()
    print("-" * 100)

    print(
        f"{zone} / {project}"
    )

    print(
        f"RGB images: {len(images)}"
    )


    for image_path in images:

        filename = (
            image_path.name
        )


        class_paths = {}

        class_match_counts = {}


        for (
            class_name,
            suffix,
        ) in CLASS_SUFFIXES.items():

            matches = find_exact_mask(
                project_dir,
                filename,
                suffix,
            )


            class_match_counts[
                class_name
            ] = len(
                matches
            )


            if len(matches) == 1:

                class_paths[
                    class_name
                ] = matches[
                    0
                ]

            else:

                class_paths[
                    class_name
                ] = None


        # ----------------------------------------------------
        # Check missing / ambiguous
        # ----------------------------------------------------

        missing_classes = [
            class_name
            for class_name in CLASS_SUFFIXES
            if (
                class_match_counts[
                    class_name
                ]
                == 0
            )
        ]


        ambiguous_classes = [
            class_name
            for class_name in CLASS_SUFFIXES
            if (
                class_match_counts[
                    class_name
                ]
                > 1
            )
        ]


        if missing_classes:

            missing_records.append(
                {
                    "zone":
                        zone,

                    "project":
                        project,

                    "filename":
                        filename,

                    "missing_classes":
                        ";".join(
                            missing_classes
                        ),
                }
            )


        if ambiguous_classes:

            ambiguous_records.append(
                {
                    "zone":
                        zone,

                    "project":
                        project,

                    "filename":
                        filename,

                    "ambiguous_classes":
                        ";".join(
                            ambiguous_classes
                        ),

                    "coral_matches":
                        class_match_counts[
                            "Coral"
                        ],

                    "brown_algae_matches":
                        class_match_counts[
                            "BrownAlgae"
                        ],

                    "sand_matches":
                        class_match_counts[
                            "Sand"
                        ],
                }
            )


        complete = all(
            class_match_counts[
                class_name
            ] == 1

            for class_name
            in CLASS_SUFFIXES
        )


        # ----------------------------------------------------
        # Inspect masks only if all three uniquely found
        # ----------------------------------------------------

        if complete:

            coral_info = inspect_mask(
                class_paths[
                    "Coral"
                ]
            )

            algae_info = inspect_mask(
                class_paths[
                    "BrownAlgae"
                ]
            )

            sand_info = inspect_mask(
                class_paths[
                    "Sand"
                ]
            )

        else:

            coral_info = {
                "positive_pixels": 0,
                "positive_fraction": 0.0,
            }

            algae_info = {
                "positive_pixels": 0,
                "positive_fraction": 0.0,
            }

            sand_info = {
                "positive_pixels": 0,
                "positive_fraction": 0.0,
            }


        records.append(
            {
                "sample_id":
                    (
                        f"{zone}/"
                        f"{project}/"
                        f"{filename}"
                    ),

                "zone":
                    zone,

                "project":
                    project,

                "filename":
                    filename,

                "image_path":
                    str(
                        image_path
                    ),

                "coral_mask":
                    (
                        str(
                            class_paths[
                                "Coral"
                            ]
                        )
                        if class_paths[
                            "Coral"
                        ]
                        is not None
                        else ""
                    ),

                "brown_algae_mask":
                    (
                        str(
                            class_paths[
                                "BrownAlgae"
                            ]
                        )
                        if class_paths[
                            "BrownAlgae"
                        ]
                        is not None
                        else ""
                    ),

                "sand_mask":
                    (
                        str(
                            class_paths[
                                "Sand"
                            ]
                        )
                        if class_paths[
                            "Sand"
                        ]
                        is not None
                        else ""
                    ),

                "coral_matches":
                    class_match_counts[
                        "Coral"
                    ],

                "brown_algae_matches":
                    class_match_counts[
                        "BrownAlgae"
                    ],

                "sand_matches":
                    class_match_counts[
                        "Sand"
                    ],

                "complete_triplet":
                    complete,

                "coral_positive_pixels":
                    coral_info[
                        "positive_pixels"
                    ],

                "brown_algae_positive_pixels":
                    algae_info[
                        "positive_pixels"
                    ],

                "sand_positive_pixels":
                    sand_info[
                        "positive_pixels"
                    ],

                "coral_fraction":
                    coral_info[
                        "positive_fraction"
                    ],

                "brown_algae_fraction":
                    algae_info[
                        "positive_fraction"
                    ],

                "sand_fraction":
                    sand_info[
                        "positive_fraction"
                    ],
            }
        )


# ============================================================
# 7. DATAFRAMES
# ============================================================

inventory_df = pd.DataFrame(
    records
)

missing_df = pd.DataFrame(
    missing_records
)

ambiguous_df = pd.DataFrame(
    ambiguous_records
)


# ============================================================
# 8. SUMMARY
# ============================================================

print()
print()
print("=" * 100)
print("GLOBAL SUMMARY")
print("=" * 100)

print()


total_images = len(
    inventory_df
)

complete_images = int(
    inventory_df[
        "complete_triplet"
    ].sum()
)


print(
    f"Total RGB images              : "
    f"{total_images}"
)

print(
    f"Complete 3-mask triplets      : "
    f"{complete_images}"
)

print(
    f"Incomplete / ambiguous images : "
    f"{total_images - complete_images}"
)


# ============================================================
# 9. PER-PROJECT SUMMARY
# ============================================================

summary = (
    inventory_df
    .groupby(
        [
            "zone",
            "project",
        ]
    )
    .agg(
        rgb_images=(
            "filename",
            "count",
        ),

        complete_triplets=(
            "complete_triplet",
            "sum",
        ),

        coral_positive_pixels=(
            "coral_positive_pixels",
            "sum",
        ),

        brown_algae_positive_pixels=(
            "brown_algae_positive_pixels",
            "sum",
        ),

        sand_positive_pixels=(
            "sand_positive_pixels",
            "sum",
        ),
    )
    .reset_index()
)


print()
print("=" * 100)
print("PROJECT SUMMARY")
print("=" * 100)

print()

print(
    summary.to_string(
        index=False
    )
)


# ============================================================
# 10. TOTAL POSITIVE PIXELS
# ============================================================

print()
print("=" * 100)
print("CLASS MASK CONTENT")
print("=" * 100)

print()


coral_pixels = int(
    inventory_df[
        "coral_positive_pixels"
    ].sum()
)

algae_pixels = int(
    inventory_df[
        "brown_algae_positive_pixels"
    ].sum()
)

sand_pixels = int(
    inventory_df[
        "sand_positive_pixels"
    ].sum()
)


print(
    f"Coral positive pixels       : "
    f"{coral_pixels:,}"
)

print(
    f"Brown algae positive pixels : "
    f"{algae_pixels:,}"
)

print(
    f"Sand positive pixels        : "
    f"{sand_pixels:,}"
)


# ============================================================
# 11. HOW MANY IMAGES ACTUALLY CONTAIN EACH CLASS?
# ============================================================

print()
print("=" * 100)
print("IMAGES WITH POSITIVE CLASS PIXELS")
print("=" * 100)

print()


n_coral_positive = int(
    (
        inventory_df[
            "coral_positive_pixels"
        ]
        > 0
    ).sum()
)

n_algae_positive = int(
    (
        inventory_df[
            "brown_algae_positive_pixels"
        ]
        > 0
    ).sum()
)

n_sand_positive = int(
    (
        inventory_df[
            "sand_positive_pixels"
        ]
        > 0
    ).sum()
)


print(
    f"Images containing Coral       : "
    f"{n_coral_positive}"
)

print(
    f"Images containing Brown algae : "
    f"{n_algae_positive}"
)

print(
    f"Images containing Sand        : "
    f"{n_sand_positive}"
)


# ============================================================
# 12. CHECK FOR MASK OVERLAP
# ============================================================

print()
print("=" * 100)
print("CHECKING MASK OVERLAP")
print("=" * 100)

print()


overlap_rows = []


complete_df = inventory_df[
    inventory_df[
        "complete_triplet"
    ]
].copy()


for _, row in complete_df.iterrows():

    masks = []


    for column in [
        "coral_mask",
        "brown_algae_mask",
        "sand_mask",
    ]:

        mask = cv2.imread(
            row[
                column
            ],
            cv2.IMREAD_UNCHANGED,
        )


        if mask.ndim == 3:

            mask = np.max(
                mask,
                axis=2,
            )


        masks.append(
            mask > 0
        )


    overlap_count = (
        masks[
            0
        ].astype(
            np.uint8
        )
        +
        masks[
            1
        ].astype(
            np.uint8
        )
        +
        masks[
            2
        ].astype(
            np.uint8
        )
    )


    overlap_pixels = int(
        (
            overlap_count
            > 1
        ).sum()
    )


    unlabeled_pixels = int(
        (
            overlap_count
            == 0
        ).sum()
    )


    overlap_rows.append(
        {
            "sample_id":
                row[
                    "sample_id"
                ],

            "overlap_pixels":
                overlap_pixels,

            "unlabeled_pixels":
                unlabeled_pixels,
        }
    )


overlap_df = pd.DataFrame(
    overlap_rows
)


print(
    "Images with overlapping class masks:",
    int(
        (
            overlap_df[
                "overlap_pixels"
            ]
            > 0
        ).sum()
    ),
)

print(
    "Total overlapping pixels:",
    int(
        overlap_df[
            "overlap_pixels"
        ].sum()
    ),
)

print(
    "Total unlabeled pixels:",
    int(
        overlap_df[
            "unlabeled_pixels"
        ].sum()
    ),
)


# ============================================================
# 13. SAVE FILES
# ============================================================

INVENTORY_FILE = (
    OUTPUT_DIR
    / "complete_276_dataset_inventory.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "complete_276_project_summary.csv"
)

MISSING_FILE = (
    OUTPUT_DIR
    / "missing_masks.csv"
)

AMBIGUOUS_FILE = (
    OUTPUT_DIR
    / "ambiguous_masks.csv"
)

OVERLAP_FILE = (
    OUTPUT_DIR
    / "mask_overlap_audit.csv"
)


inventory_df.to_csv(
    INVENTORY_FILE,
    index=False,
)

summary.to_csv(
    SUMMARY_FILE,
    index=False,
)

missing_df.to_csv(
    MISSING_FILE,
    index=False,
)

ambiguous_df.to_csv(
    AMBIGUOUS_FILE,
    index=False,
)

overlap_df.to_csv(
    OVERLAP_FILE,
    index=False,
)


# ============================================================
# 14. FINAL STATUS
# ============================================================

print()
print("=" * 100)

if (
    total_images == 276
    and complete_images == 276
    and len(
        missing_df
    ) == 0
    and len(
        ambiguous_df
    ) == 0
):

    print(
        "SUCCESS: ALL 276 RGB IMAGES HAVE "
        "A UNIQUE CORAL, BROWN ALGAE, AND SAND MASK."
    )

else:

    print(
        "WARNING: DATASET REQUIRES FURTHER INSPECTION."
    )

print("=" * 100)

print()
print("Saved:")
print(INVENTORY_FILE)
print(SUMMARY_FILE)
print(MISSING_FILE)
print(AMBIGUOUS_FILE)
print(OVERLAP_FILE)