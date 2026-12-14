from pathlib import Path
from collections import Counter

DATASET_ROOT = Path(
    r"data/Dataset2_updated_260825/Dataset2_updated_260825"
)

print("=" * 100)
print("SEARCHING COMPLETE DATASET FOR ANNOTATION FILES")
print("=" * 100)

# ============================================================
# 1. SEARCH EACH PROJECT
# ============================================================

for project_name in [
    "Brown_algae_Project",
    "Coral_Project",
    "Mixed_zone_Project",
]:

    matches = list(
        DATASET_ROOT.rglob(project_name)
    )

    if not matches:
        print()
        print(f"{project_name}: NOT FOUND")
        continue

    project_dir = matches[0]

    print()
    print("=" * 100)
    print(project_name)
    print("=" * 100)

    print("Project path:")
    print(project_dir)

    # --------------------------------------------------------
    # TIFF files
    # --------------------------------------------------------

    tif_files = list(
        project_dir.rglob("*.tif")
    )

    tiff_files = list(
        project_dir.rglob("*.tiff")
    )

    all_tifs = tif_files + tiff_files

    print()
    print(
        "Total TIFF annotation candidates:",
        len(all_tifs)
    )

    # --------------------------------------------------------
    # PNG files
    # --------------------------------------------------------

    png_files = list(
        project_dir.rglob("*.png")
    )

    print(
        "Total PNG files recursively:",
        len(png_files)
    )

    # --------------------------------------------------------
    # Relevant directory names
    # --------------------------------------------------------

    relevant_dirs = []

    keywords = [
        "mask",
        "ground",
        "truth",
        "qupath",
        "annot",
        "label",
    ]

    for path in project_dir.rglob("*"):

        if not path.is_dir():
            continue

        name_lower = path.name.lower()

        if any(
            keyword in name_lower
            for keyword in keywords
        ):
            relevant_dirs.append(path)

    print()
    print("Potential annotation directories:")

    if relevant_dirs:

        for path in relevant_dirs:
            print("  ", path)

    else:
        print("  NONE FOUND")

    # --------------------------------------------------------
    # Show first 30 TIFF paths
    # --------------------------------------------------------

    print()
    print("First TIFF files:")

    if all_tifs:

        for path in all_tifs[:30]:
            print("  ", path)

    else:
        print("  NONE")

    # --------------------------------------------------------
    # TIFF parent directory frequency
    # --------------------------------------------------------

    if all_tifs:

        parent_counts = Counter(
            str(path.parent)
            for path in all_tifs
        )

        print()
        print("Most common TIFF parent directories:")

        for parent, count in parent_counts.most_common(20):
            print(
                f"{count:5d}  {parent}"
            )


# ============================================================
# 2. GLOBAL SEARCH
# ============================================================

print()
print("=" * 100)
print("GLOBAL ANNOTATION SEARCH")
print("=" * 100)

all_tifs = (
    list(DATASET_ROOT.rglob("*.tif"))
    + list(DATASET_ROOT.rglob("*.tiff"))
)

print()
print(
    "TOTAL TIFF FILES IN ENTIRE DATASET:",
    len(all_tifs)
)

print()

suffix_counts = Counter()

for path in all_tifs:

    name = path.name.lower()

    if "coral" in name:
        suffix_counts["Coral"] += 1

    if (
        "brown" in name
        or "algae" in name
    ):
        suffix_counts["Brown algae"] += 1

    if "sand" in name:
        suffix_counts["Sand"] += 1

print("TIFF filenames containing class terms:")

for key, value in suffix_counts.items():
    print(
        f"{key:15s}: {value}"
    )

print()
print("=" * 100)
print("DONE")
print("=" * 100)