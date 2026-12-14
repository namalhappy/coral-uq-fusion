from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd


INVENTORY = Path(
    r"Results/dataset_audit_260825_complete/complete_276_dataset_inventory.csv"
)
OUT = Path(r"data/Selected")

IMAGE_DIR = OUT / "images"
SEMANTIC_DIR = OUT / "masks_semantic"
BINARY_DIRS = {
    "Coral": OUT / "masks_binary" / "Coral",
    "BrownAlgae": OUT / "masks_binary" / "BrownAlgae",
    "Sand": OUT / "masks_binary" / "Sand",
}
META_DIR = OUT / "metadata"

CLASS_IDS = {"Coral": 0, "BrownAlgae": 1, "Sand": 2}
IGNORE_INDEX = 255
ZONE_PREFIX = {
    "Brown_algae_zone": "BA",
    "Coral_zone": "CO",
    "Mixed_zone": "MX",
}
RESET_OUTPUT = True


def read_mask(path):
    path = Path(path)
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise RuntimeError(f"Could not read mask: {path}")
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    return (mask > 0).astype(np.uint8)


def sample_name(zone, filename):
    if zone not in ZONE_PREFIX:
        raise ValueError(f"Unknown zone: {zone}")
    return f"{ZONE_PREFIX[zone]}_{Path(filename).stem}"


def save_mask(path, mask):
    if not cv2.imwrite(str(path), mask):
        raise RuntimeError(f"Could not write: {path}")


def main():
    if not INVENTORY.exists():
        raise FileNotFoundError(f"Inventory not found: {INVENTORY}")

    if RESET_OUTPUT and OUT.exists():
        print(f"Removing old Selected dataset: {OUT}")
        shutil.rmtree(OUT)

    for path in [IMAGE_DIR, SEMANTIC_DIR, META_DIR, *BINARY_DIRS.values()]:
        path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INVENTORY)
    required = [
        "zone", "project", "filename", "image_path", "coral_mask",
        "brown_algae_mask", "sand_mask", "complete_triplet",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing inventory columns: {missing}")

    df = df[df["complete_triplet"].astype(bool)].copy()
    df = df.sort_values(["zone", "project", "filename"]).reset_index(drop=True)

    if len(df) != 276:
        raise RuntimeError(f"Expected 276 complete samples, found {len(df)}")

    records = []
    overlap_records = []
    totals = {"Coral": 0, "BrownAlgae": 0, "Sand": 0, "Ignore": 0}

    print(f"Creating dataset from {len(df)} samples...")

    for i, row in df.iterrows():
        sid = sample_name(row["zone"], row["filename"])
        image_src = Path(row["image_path"])
        mask_src = {
            "Coral": Path(row["coral_mask"]),
            "BrownAlgae": Path(row["brown_algae_mask"]),
            "Sand": Path(row["sand_mask"]),
        }

        if not image_src.exists():
            raise FileNotFoundError(image_src)
        for path in mask_src.values():
            if not path.exists():
                raise FileNotFoundError(path)

        image_dst = IMAGE_DIR / f"{sid}.png"
        semantic_dst = SEMANTIC_DIR / f"{sid}.png"
        binary_dst = {
            name: BINARY_DIRS[name] / f"{sid}.tif"
            for name in CLASS_IDS
        }

        shutil.copy2(image_src, image_dst)

        masks = {name: read_mask(path) for name, path in mask_src.items()}
        shapes = {mask.shape for mask in masks.values()}
        if len(shapes) != 1:
            raise RuntimeError(f"Mask shape mismatch: {sid}")

        image = cv2.imread(str(image_src), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {image_src}")

        h, w = masks["Coral"].shape
        if image.shape[:2] != (h, w):
            raise RuntimeError(
                f"Image/mask shape mismatch for {sid}: "
                f"image={image.shape[:2]}, mask={(h, w)}"
            )

        for name, mask in masks.items():
            save_mask(binary_dst[name], (mask * 255).astype(np.uint8))

        stack = np.stack(
            [masks["Coral"], masks["BrownAlgae"], masks["Sand"]], axis=0
        )
        count = stack.sum(axis=0)
        overlap = count > 1
        unlabeled = count == 0
        exclusive = count == 1

        semantic = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
        for name, class_id in CLASS_IDS.items():
            semantic[exclusive & (masks[name] > 0)] = class_id

        save_mask(semantic_dst, semantic)

        counts = {
            name: int((semantic == class_id).sum())
            for name, class_id in CLASS_IDS.items()
        }
        ignore_pixels = int((semantic == IGNORE_INDEX).sum())
        overlap_pixels = int(overlap.sum())
        unlabeled_pixels = int(unlabeled.sum())

        for name in CLASS_IDS:
            totals[name] += counts[name]
        totals["Ignore"] += ignore_pixels

        records.append({
            "sample_id": sid,
            "zone": row["zone"],
            "project": row["project"],
            "original_filename": row["filename"],
            "image": str(image_dst),
            "semantic_mask": str(semantic_dst),
            "coral_mask": str(binary_dst["Coral"]),
            "brown_algae_mask": str(binary_dst["BrownAlgae"]),
            "sand_mask": str(binary_dst["Sand"]),
            "height": h,
            "width": w,
            "coral_pixels": counts["Coral"],
            "brown_algae_pixels": counts["BrownAlgae"],
            "sand_pixels": counts["Sand"],
            "ignore_pixels": ignore_pixels,
            "overlap_pixels_original": overlap_pixels,
            "unlabeled_pixels_original": unlabeled_pixels,
            "original_image": str(image_src),
            "original_coral_mask": str(mask_src["Coral"]),
            "original_brown_algae_mask": str(mask_src["BrownAlgae"]),
            "original_sand_mask": str(mask_src["Sand"]),
        })

        overlap_records.append({
            "sample_id": sid,
            "zone": row["zone"],
            "overlap_pixels": overlap_pixels,
            "unlabeled_pixels": unlabeled_pixels,
            "total_pixels": h * w,
            "overlap_fraction": overlap_pixels / (h * w),
        })

        print(
            f"[{i + 1:3d}/276] {sid:<18} "
            f"overlap={overlap_pixels:5d} ignore={ignore_pixels:5d}"
        )

    manifest = pd.DataFrame(records)
    overlap_df = pd.DataFrame(overlap_records)

    valid_pixels = sum(totals[name] for name in CLASS_IDS)
    total_pixels = valid_pixels + totals["Ignore"]

    class_summary = pd.DataFrame([
        {
            "class_id": CLASS_IDS[name],
            "class_name": name,
            "pixels": totals[name],
            "percentage_valid": 100 * totals[name] / valid_pixels,
        }
        for name in CLASS_IDS
    ] + [{
        "class_id": IGNORE_INDEX,
        "class_name": "Ignore",
        "pixels": totals["Ignore"],
        "percentage_valid": np.nan,
    }])

    zone_summary = manifest.groupby(["zone", "project"], as_index=False).agg(
        images=("sample_id", "count"),
        coral_pixels=("coral_pixels", "sum"),
        brown_algae_pixels=("brown_algae_pixels", "sum"),
        sand_pixels=("sand_pixels", "sum"),
        ignore_pixels=("ignore_pixels", "sum"),
    )

    manifest.to_csv(META_DIR / "dataset_manifest.csv", index=False)
    class_summary.to_csv(META_DIR / "class_summary.csv", index=False)
    zone_summary.to_csv(META_DIR / "zone_summary.csv", index=False)
    overlap_df.to_csv(META_DIR / "overlap_summary.csv", index=False)

    readme = f"""CORAL BENTHIC SEGMENTATION DATASET

Samples: {len(manifest)}

Sample prefixes:
BA = Brown_algae_zone
CO = Coral_zone
MX = Mixed_zone

Semantic labels:
0 = Coral
1 = BrownAlgae
2 = Sand
255 = Ignore

Overlap handling:
Pixels assigned to more than one source class are encoded as 255 and must
be excluded from training loss and evaluation metrics.

Total pixels: {total_pixels:,}
Valid pixels: {valid_pixels:,}
Ignored pixels: {totals["Ignore"]:,}

Coral: {totals["Coral"]:,} ({100 * totals["Coral"] / valid_pixels:.2f}%)
BrownAlgae: {totals["BrownAlgae"]:,} ({100 * totals["BrownAlgae"] / valid_pixels:.2f}%)
Sand: {totals["Sand"]:,} ({100 * totals["Sand"] / valid_pixels:.2f}%)

Original source:
data/Dataset2_updated_260825/Dataset2_updated_260825
"""
    (META_DIR / "README.txt").write_text(readme, encoding="utf-8")

    counts = {
        "images": len(list(IMAGE_DIR.glob("*.png"))),
        "semantic": len(list(SEMANTIC_DIR.glob("*.png"))),
        "coral": len(list(BINARY_DIRS["Coral"].glob("*.tif"))),
        "brown": len(list(BINARY_DIRS["BrownAlgae"].glob("*.tif"))),
        "sand": len(list(BINARY_DIRS["Sand"].glob("*.tif"))),
    }
    if any(v != 276 for v in counts.values()):
        raise RuntimeError(f"Final file-count validation failed: {counts}")

    print("\nDataset created successfully")
    print(f"Location     : {OUT}")
    print(f"Samples      : {len(manifest)}")
    print(f"Valid pixels : {valid_pixels:,}")
    print(f"Ignore pixels: {totals['Ignore']:,}")
    print(
        f"Coral        : {totals['Coral']:,} "
        f"({100 * totals['Coral'] / valid_pixels:.2f}%)"
    )
    print(
        f"BrownAlgae   : {totals['BrownAlgae']:,} "
        f"({100 * totals['BrownAlgae'] / valid_pixels:.2f}%)"
    )
    print(
        f"Sand         : {totals['Sand']:,} "
        f"({100 * totals['Sand'] / valid_pixels:.2f}%)"
    )
    print(f"Manifest     : {META_DIR / 'dataset_manifest.csv'}")


if __name__ == "__main__":
    main()