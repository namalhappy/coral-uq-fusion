from pathlib import Path
import hashlib
import json
import shutil

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


DATA_ROOT = Path(r"data/Selected")
SPLIT_FILE = Path(
    r"Results/ResNet34_Selected276/dataset_split.csv"
)
RESNET_CKPT = Path(
    r"Models/ResNet34_Selected276/best_unet_resnet34_selected276.pth"
)
DINO_CKPT = Path(
    r"Models/DINOv3_Selected276/best_dinov3_vits16_selected276.pth"
)
GATE_CKPT = Path(
    r"Models/ClassAwareGate_Selected276/best_class_aware_gate_selected276.pth"
)

OUT = Path(r"Results/MASTER_FINAL_EVALUATION")
PRED_DIR = OUT / "predictions"

MODEL_ID = "vit_small_patch16_dinov3.lvd1689m"
OUT_INDICES = (2, 5, 8, 11)

SEED = 42
IMAGE_SIZE = 512
NUM_CLASSES = 3
CLASS_NAMES = ["Coral", "BrownAlgae", "Sand"]
IGNORE_INDEX = 255
BOUNDARY_WIDTH = 3
BATCH_SIZE = 1
NUM_WORKERS = 0
AMP = True
RESET_OUTPUT = True
USE_GATE_IF_AVAILABLE = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = AMP and DEVICE.type == "cuda"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class TestDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image"], cv2.IMREAD_COLOR)
        mask = cv2.imread(row["semantic_mask"], cv2.IMREAD_UNCHANGED)

        if image is None:
            raise RuntimeError(f"Could not read {row['image']}")
        if mask is None:
            raise RuntimeError(f"Could not read {row['semantic_mask']}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(
            image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
        )

        if mask.ndim == 3:
            mask = mask[..., 0]
        mask = cv2.resize(
            mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST
        )

        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()
        mask = torch.from_numpy(mask.astype(np.int64))

        return image, mask, row["sample_id"], row["zone"]


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        x = F.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False
        )
        return self.block(x)


class DINOv3Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            MODEL_ID,
            pretrained=False,
            features_only=True,
            out_indices=OUT_INDICES,
        )
        channels = self.backbone.feature_info.channels()

        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, 64, 1, bias=False),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            )
            for ch in channels
        ])
        self.fusion = ConvBlock(64 * len(channels), 128)
        self.decoder = nn.Sequential(
            UpBlock(128, 96),
            UpBlock(96, 64),
            UpBlock(64, 48),
            UpBlock(48, 32),
        )
        self.head = nn.Conv2d(32, NUM_CLASSES, 1)

    def forward(self, x):
        input_size = x.shape[-2:]
        features = self.backbone(x)
        features = [
            proj(feat) for proj, feat in zip(self.projections, features)
        ]
        size = features[0].shape[-2:]

        features = [
            feat if feat.shape[-2:] == size else F.interpolate(
                feat, size, mode="bilinear", align_corners=False
            )
            for feat in features
        ]

        x = self.fusion(torch.cat(features, dim=1))
        x = self.decoder(x)
        x = self.head(x)

        if x.shape[-2:] != input_size:
            x = F.interpolate(
                x, input_size, mode="bilinear", align_corners=False
            )
        return x


class ClassAwareGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(8, 32, 1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, 1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, NUM_CLASSES * 2, 1),
        )

    def forward(self, features, p_r, p_d):
        b, _, h, w = features.shape
        logits = self.net(features).view(b, 2, NUM_CLASSES, h, w)
        weights = torch.softmax(logits, dim=1)

        fused = weights[:, 0] * p_r + weights[:, 1] * p_d
        fused /= fused.sum(dim=1, keepdim=True).clamp_min(1e-7)
        return fused, weights


def load_models():
    res_ckpt = torch.load(RESNET_CKPT, map_location="cpu")
    dino_ckpt = torch.load(DINO_CKPT, map_location="cpu")

    resnet = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
    )
    resnet.load_state_dict(res_ckpt["model_state_dict"])
    resnet = resnet.to(DEVICE).eval()

    dino = DINOv3Segmenter()
    dino.load_state_dict(dino_ckpt["model_state_dict"])
    dino = dino.to(DEVICE).eval()

    gate = None
    gate_ckpt = None

    if USE_GATE_IF_AVAILABLE and GATE_CKPT.exists():
        gate_ckpt = torch.load(GATE_CKPT, map_location="cpu")
        gate = ClassAwareGate()
        gate.load_state_dict(gate_ckpt["model_state_dict"])
        gate = gate.to(DEVICE).eval()

    return resnet, dino, gate, res_ckpt, dino_ckpt, gate_ckpt


def entropy_torch(probs):
    p = probs.clamp_min(1e-7)
    return -(p * p.log()).sum(1, keepdim=True) / np.log(NUM_CLASSES)


def entropy_numpy(probs):
    p = np.clip(probs, 1e-7, 1.0)
    return -(p * np.log(p)).sum(0) / np.log(NUM_CLASSES)


def uq_fusion(p_r, p_d):
    h_r = entropy_torch(p_r)
    h_d = entropy_torch(p_d)

    r_r = (1.0 - h_r).clamp_min(1e-6)
    r_d = (1.0 - h_d).clamp_min(1e-6)
    denom = r_r + r_d

    w_r = r_r / denom
    w_d = r_d / denom
    fused = w_r * p_r + w_d * p_d
    fused /= fused.sum(dim=1, keepdim=True).clamp_min(1e-7)

    return fused, h_r, h_d, w_r, w_d


def update_confusion(cm, pred, target):
    valid = target != IGNORE_INDEX
    y = target[valid].reshape(-1)
    p = pred[valid].reshape(-1)
    values = NUM_CLASSES * y + p
    cm += np.bincount(
        values, minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def metrics_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp

    precision = np.divide(
        tp, tp + fp,
        out=np.full(NUM_CLASSES, np.nan),
        where=(tp + fp) > 0,
    )
    recall = np.divide(
        tp, tp + fn,
        out=np.full(NUM_CLASSES, np.nan),
        where=(tp + fn) > 0,
    )
    iou = np.divide(
        tp, tp + fp + fn,
        out=np.full(NUM_CLASSES, np.nan),
        where=(tp + fp + fn) > 0,
    )
    dice = np.divide(
        2 * tp, 2 * tp + fp + fn,
        out=np.full(NUM_CLASSES, np.nan),
        where=(2 * tp + fp + fn) > 0,
    )

    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "mIoU": float(np.nanmean(iou)),
        "mDice": float(np.nanmean(dice)),
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
    }


def boundary_mask(target):
    valid = target != IGNORE_INDEX
    boundary = np.zeros_like(valid, dtype=bool)

    diff = (
        valid[:, 1:] & valid[:, :-1] &
        (target[:, 1:] != target[:, :-1])
    )
    boundary[:, 1:] |= diff
    boundary[:, :-1] |= diff

    diff = (
        valid[1:, :] & valid[:-1, :] &
        (target[1:, :] != target[:-1, :])
    )
    boundary[1:, :] |= diff
    boundary[:-1, :] |= diff

    kernel = np.ones(
        (2 * BOUNDARY_WIDTH + 1, 2 * BOUNDARY_WIDTH + 1), np.uint8
    )
    boundary = cv2.dilate(
        boundary.astype(np.uint8), kernel, iterations=1
    ).astype(bool)

    return boundary & valid


def uncertainty_stats(entropy, error):
    entropy = entropy.astype(np.float64)
    error = error.astype(np.uint8)

    correct = error == 0
    wrong = error == 1

    mean_all = float(entropy.mean())
    mean_correct = float(entropy[correct].mean()) if correct.any() else np.nan
    mean_error = float(entropy[wrong].mean()) if wrong.any() else np.nan

    if correct.any() and wrong.any():
        auroc = float(roc_auc_score(error, entropy))
        auprc = float(average_precision_score(error, entropy))
    else:
        auroc = np.nan
        auprc = np.nan

    ratio = (
        mean_error / mean_correct
        if mean_correct > 0 and np.isfinite(mean_error)
        else np.nan
    )
    increase = (
        100 * (mean_error - mean_correct) / mean_correct
        if mean_correct > 0 and np.isfinite(mean_error)
        else np.nan
    )

    return {
        "error_rate": float(error.mean()),
        "mean_entropy_all": mean_all,
        "mean_entropy_correct": mean_correct,
        "mean_entropy_error": mean_error,
        "error_correct_entropy_ratio": ratio,
        "entropy_increase_percent": increase,
        "AUROC": auroc,
        "AUPRC": auprc,
        "random_AUPRC": float(error.mean()),
        "rank_biserial": 2 * auroc - 1 if np.isfinite(auroc) else np.nan,
    }


def uncertainty_deciles(entropy, error):
    order = np.argsort(entropy, kind="stable")
    groups = np.array_split(order, 10)
    rows = []

    for i, idx in enumerate(groups, 1):
        h = entropy[idx]
        e = error[idx]
        rows.append({
            "decile": i,
            "pixel_count": len(idx),
            "mean_entropy": float(h.mean()),
            "min_entropy": float(h.min()),
            "max_entropy": float(h.max()),
            "error_rate": float(e.mean()),
        })

    return rows


def main():
    for path in [SPLIT_FILE, RESNET_CKPT, DINO_CKPT]:
        if not path.exists():
            raise FileNotFoundError(path)

    if RESET_OUTPUT and OUT.exists():
        shutil.rmtree(OUT)

    OUT.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SPLIT_FILE)
    if len(df) != 276:
        raise RuntimeError(f"Expected 276 samples, found {len(df)}")

    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    if len(test_df) != 28:
        raise RuntimeError(f"Expected 28 test samples, found {len(test_df)}")

    test_df.to_csv(OUT / "Master_Test_Set_Manifest.csv", index=False)

    print("MASTER FINAL EVALUATION")
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {props.total_memory / 1024 ** 3:.1f} GB")

    print(f"Dataset: {DATA_ROOT}")
    print(f"Test images: {len(test_df)}")

    resnet, dino, gate, res_ckpt, dino_ckpt, gate_ckpt = load_models()

    models = ["ResNet34", "DINOv3", "Equal fusion", "UQ fusion"]
    if gate is not None:
        models.append("Class-aware gate")

    print(f"Models: {', '.join(models)}")

    loader = DataLoader(
        TestDataset(test_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    cms = {
        name: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for name in models
    }
    uncertainty_h = {name: [] for name in models}
    uncertainty_e = {name: [] for name in models}

    true_class_pixels = np.zeros(NUM_CLASSES, dtype=np.int64)
    ignored_pixels = 0
    valid_pixels_total = 0

    comp = {
        c: {
            "both_correct": 0,
            "resnet_only": 0,
            "dino_only": 0,
            "both_wrong": 0,
            "total": 0,
        }
        for c in range(NUM_CLASSES)
    }

    oracle_correct = 0
    disagreement = 0

    agreement_groups = {
        name: {"count": 0, "sum_h_r": 0.0, "sum_h_d": 0.0}
        for name in [
            "agree",
            "disagree",
            "both_correct",
            "resnet_only_correct",
            "dino_only_correct",
            "both_wrong",
        ]
    }

    region_stats = {
        model: {
            "boundary": {"correct": 0, "total": 0},
            "interior": {"correct": 0, "total": 0},
        }
        for model in models
    }
    class_region_stats = {
        model: {
            c: {
                "boundary": {"correct": 0, "total": 0},
                "interior": {"correct": 0, "total": 0},
            }
            for c in range(NUM_CLASSES)
        }
        for model in models
    }

    per_image_rows = []

    for images, targets, sample_ids, zones in tqdm(
        loader, desc="Fresh inference"
    ):
        images = images.to(DEVICE, non_blocking=True)
        target = targets[0].numpy()
        sid = sample_ids[0]
        zone = zones[0]

        with torch.no_grad():
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=AMP,
            ):
                p_r = torch.softmax(resnet(images), dim=1)
                p_d = torch.softmax(dino(images), dim=1)

                p_equal = (p_r + p_d) / 2
                p_uq, h_r_t, h_d_t, w_r, w_d = uq_fusion(p_r, p_d)

                probabilities = {
                    "ResNet34": p_r,
                    "DINOv3": p_d,
                    "Equal fusion": p_equal,
                    "UQ fusion": p_uq,
                }

                if gate is not None:
                    gate_features = torch.cat(
                        [p_r, p_d, h_r_t, h_d_t], dim=1
                    )
                    p_gate, _ = gate(gate_features, p_r, p_d)
                    probabilities["Class-aware gate"] = p_gate

        probs_np = {
            name: prob[0].float().cpu().numpy()
            for name, prob in probabilities.items()
        }
        preds = {
            name: prob.argmax(axis=0).astype(np.uint8)
            for name, prob in probs_np.items()
        }
        entropies = {
            name: entropy_numpy(prob).astype(np.float32)
            for name, prob in probs_np.items()
        }

        valid = target != IGNORE_INDEX
        boundary = boundary_mask(target)
        interior = valid & ~boundary

        valid_count = int(valid.sum())
        ignore_count = int((~valid).sum())
        valid_pixels_total += valid_count
        ignored_pixels += ignore_count

        for c in range(NUM_CLASSES):
            true_class_pixels[c] += int((target == c).sum())

        for name in models:
            update_confusion(cms[name], preds[name], target)

            err = (preds[name] != target) & valid
            uncertainty_h[name].append(entropies[name][valid])
            uncertainty_e[name].append(err[valid].astype(np.uint8))

            for region_name, region in [
                ("boundary", boundary),
                ("interior", interior),
            ]:
                total = int(region.sum())
                correct = int(
                    ((preds[name] == target) & region).sum()
                )
                region_stats[name][region_name]["total"] += total
                region_stats[name][region_name]["correct"] += correct

                for c in range(NUM_CLASSES):
                    cmask = region & (target == c)
                    n = int(cmask.sum())
                    n_correct = int(
                        ((preds[name] == target) & cmask).sum()
                    )
                    class_region_stats[name][c][region_name]["total"] += n
                    class_region_stats[name][c][region_name]["correct"] += (
                        n_correct
                    )

        pred_r = preds["ResNet34"]
        pred_d = preds["DINOv3"]
        correct_r = (pred_r == target) & valid
        correct_d = (pred_d == target) & valid

        oracle = correct_r | correct_d
        oracle_correct += int(oracle.sum())
        disagreement += int(((pred_r != pred_d) & valid).sum())

        for c in range(NUM_CLASSES):
            mask_c = target == c
            r = correct_r & mask_c
            d = correct_d & mask_c

            comp[c]["both_correct"] += int((r & d).sum())
            comp[c]["resnet_only"] += int((r & ~d).sum())
            comp[c]["dino_only"] += int((~r & d).sum())
            comp[c]["both_wrong"] += int((~r & ~d & mask_c).sum())
            comp[c]["total"] += int(mask_c.sum())

        h_r = entropies["ResNet34"]
        h_d = entropies["DINOv3"]

        group_masks = {
            "agree": valid & (pred_r == pred_d),
            "disagree": valid & (pred_r != pred_d),
            "both_correct": correct_r & correct_d,
            "resnet_only_correct": correct_r & ~correct_d,
            "dino_only_correct": ~correct_r & correct_d,
            "both_wrong": valid & ~correct_r & ~correct_d,
        }

        for name, mask in group_masks.items():
            n = int(mask.sum())
            agreement_groups[name]["count"] += n
            agreement_groups[name]["sum_h_r"] += float(h_r[mask].sum())
            agreement_groups[name]["sum_h_d"] += float(h_d[mask].sum())

        row = {
            "sample_id": sid,
            "zone": zone,
            "valid_pixels": valid_count,
            "ignored_pixels": ignore_count,
            "boundary_pixels": int(boundary.sum()),
            "interior_pixels": int(interior.sum()),
        }

        for name in models:
            local_cm = np.zeros(
                (NUM_CLASSES, NUM_CLASSES), dtype=np.int64
            )
            update_confusion(local_cm, preds[name], target)
            m = metrics_from_cm(local_cm)

            prefix = (
                name.lower()
                .replace(" ", "_")
                .replace("-", "_")
            )
            row[f"{prefix}_accuracy"] = m["accuracy"]
            row[f"{prefix}_mIoU"] = m["mIoU"]
            row[f"{prefix}_mDice"] = m["mDice"]

        per_image_rows.append(row)

        save_data = {
            "target": target.astype(np.uint8),
            "valid": valid.astype(np.uint8),
            "boundary": boundary.astype(np.uint8),
            "resnet_prob": probs_np["ResNet34"].astype(np.float16),
            "dino_prob": probs_np["DINOv3"].astype(np.float16),
            "equal_prob": probs_np["Equal fusion"].astype(np.float16),
            "uq_prob": probs_np["UQ fusion"].astype(np.float16),
            "resnet_entropy": entropies["ResNet34"].astype(np.float16),
            "dino_entropy": entropies["DINOv3"].astype(np.float16),
            "uq_entropy": entropies["UQ fusion"].astype(np.float16),
        }

        if gate is not None:
            save_data["gate_prob"] = probs_np[
                "Class-aware gate"
            ].astype(np.float16)

        np.savez_compressed(PRED_DIR / f"{sid}.npz", **save_data)

    overall_rows = []
    class_rows = []
    confusion_rows = []

    for name in models:
        metrics = metrics_from_cm(cms[name])

        overall_rows.append({
            "model": name,
            "pixel_accuracy": metrics["accuracy"],
            "mIoU": metrics["mIoU"],
            "mDice": metrics["mDice"],
        })

        for c, class_name in enumerate(CLASS_NAMES):
            class_rows.append({
                "model": name,
                "class": class_name,
                "IoU": metrics["iou"][c],
                "Dice": metrics["dice"][c],
                "Precision": metrics["precision"][c],
                "Recall": metrics["recall"][c],
                "pixels": int(cms[name][c].sum()),
            })

            row_total = max(int(cms[name][c].sum()), 1)
            for p, pred_name in enumerate(CLASS_NAMES):
                confusion_rows.append({
                    "model": name,
                    "true_class": class_name,
                    "predicted_class": pred_name,
                    "count": int(cms[name][c, p]),
                    "row_percentage": (
                        100 * cms[name][c, p] / row_total
                    ),
                })

    pd.DataFrame(overall_rows).to_csv(
        OUT / "Master_Overall_Metrics.csv", index=False
    )
    pd.DataFrame(class_rows).to_csv(
        OUT / "Master_Class_Metrics.csv", index=False
    )
    pd.DataFrame(confusion_rows).to_csv(
        OUT / "Master_Confusion_Matrices.csv", index=False
    )

    complementarity_rows = []

    for c, class_name in enumerate(CLASS_NAMES):
        total = comp[c]["total"]

        complementarity_rows.append({
            "class": class_name,
            "pixels": total,
            "both_correct_count": comp[c]["both_correct"],
            "resnet_only_count": comp[c]["resnet_only"],
            "dino_only_count": comp[c]["dino_only"],
            "both_wrong_count": comp[c]["both_wrong"],
            "both_correct_percent": (
                100 * comp[c]["both_correct"] / total
            ),
            "resnet_only_percent": (
                100 * comp[c]["resnet_only"] / total
            ),
            "dino_only_percent": (
                100 * comp[c]["dino_only"] / total
            ),
            "both_wrong_percent": (
                100 * comp[c]["both_wrong"] / total
            ),
            "oracle_recall": (
                (comp[c]["both_correct"]
                 + comp[c]["resnet_only"]
                 + comp[c]["dino_only"]) / total
            ),
            "oracle_recall_percent": (
                100 * (
                    comp[c]["both_correct"]
                    + comp[c]["resnet_only"]
                    + comp[c]["dino_only"]
                ) / total
            ),
        })

    pd.DataFrame(complementarity_rows).to_csv(
        OUT / "Master_Class_Complementarity.csv", index=False
    )

    overall_metrics = {
        row["model"]: row for row in overall_rows
    }
    best_individual = max(
        overall_metrics["ResNet34"]["pixel_accuracy"],
        overall_metrics["DINOv3"]["pixel_accuracy"],
    )
    oracle_accuracy = oracle_correct / valid_pixels_total

    oracle_rows = [
        {"metric": "ResNet34_accuracy",
         "value": overall_metrics["ResNet34"]["pixel_accuracy"]},
        {"metric": "DINOv3_accuracy",
         "value": overall_metrics["DINOv3"]["pixel_accuracy"]},
        {"metric": "best_individual_accuracy",
         "value": best_individual},
        {"metric": "oracle_accuracy", "value": oracle_accuracy},
        {"metric": "oracle_gain_over_best",
         "value": oracle_accuracy - best_individual},
        {"metric": "disagreement_rate",
         "value": disagreement / valid_pixels_total},
    ]

    for c, class_name in enumerate(CLASS_NAMES):
        total = comp[c]["total"]
        oracle_class = (
            comp[c]["both_correct"]
            + comp[c]["resnet_only"]
            + comp[c]["dino_only"]
        ) / total

        oracle_rows.append({
            "metric": f"oracle_recall_{class_name}",
            "value": oracle_class,
        })

    pd.DataFrame(oracle_rows).to_csv(
        OUT / "Master_Oracle_Analysis.csv", index=False
    )

    agreement_rows = []

    for name, values in agreement_groups.items():
        n = values["count"]

        agreement_rows.append({
            "group": name,
            "pixels": n,
            "percentage": 100 * n / valid_pixels_total,
            "mean_resnet_entropy": (
                values["sum_h_r"] / n if n else np.nan
            ),
            "mean_dino_entropy": (
                values["sum_h_d"] / n if n else np.nan
            ),
        })

    pd.DataFrame(agreement_rows).to_csv(
        OUT / "Master_Entropy_Agreement.csv", index=False
    )

    uncertainty_summary = []
    decile_rows = []

    for name in models:
        h = np.concatenate(uncertainty_h[name]).astype(np.float32)
        e = np.concatenate(uncertainty_e[name]).astype(np.uint8)

        stats = uncertainty_stats(h, e)
        uncertainty_summary.append({"model": name, **stats})

        for row in uncertainty_deciles(h, e):
            decile_rows.append({"model": name, **row})

        del h, e

    pd.DataFrame(uncertainty_summary).to_csv(
        OUT / "Master_Uncertainty_Summary.csv", index=False
    )
    pd.DataFrame(decile_rows).to_csv(
        OUT / "Master_Uncertainty_Deciles.csv", index=False
    )

    boundary_rows = []
    class_boundary_rows = []

    for name in models:
        for region in ["boundary", "interior"]:
            values = region_stats[name][region]
            total = values["total"]

            boundary_rows.append({
                "model": name,
                "region": region,
                "pixels": total,
                "correct_pixels": values["correct"],
                "accuracy": (
                    values["correct"] / total if total else np.nan
                ),
            })

            for c, class_name in enumerate(CLASS_NAMES):
                values = class_region_stats[name][c][region]
                total = values["total"]

                class_boundary_rows.append({
                    "model": name,
                    "class": class_name,
                    "region": region,
                    "pixels": total,
                    "correct_pixels": values["correct"],
                    "recall": (
                        values["correct"] / total
                        if total else np.nan
                    ),
                })

    pd.DataFrame(boundary_rows).to_csv(
        OUT / "Master_Boundary_Interior.csv", index=False
    )
    pd.DataFrame(class_boundary_rows).to_csv(
        OUT / "Master_Class_Boundary_Interior.csv", index=False
    )
    pd.DataFrame(per_image_rows).to_csv(
        OUT / "Master_Per_Image_Metrics.csv", index=False
    )

    distribution_rows = []

    for c, name in enumerate(CLASS_NAMES):
        distribution_rows.append({
            "class": name,
            "pixels": int(true_class_pixels[c]),
            "percentage": (
                100 * true_class_pixels[c] / valid_pixels_total
            ),
        })

    pd.DataFrame(distribution_rows).to_csv(
        OUT / "Master_Test_Class_Distribution.csv", index=False
    )

    manifest = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "seed": SEED,
        "device": str(DEVICE),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "dataset_root": str(DATA_ROOT),
        "split_file": str(SPLIT_FILE),
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "ignore_index": IGNORE_INDEX,
        "boundary_width": BOUNDARY_WIDTH,
        "number_test_images": len(test_df),
        "evaluated_pixels": valid_pixels_total,
        "ignored_pixels": ignored_pixels,
        "test_images": test_df["sample_id"].tolist(),
        "resnet_checkpoint": str(RESNET_CKPT),
        "resnet_sha256": sha256_file(RESNET_CKPT),
        "resnet_checkpoint_epoch": res_ckpt.get("epoch"),
        "resnet_checkpoint_val_mIoU": res_ckpt.get("val_mIoU"),
        "dino_checkpoint": str(DINO_CKPT),
        "dino_sha256": sha256_file(DINO_CKPT),
        "dino_model_id": MODEL_ID,
        "dino_checkpoint_epoch": dino_ckpt.get("epoch"),
        "dino_checkpoint_val_mIoU": dino_ckpt.get("val_mIoU"),
        "gate_included": gate is not None,
        "gate_checkpoint": str(GATE_CKPT) if gate is not None else None,
        "gate_sha256": (
            sha256_file(GATE_CKPT) if gate is not None else None
        ),
        "gate_checkpoint_epoch": (
            gate_ckpt.get("epoch") if gate_ckpt else None
        ),
        "gate_checkpoint_val_mIoU": (
            gate_ckpt.get("val_mIoU") if gate_ckpt else None
        ),
        "fresh_inference": True,
        "prediction_cache_used": False,
        "evaluation_note": (
            "All methods evaluated on the same fixed 28-image held-out "
            "test set. Pixels labeled 255 were excluded."
        ),
    }

    (OUT / "MASTER_EVALUATION_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    summary_lines = [
        "MASTER FINAL EVALUATION",
        "",
        f"Test images: {len(test_df)}",
        f"Evaluated pixels: {valid_pixels_total:,}",
        f"Ignored pixels: {ignored_pixels:,}",
        "",
    ]

    for row in overall_rows:
        summary_lines.append(
            f"{row['model']:<18} "
            f"Acc={row['pixel_accuracy']:.4f} "
            f"mIoU={row['mIoU']:.4f} "
            f"mDice={row['mDice']:.4f}"
        )

    summary_lines.extend([
        "",
        f"ResNet/DINO disagreement: "
        f"{100 * disagreement / valid_pixels_total:.2f}%",
        f"Oracle accuracy: {oracle_accuracy:.4f}",
        f"Oracle gain over best individual: "
        f"{oracle_accuracy - best_individual:.4f}",
    ])

    (OUT / "MASTER_PUBLICATION_SUMMARY.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    print("\nFinal results")
    for row in overall_rows:
        print(
            f"{row['model']:<18} "
            f"Acc={row['pixel_accuracy']:.4f} "
            f"mIoU={row['mIoU']:.4f} "
            f"mDice={row['mDice']:.4f}"
        )

    print(
        f"\nDisagreement: "
        f"{100 * disagreement / valid_pixels_total:.2f}%"
    )
    print(f"Oracle accuracy: {oracle_accuracy:.4f}")
    print(f"Evaluated pixels: {valid_pixels_total:,}")
    print(f"Ignored pixels: {ignored_pixels:,}")
    print(f"\nResults: {OUT}")


if __name__ == "__main__":
    main()