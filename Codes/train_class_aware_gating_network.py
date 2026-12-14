from pathlib import Path
import json
import random
import shutil

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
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

RESULTS_DIR = Path(r"Results/ClassAwareGate_Selected276")
MODEL_DIR = Path(r"Models/ClassAwareGate_Selected276")
CACHE_DIR = RESULTS_DIR / "expert_cache"
RESNET_CACHE = CACHE_DIR / "resnet"
DINO_CACHE = CACHE_DIR / "dino"
BEST_MODEL = MODEL_DIR / "best_class_aware_gate_selected276.pth"

MODEL_ID = "vit_small_patch16_dinov3.lvd1689m"
OUT_INDICES = (2, 5, 8, 11)

SEED = 42
IMAGE_SIZE = 512
NUM_CLASSES = 3
CLASS_NAMES = ["Coral", "BrownAlgae", "Sand"]
IGNORE_INDEX = 255

BATCH_SIZE = 4
CACHE_BATCH_SIZE = 1
EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING = 10
NUM_WORKERS = 0
AMP = True
REBUILD_CACHE = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = AMP and DEVICE.type == "cuda"


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ImageDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image"], cv2.IMREAD_COLOR)

        if image is None:
            raise RuntimeError(f"Could not read {row['image']}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(
            image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
        )
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()

        return image, row["sample_id"]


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


def load_resnet():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
    )
    ckpt = torch.load(RESNET_CKPT, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(DEVICE).eval()


def load_dino():
    model = DINOv3Segmenter()
    ckpt = torch.load(DINO_CKPT, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(DEVICE).eval()


@torch.no_grad()
def cache_predictions(model, loader, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Caching {name} probabilities...")

    for images, sample_ids in tqdm(loader):
        images = images.to(DEVICE, non_blocking=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=AMP,
        ):
            probs = torch.softmax(model(images), dim=1)

        probs = probs.float().cpu().numpy().astype(np.float16)

        for i, sid in enumerate(sample_ids):
            np.save(out_dir / f"{sid}.npy", probs[i])


def cache_complete(cache_dir, sample_ids):
    return all((cache_dir / f"{sid}.npy").exists() for sid in sample_ids)


def build_cache(df):
    selected = df[df["split"].isin(["val", "test"])].copy()
    sample_ids = selected["sample_id"].tolist()

    if REBUILD_CACHE and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

    loader = DataLoader(
        ImageDataset(selected),
        batch_size=CACHE_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    if not cache_complete(RESNET_CACHE, sample_ids):
        model = load_resnet()
        cache_predictions(model, loader, RESNET_CACHE, "ResNet34")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("Using existing ResNet34 cache.")

    if not cache_complete(DINO_CACHE, sample_ids):
        model = load_dino()
        cache_predictions(model, loader, DINO_CACHE, "DINOv3")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("Using existing DINOv3 cache.")


def normalized_entropy(probs):
    p = probs.clamp_min(1e-7)
    return -(p * p.log()).sum(0, keepdim=True) / np.log(NUM_CLASSES)


def augment_triplet(p_r, p_d, mask):
    if random.random() < 0.5:
        p_r = torch.flip(p_r, dims=[2])
        p_d = torch.flip(p_d, dims=[2])
        mask = torch.flip(mask, dims=[1])

    if random.random() < 0.5:
        p_r = torch.flip(p_r, dims=[1])
        p_d = torch.flip(p_d, dims=[1])
        mask = torch.flip(mask, dims=[0])

    k = random.randint(0, 3)
    if k:
        p_r = torch.rot90(p_r, k, dims=[1, 2])
        p_d = torch.rot90(p_d, k, dims=[1, 2])
        mask = torch.rot90(mask, k, dims=[0, 1])

    return p_r, p_d, mask


class GateDataset(Dataset):
    def __init__(self, df, training=False):
        self.df = df.reset_index(drop=True)
        self.training = training

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sid = row["sample_id"]

        p_r = np.load(RESNET_CACHE / f"{sid}.npy").astype(np.float32)
        p_d = np.load(DINO_CACHE / f"{sid}.npy").astype(np.float32)

        if p_r.shape != p_d.shape:
            raise RuntimeError(
                f"Expert shape mismatch for {sid}: {p_r.shape} vs {p_d.shape}"
            )
        if p_r.shape[0] != NUM_CLASSES:
            raise RuntimeError(f"Invalid probability shape for {sid}: {p_r.shape}")

        _, h, w = p_r.shape
        mask = cv2.imread(row["semantic_mask"], cv2.IMREAD_UNCHANGED)

        if mask is None:
            raise RuntimeError(f"Could not read {row['semantic_mask']}")
        if mask.ndim == 3:
            mask = mask[..., 0]

        if mask.shape != (h, w):
            mask = cv2.resize(
                mask, (w, h), interpolation=cv2.INTER_NEAREST
            )

        p_r = torch.from_numpy(p_r)
        p_d = torch.from_numpy(p_d)
        mask = torch.from_numpy(mask.astype(np.int64))

        if self.training:
            p_r, p_d, mask = augment_triplet(p_r, p_d, mask)

        h_r = normalized_entropy(p_r)
        h_d = normalized_entropy(p_d)
        features = torch.cat([p_r, p_d, h_r, h_d], dim=0)

        if features.shape[-2:] != mask.shape:
            raise RuntimeError(
                f"Feature/mask mismatch for {sid}: "
                f"{features.shape[-2:]} vs {mask.shape}"
            )

        return features, p_r, p_d, mask, sid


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
        fused = fused / fused.sum(dim=1, keepdim=True).clamp_min(1e-7)

        return fused, weights


class GateLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, probs, target):
        ce = F.nll_loss(
            probs.clamp_min(1e-7).log(),
            target,
            ignore_index=IGNORE_INDEX,
        )

        valid = target != IGNORE_INDEX
        safe = target.clone()
        safe[~valid] = 0

        one_hot = F.one_hot(
            safe, NUM_CLASSES
        ).permute(0, 3, 1, 2).float()

        valid = valid.unsqueeze(1)
        p = probs * valid
        one_hot = one_hot * valid

        dims = (0, 2, 3)
        intersection = (p * one_hot).sum(dims)
        denominator = p.sum(dims) + one_hot.sum(dims)
        dice = (2 * intersection + self.eps) / (
            denominator + self.eps
        )

        return 0.5 * ce + 0.5 * (1 - dice.mean())


def update_confusion(cm, pred, target):
    valid = target != IGNORE_INDEX
    pred = pred[valid].reshape(-1)
    target = target[valid].reshape(-1)

    values = NUM_CLASSES * target + pred
    counts = torch.bincount(values, minlength=NUM_CLASSES**2)
    cm += counts.reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy()


def metrics_from_confusion(cm):
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    iou = tp / np.maximum(tp + fp + fn, 1)
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "mIoU": float(iou.mean()),
        "mDice": float(dice.mean()),
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
    }


def split_gate_data(val_df):
    rng = np.random.default_rng(SEED)
    train_parts, val_parts = [], []

    for _, group in val_df.groupby("zone"):
        group = group.reset_index(drop=True)
        idx = np.arange(len(group))
        rng.shuffle(idx)

        n_val = max(1, round(len(group) * 0.20))
        val_parts.append(group.iloc[idx[:n_val]])
        train_parts.append(group.iloc[idx[n_val:]])

    gate_train = pd.concat(train_parts, ignore_index=True)
    gate_val = pd.concat(val_parts, ignore_index=True)

    out = pd.concat([
        gate_train.assign(gate_split="train"),
        gate_val.assign(gate_split="val"),
    ], ignore_index=True)

    out.to_csv(RESULTS_DIR / "gate_validation_split.csv", index=False)
    return gate_train, gate_val


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for features, p_r, p_d, mask, _ in tqdm(loader, leave=False):
        features = features.to(DEVICE, non_blocking=True)
        p_r = p_r.to(DEVICE, non_blocking=True)
        p_d = p_d.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=AMP,
            ):
                fused, _ = model(features, p_r, p_d)
                loss = criterion(fused, mask)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * features.size(0)
        update_confusion(cm, fused.argmax(1), mask)

    metrics = metrics_from_confusion(cm)
    metrics["loss"] = total_loss / len(loader.dataset)

    return metrics


@torch.no_grad()
def evaluate_test(model, loader):
    model.eval()

    gate_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    equal_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    weight_sum = np.zeros((2, NUM_CLASSES), dtype=np.float64)
    weight_count = np.zeros(NUM_CLASSES, dtype=np.int64)

    for features, p_r, p_d, mask, _ in tqdm(loader, desc="Testing"):
        features = features.to(DEVICE)
        p_r = p_r.to(DEVICE)
        p_d = p_d.to(DEVICE)
        mask = mask.to(DEVICE)

        fused, weights = model(features, p_r, p_d)
        equal = (p_r + p_d) / 2

        update_confusion(gate_cm, fused.argmax(1), mask)
        update_confusion(equal_cm, equal.argmax(1), mask)

        for c in range(NUM_CLASSES):
            valid = mask == c
            n = int(valid.sum().item())

            if n == 0:
                continue

            weight_sum[0, c] += float(
                weights[:, 0, c][valid].sum().cpu()
            )
            weight_sum[1, c] += float(
                weights[:, 1, c][valid].sum().cpu()
            )
            weight_count[c] += n

    gate_m = metrics_from_confusion(gate_cm)
    equal_m = metrics_from_confusion(equal_cm)
    weights = weight_sum / np.maximum(weight_count[None, :], 1)

    return gate_m, gate_cm, equal_m, equal_cm, weights


def save_results(gate_m, gate_cm, equal_m, equal_cm, weights):
    pd.DataFrame([
        {
            "model": "Equal fusion",
            "pixel_accuracy": equal_m["accuracy"],
            "mIoU": equal_m["mIoU"],
            "mDice": equal_m["mDice"],
        },
        {
            "model": "Class-aware gate",
            "pixel_accuracy": gate_m["accuracy"],
            "mIoU": gate_m["mIoU"],
            "mDice": gate_m["mDice"],
        },
    ]).to_csv(RESULTS_DIR / "test_overall_metrics.csv", index=False)

    rows = []

    for model_name, metrics, cm in [
        ("Equal fusion", equal_m, equal_cm),
        ("Class-aware gate", gate_m, gate_cm),
    ]:
        for i, name in enumerate(CLASS_NAMES):
            rows.append({
                "model": model_name,
                "class": name,
                "IoU": metrics["iou"][i],
                "Dice": metrics["dice"][i],
                "Precision": metrics["precision"][i],
                "Recall": metrics["recall"][i],
                "pixels": int(cm[i].sum()),
            })

    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "test_class_metrics.csv", index=False
    )

    for name, cm in [
        ("equal", equal_cm),
        ("class_aware_gate", gate_cm),
    ]:
        pd.DataFrame(
            cm,
            index=[f"True_{x}" for x in CLASS_NAMES],
            columns=[f"Pred_{x}" for x in CLASS_NAMES],
        ).to_csv(RESULTS_DIR / f"{name}_confusion_matrix.csv")

    pd.DataFrame([
        {
            "class": CLASS_NAMES[i],
            "mean_resnet_weight": weights[0, i],
            "mean_dino_weight": weights[1, i],
        }
        for i in range(NUM_CLASSES)
    ]).to_csv(RESULTS_DIR / "gate_weight_summary.csv", index=False)


def main():
    seed_everything()

    for path in [SPLIT_FILE, RESNET_CKPT, DINO_CKPT]:
        if not path.exists():
            raise FileNotFoundError(path)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {props.total_memory / 1024**3:.1f} GB")

    df = pd.read_csv(SPLIT_FILE)

    if len(df) != 276:
        raise RuntimeError(f"Expected 276 samples, found {len(df)}")

    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    print(f"\nExpert validation images: {len(val_df)}")
    print(f"Final test images       : {len(test_df)}")

    build_cache(df)

    gate_train_df, gate_val_df = split_gate_data(val_df)

    print("\nGate split")
    print(f"Gate training   : {len(gate_train_df)}")
    print(f"Gate validation : {len(gate_val_df)}")
    print(f"Final testing   : {len(test_df)}")

    train_loader = DataLoader(
        GateDataset(gate_train_df, True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    val_loader = DataLoader(
        GateDataset(gate_val_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    test_loader = DataLoader(
        GateDataset(test_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    model = ClassAwareGate().to(DEVICE)
    params = sum(p.numel() for p in model.parameters())

    print(f"\nGate parameters: {params:,}")

    criterion = GateLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)

    history = []
    best_miou = -1.0
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        train_m = run_epoch(
            model, train_loader, criterion, optimizer, scaler
        )
        val_m = run_epoch(model, val_loader, criterion)
        scheduler.step(val_m["mIoU"])

        lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_m["loss"],
            "train_mIoU": train_m["mIoU"],
            "train_mDice": train_m["mDice"],
            "val_loss": val_m["loss"],
            "val_mIoU": val_m["mIoU"],
            "val_mDice": val_m["mDice"],
            "lr": lr,
        })

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "training_history.csv", index=False
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss {train_m['loss']:.4f} "
            f"mIoU {train_m['mIoU']:.4f} | "
            f"Val loss {val_m['loss']:.4f} "
            f"mIoU {val_m['mIoU']:.4f} "
            f"mDice {val_m['mDice']:.4f} | "
            f"LR {lr:.2e}"
        )

        if val_m["mIoU"] > best_miou:
            best_miou = val_m["mIoU"]
            patience = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_mIoU": best_miou,
                "input_channels": 8,
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "resnet_checkpoint": str(RESNET_CKPT),
                "dino_checkpoint": str(DINO_CKPT),
                "seed": SEED,
                "gate_train_samples": len(gate_train_df),
                "gate_val_samples": len(gate_val_df),
                "test_samples": len(test_df),
                "parameters": params,
            }, BEST_MODEL)

            print(f"  Saved best gate: mIoU={best_miou:.4f}")
        else:
            patience += 1

        if patience >= EARLY_STOPPING:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    checkpoint = torch.load(BEST_MODEL, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(
        f"\nBest checkpoint: epoch {checkpoint['epoch']}, "
        f"val mIoU={checkpoint['val_mIoU']:.4f}"
    )

    gate_m, gate_cm, equal_m, equal_cm, weights = evaluate_test(
        model, test_loader
    )
    save_results(gate_m, gate_cm, equal_m, equal_cm, weights)

    summary = {
        "gate_parameters": params,
        "best_epoch": checkpoint["epoch"],
        "best_val_mIoU": checkpoint["val_mIoU"],
        "gate_train_samples": len(gate_train_df),
        "gate_val_samples": len(gate_val_df),
        "test_samples": len(test_df),
        "equal_test_mIoU": equal_m["mIoU"],
        "gate_test_mIoU": gate_m["mIoU"],
        "equal_test_accuracy": equal_m["accuracy"],
        "gate_test_accuracy": gate_m["accuracy"],
        "checkpoint": str(BEST_MODEL),
    }

    (RESULTS_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nFinal test results")
    print(
        f"Equal fusion     : Acc={equal_m['accuracy']:.4f} "
        f"mIoU={equal_m['mIoU']:.4f} "
        f"mDice={equal_m['mDice']:.4f}"
    )
    print(
        f"Class-aware gate : Acc={gate_m['accuracy']:.4f} "
        f"mIoU={gate_m['mIoU']:.4f} "
        f"mDice={gate_m['mDice']:.4f}"
    )

    print("\nClass-aware gate class metrics")

    for i, name in enumerate(CLASS_NAMES):
        print(
            f"{name:<12} "
            f"IoU={gate_m['iou'][i]:.4f} "
            f"Dice={gate_m['dice'][i]:.4f} "
            f"P={gate_m['precision'][i]:.4f} "
            f"R={gate_m['recall'][i]:.4f}"
        )

    print("\nMean expert weights by class")

    for i, name in enumerate(CLASS_NAMES):
        print(
            f"{name:<12} "
            f"ResNet={weights[0, i]:.3f} "
            f"DINO={weights[1, i]:.3f}"
        )

    print(f"\nBest model: {BEST_MODEL}")
    print(f"Results   : {RESULTS_DIR}")


if __name__ == "__main__":
    main()