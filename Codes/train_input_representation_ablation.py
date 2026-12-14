from pathlib import Path
import json
import math
import random

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


DATA_ROOT = Path(r"data/Selected")
SPLIT_FILE = Path(
    r"Results/ResNet34_Selected276/dataset_split.csv"
)
CACHE_ROOT = DATA_ROOT / "representation_cache"
RESULTS_ROOT = Path(r"Results/InputRepresentation_Selected276")
MODELS_ROOT = Path(r"Models/InputRepresentation_Selected276")

SEED = 42
IMAGE_SIZE = 512
NUM_CLASSES = 3
CLASS_NAMES = ["Coral", "BrownAlgae", "Sand"]
IGNORE_INDEX = 255

BATCH_SIZE = 4
EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING = 10
NUM_WORKERS = 0
AMP = True
SKIP_COMPLETED = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = AMP and DEVICE.type == "cuda"

EXPERIMENTS = {
    "E1_RGB": ["rgb"],
    "E2_Lab": ["lab"],
    "E3_HSV": ["hsv"],
    "E4_nRGB": ["nrgb"],
    "E5_RGB_Lab": ["rgb", "lab"],
    "E6_RGB_nRGB": ["rgb", "nrgb"],
    "E7_RGB_Lab_Gradient": ["rgb", "lab", "gradient"],
    "E8_RGB_Lab_LBP": ["rgb", "lab", "lbp"],
    "E9_RGB_Lab_Entropy": ["rgb", "lab", "entropy"],
    "E10_RGB_Lab_Gabor_Entropy": ["rgb", "lab", "gabor", "entropy"],
    "E11_RGB_Lab_nRGB_Texture": ["rgb", "lab", "nrgb", "texture"],
}


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rgb01(rgb):
    return rgb.astype(np.float32) / 255.0


def lab01(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0


def hsv01(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] /= 179.0
    hsv[..., 1:] /= 255.0
    return hsv


def nrgb(rgb):
    x = rgb01(rgb)
    return x / np.clip(x.sum(axis=2, keepdims=True), 1e-6, None)


def gray01(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def gradient_feature(rgb):
    gray = gray01(rgb)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    mag /= max(float(mag.max()), 1e-6)
    return mag[..., None]


def lbp_feature(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lbp = np.zeros_like(gray, dtype=np.uint8)
    offsets = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    ]

    for bit, (dy, dx) in enumerate(offsets):
        neighbor = np.roll(np.roll(gray, dy, axis=0), dx, axis=1)
        lbp |= ((neighbor >= gray).astype(np.uint8) << bit)

    return (lbp.astype(np.float32) / 255.0)[..., None]


def entropy_feature(rgb, bins=16, window=9):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    quantized = np.minimum(gray.astype(np.int32) * bins // 256, bins - 1)
    entropy = np.zeros(gray.shape, dtype=np.float32)

    for b in range(bins):
        indicator = (quantized == b).astype(np.float32)
        p = cv2.boxFilter(
            indicator, cv2.CV_32F, (window, window),
            normalize=True, borderType=cv2.BORDER_REFLECT
        )
        entropy -= np.where(p > 0, p * np.log(p + 1e-12), 0)

    entropy /= math.log(bins)
    return entropy[..., None]


def gabor_features(rgb):
    gray = gray01(rgb)
    responses = []

    for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
        kernel = cv2.getGaborKernel(
            (9, 9), 2.5, theta, 6.0, 0.5, 0, ktype=cv2.CV_32F
        )
        response = np.abs(cv2.filter2D(gray, cv2.CV_32F, kernel))
        response /= max(float(response.max()), 1e-6)
        responses.append(response)

    return np.stack(responses, axis=2)


def texture_features(rgb):
    return np.concatenate([
        gradient_feature(rgb),
        lbp_feature(rgb),
        entropy_feature(rgb),
        gabor_features(rgb).mean(axis=2, keepdims=True),
    ], axis=2)


def build_representation(rgb, components):
    functions = {
        "rgb": rgb01,
        "lab": lab01,
        "hsv": hsv01,
        "nrgb": nrgb,
        "gradient": gradient_feature,
        "lbp": lbp_feature,
        "entropy": entropy_feature,
        "gabor": gabor_features,
        "texture": texture_features,
    }
    return np.concatenate(
        [functions[name](rgb) for name in components], axis=2
    ).astype(np.float32)


def precompute_representation(df, experiment, components):
    cache_dir = CACHE_ROOT / experiment
    cache_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        row for _, row in df.iterrows()
        if not (cache_dir / f"{row['sample_id']}.npy").exists()
    ]

    if missing:
        print(f"Precomputing {experiment}: {len(missing)} samples")
        for row in tqdm(missing):
            image = cv2.imread(row["image"], cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not read {row['image']}")

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(
                image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
            )
            feature = build_representation(image, components)
            feature = np.transpose(feature, (2, 0, 1)).astype(np.float16)
            np.save(cache_dir / f"{row['sample_id']}.npy", feature)
    else:
        print("Representation cache already complete.")

    sample = np.load(cache_dir / f"{df.iloc[0]['sample_id']}.npy")
    if sample.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(
            f"Invalid cached shape for {experiment}: {sample.shape}"
        )

    return sample.shape[0]


def calculate_stats(train_df, experiment, channels):
    stats_file = CACHE_ROOT / experiment / "normalization.json"

    if stats_file.exists():
        data = json.loads(stats_file.read_text())
        return (
            np.array(data["mean"], dtype=np.float32),
            np.array(data["std"], dtype=np.float32),
        )

    sums = np.zeros(channels, dtype=np.float64)
    sums2 = np.zeros(channels, dtype=np.float64)
    count = 0
    cache_dir = CACHE_ROOT / experiment

    print("Calculating training-set channel statistics...")

    for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
        x = np.load(cache_dir / f"{row['sample_id']}.npy").astype(np.float32)
        pixels = x.shape[1] * x.shape[2]
        sums += x.sum(axis=(1, 2))
        sums2 += (x * x).sum(axis=(1, 2))
        count += pixels

    mean = sums / count
    std = np.sqrt(np.maximum(sums2 / count - mean**2, 1e-8))

    stats_file.write_text(json.dumps({
        "mean": mean.tolist(),
        "std": std.tolist(),
    }, indent=2))

    return mean.astype(np.float32), std.astype(np.float32)


class RepresentationDataset(Dataset):
    def __init__(self, df, experiment, mean, std, training=False):
        self.df = df.reset_index(drop=True)
        self.cache_dir = CACHE_ROOT / experiment
        self.mean = torch.tensor(mean[:, None, None], dtype=torch.float32)
        self.std = torch.tensor(std[:, None, None], dtype=torch.float32)
        self.training = training

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self.cache_dir / f"{row['sample_id']}.npy"

        x = np.load(path).astype(np.float32)
        if x.ndim != 3:
            raise RuntimeError(f"Invalid feature shape: {path} -> {x.shape}")

        _, h, w = x.shape
        mask = cv2.imread(row["semantic_mask"], cv2.IMREAD_UNCHANGED)

        if mask is None:
            raise RuntimeError(f"Could not read {row['semantic_mask']}")
        if mask.ndim == 3:
            mask = mask[..., 0]

        if mask.shape != (h, w):
            mask = cv2.resize(
                mask, (w, h), interpolation=cv2.INTER_NEAREST
            )

        x = torch.from_numpy(x)
        mask = torch.from_numpy(mask.astype(np.int64))

        if self.training:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                mask = torch.flip(mask, dims=[1])

            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                mask = torch.flip(mask, dims=[0])

            k = random.randint(0, 3)
            if k:
                x = torch.rot90(x, k, dims=[1, 2])
                mask = torch.rot90(mask, k, dims=[0, 1])

        x = (x - self.mean) / self.std

        if x.shape[-2:] != mask.shape:
            raise RuntimeError(
                f"Feature/mask mismatch for {row['sample_id']}: "
                f"{x.shape[-2:]} vs {mask.shape}"
            )

        return x, mask, row["sample_id"]


class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        valid = target != IGNORE_INDEX
        safe = target.clone()
        safe[~valid] = 0

        one_hot = F.one_hot(
            safe, NUM_CLASSES
        ).permute(0, 3, 1, 2).float()

        valid = valid.unsqueeze(1)
        probs = probs * valid
        one_hot = one_hot * valid

        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        denominator = probs.sum(dims) + one_hot.sum(dims)
        dice = (2 * intersection + self.eps) / (
            denominator + self.eps
        )

        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        self.dice = DiceLoss()

    def forward(self, logits, target):
        return 0.5 * self.ce(logits, target) + 0.5 * self.dice(logits, target)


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


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for x, mask, _ in tqdm(loader, leave=False):
        x = x.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=AMP,
            ):
                logits = model(x)
                loss = criterion(logits, mask)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * x.size(0)
        update_confusion(cm, logits.argmax(1), mask)

    metrics = metrics_from_confusion(cm)
    metrics["loss"] = total_loss / len(loader.dataset)

    return metrics, cm


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for x, mask, _ in tqdm(loader, desc="Testing", leave=False):
        x = x.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=AMP,
        ):
            logits = model(x)

        update_confusion(cm, logits.argmax(1), mask)

    return metrics_from_confusion(cm), cm


def train_experiment(experiment, components, df):
    seed_everything()

    result_dir = RESULTS_ROOT / experiment
    model_dir = MODELS_ROOT / experiment
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    summary_file = result_dir / "summary.json"
    checkpoint_file = model_dir / "best_model.pth"

    if SKIP_COMPLETED and summary_file.exists() and checkpoint_file.exists():
        print("Completed result found. Skipping.")
        return json.loads(summary_file.read_text())

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    channels = precompute_representation(df, experiment, components)
    mean, std = calculate_stats(train_df, experiment, channels)

    print(f"Input channels: {channels}")

    train_loader = DataLoader(
        RepresentationDataset(train_df, experiment, mean, std, True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    val_loader = DataLoader(
        RepresentationDataset(val_df, experiment, mean, std),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    test_loader = DataLoader(
        RepresentationDataset(test_df, experiment, mean, std),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=channels,
        classes=NUM_CLASSES,
    ).to(DEVICE)

    criterion = CombinedLoss()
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
    best_epoch = 0
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        train_m, _ = run_epoch(
            model, train_loader, criterion, optimizer, scaler
        )
        val_m, _ = run_epoch(model, val_loader, criterion)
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
            result_dir / "training_history.csv", index=False
        )

        print(
            f"Ep {epoch:02d} | "
            f"Train loss {train_m['loss']:.4f} "
            f"mIoU {train_m['mIoU']:.4f} | "
            f"Val loss {val_m['loss']:.4f} "
            f"mIoU {val_m['mIoU']:.4f} "
            f"mDice {val_m['mDice']:.4f} | "
            f"LR {lr:.2e}"
        )

        if val_m["mIoU"] > best_miou:
            best_miou = val_m["mIoU"]
            best_epoch = epoch
            patience = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "experiment": experiment,
                "components": components,
                "input_channels": channels,
                "epoch": epoch,
                "val_mIoU": best_miou,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "ignore_index": IGNORE_INDEX,
                "image_size": IMAGE_SIZE,
                "seed": SEED,
            }, checkpoint_file)

            print(f"  Saved best model: mIoU={best_miou:.4f}")
        else:
            patience += 1

        if patience >= EARLY_STOPPING:
            print(f"Early stopping at epoch {epoch}.")
            break

    checkpoint = torch.load(checkpoint_file, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_m, cm = evaluate(model, test_loader)

    class_rows = []
    for i, name in enumerate(CLASS_NAMES):
        class_rows.append({
            "class": name,
            "IoU": test_m["iou"][i],
            "Dice": test_m["dice"][i],
            "Precision": test_m["precision"][i],
            "Recall": test_m["recall"][i],
            "pixels": int(cm[i].sum()),
        })

    pd.DataFrame(class_rows).to_csv(
        result_dir / "test_class_metrics.csv", index=False
    )
    pd.DataFrame(
        cm,
        index=[f"True_{x}" for x in CLASS_NAMES],
        columns=[f"Pred_{x}" for x in CLASS_NAMES],
    ).to_csv(result_dir / "test_confusion_matrix.csv")

    summary = {
        "experiment": experiment,
        "components": components,
        "input_channels": channels,
        "best_epoch": best_epoch,
        "best_val_mIoU": best_miou,
        "test_accuracy": test_m["accuracy"],
        "test_mIoU": test_m["mIoU"],
        "test_mDice": test_m["mDice"],
        "checkpoint": str(checkpoint_file),
    }

    summary_file.write_text(json.dumps(summary, indent=2))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main():
    seed_everything()
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Run train_unet_resnet34_selected.py first:\n{SPLIT_FILE}"
        )

    df = pd.read_csv(SPLIT_FILE)

    if len(df) != 276:
        raise RuntimeError(f"Expected 276 samples, found {len(df)}")

    print("INPUT REPRESENTATION ABLATION")
    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {props.total_memory / 1024**3:.1f} GB")

    print(
        f"Split: train={sum(df['split'] == 'train')}, "
        f"val={sum(df['split'] == 'val')}, "
        f"test={sum(df['split'] == 'test')}"
    )

    summaries = []

    for i, (experiment, components) in enumerate(EXPERIMENTS.items(), 1):
        print(f"\n[{i}/{len(EXPERIMENTS)}] {experiment}")
        print(f"Features: {' + '.join(components)}")

        result = train_experiment(experiment, components, df)
        summaries.append(result)

        pd.DataFrame(summaries).to_csv(
            RESULTS_ROOT / "ablation_summary.csv", index=False
        )

    summary_df = pd.DataFrame(summaries)
    summary_df = summary_df.sort_values(
        "best_val_mIoU", ascending=False
    ).reset_index(drop=True)

    summary_df["validation_rank"] = np.arange(
        1, len(summary_df) + 1
    )

    summary_df.to_csv(
        RESULTS_ROOT / "ablation_summary_ranked.csv", index=False
    )

    print("\nFinal ranking by validation mIoU")
    print(summary_df[[
        "validation_rank",
        "experiment",
        "input_channels",
        "best_val_mIoU",
        "test_mIoU",
        "test_mDice",
    ]].to_string(index=False))

    best = summary_df.iloc[0]

    print(
        f"\nBest representation by validation mIoU: "
        f"{best['experiment']} ({best['best_val_mIoU']:.4f})"
    )
    print(f"Results: {RESULTS_ROOT}")


if __name__ == "__main__":
    main()