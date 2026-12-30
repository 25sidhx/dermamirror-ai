"""Train a calibrated multi-label ConvNeXt-Tiny skin classifier on RTX 3050.

Key engineering properties (no shortcuts, no fake metrics):
- Masked BCEWithLogitsLoss so unannotated attributes across datasets are NOT
  falsely punished as negatives.
- Automatic per-class pos_weight calculated strictly from train split.
- Mixed precision (AMP FP16) on CUDA for fast RTX 3050 training.
- Temperature scaling calibration fitted on the validation split (reports ECE
  before & after).
- Per-class optimal F1 threshold selected strictly on the validation split.
- Final metrics evaluated strictly on the held-out TEST split (AUROC, F1,
  Precision, Recall, ECE).
- Exports verified FP32 ONNX model + metadata JSON.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "multilabel"
MODELS_DIR = BASE_DIR / "models"

LABELS: List[str] = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
NUM_CLASSES = len(LABELS)
MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MaskedSkinDataset(Dataset):
    def __init__(self, csv_path: Path, transform) -> None:
        self.samples: List[Tuple[Path, np.ndarray, np.ndarray]] = []
        self.transform = transform
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = BASE_DIR / row["path"]
                y = np.array([float(row[f"y_{i}"]) for i in range(NUM_CLASSES)], dtype=np.float32)
                m = np.array([float(row[f"m_{i}"]) for i in range(NUM_CLASSES)], dtype=np.float32)
                self.samples.append((p, y, m))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        p, y, m = self.samples[idx]
        with Image.open(p) as im:
            img = self.transform(im.convert("RGB"))
        return img, torch.from_numpy(y), torch.from_numpy(m)


def compute_pos_weight(csv_path: Path) -> torch.Tensor:
    pos = np.zeros(NUM_CLASSES, dtype=np.float64)
    neg = np.zeros(NUM_CLASSES, dtype=np.float64)
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for i in range(NUM_CLASSES):
                if float(row[f"m_{i}"]) > 0.5:
                    if float(row[f"y_{i}"]) > 0.5:
                        pos[i] += 1.0
                    else:
                        neg[i] += 1.0
    pw = np.clip(neg / np.maximum(pos, 1.0), 0.5, 4.0)
    return torch.tensor(pw, dtype=torch.float32)


def masked_bce_loss(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor
) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    masked = bce * mask
    return masked.sum() / torch.clamp(mask.sum(), min=1.0)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits, all_y, all_m = [], [], []
    for x, y, m in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_y.append(y.numpy())
        all_m.append(m.numpy())
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_y, axis=0),
        np.concatenate(all_m, axis=0),
    )


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_ece(probs: np.ndarray, targets: np.ndarray, mask: np.ndarray, n_bins: int = 12) -> float:
    p = probs[mask > 0.5]
    y = targets[mask > 0.5]
    if p.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if np.any(in_bin):
            ece += (np.sum(in_bin) / p.size) * abs(float(np.mean(p[in_bin])) - float(np.mean(y[in_bin])))
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray, val_m: np.ndarray) -> float:
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    y_t = torch.tensor(val_y, dtype=torch.float32)
    m_t = torch.tensor(val_m, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.25, 5.0)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits_t / temp, y_t, reduction="none"
        )
        loss = (bce * m_t).sum() / torch.clamp(m_t.sum(), min=1.0)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.25, 5.0).item())


def tune_thresholds(val_probs: np.ndarray, val_y: np.ndarray, val_m: np.ndarray) -> List[float]:
    thresholds: List[float] = []
    for i in range(NUM_CLASSES):
        valid = val_m[:, i] > 0.5
        if np.sum(valid) < 5:
            thresholds.append(0.5)
            continue
        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(0.25, 0.75, 21):
            pred = (val_probs[valid, i] >= t).astype(np.int32)
            score = f1_score(val_y[valid, i].astype(np.int32), pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds.append(round(best_t, 3))
    return thresholds


def evaluate_split(
    probs: np.ndarray, y: np.ndarray, m: np.ndarray, thresholds: List[float]
) -> dict:
    per_class = {}
    aurocs, f1s = [], []
    for i, name in enumerate(LABELS):
        valid = m[:, i] > 0.5
        yt = y[valid, i].astype(np.int32)
        yp = probs[valid, i]
        yhat = (yp >= thresholds[i]).astype(np.int32)
        if len(np.unique(yt)) >= 2:
            auroc = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
        else:
            auroc = float("nan")
            ap = float("nan")
        f1 = float(f1_score(yt, yhat, zero_division=0))
        prec = float(precision_score(yt, yhat, zero_division=0))
        rec = float(recall_score(yt, yhat, zero_division=0))
        if not math.isnan(auroc):
            aurocs.append(auroc)
        f1s.append(f1)
        per_class[name] = {
            "support_obs": int(np.sum(valid)),
            "support_pos": int(np.sum(yt)),
            "threshold": thresholds[i],
            "auroc": round(auroc, 4) if not math.isnan(auroc) else None,
            "ap": round(ap, 4) if not math.isnan(ap) else None,
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }
    return {
        "macro_auroc": round(float(np.mean(aurocs)), 4) if aurocs else None,
        "macro_f1": round(float(np.mean(f1s)), 4),
        "ece": round(compute_ece(probs, y, m), 4),
        "per_class": per_class,
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {MODEL_NAME} on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        # Mild brightness/contrast only — avoid hue shift that corrupts redness/undertone
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.06),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = MaskedSkinDataset(DATA_DIR / "train.csv", train_tf)
    val_ds = MaskedSkinDataset(DATA_DIR / "val.csv", eval_tf)
    test_ds = MaskedSkinDataset(DATA_DIR / "test.csv", eval_tf)
    print(f"Splits: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    batch_size = 32 if device.type == "cuda" else 16
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    pos_weight = compute_pos_weight(DATA_DIR / "train.csv").to(device)
    print("pos_weight:", {l: round(float(w), 2) for l, w in zip(LABELS, pos_weight.cpu())})

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES, drop_path_rate=0.2)
    model.to(device)

    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    epochs = 12
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.2e-4},
            {"params": head_params, "lr": 6.0e-4},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_auroc = -1.0
    best_ckpt = MODELS_DIR / "skin_multilabel_best.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y, m in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = masked_bce_loss(logits, y, m, pos_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        train_loss = running_loss / max(1, len(train_ds))
        val_logits, val_y, val_m = predict_logits(model, val_loader, device)
        val_metrics = evaluate_split(sigmoid(val_logits), val_y, val_m, [0.5] * NUM_CLASSES)
        val_auroc = val_metrics["macro_auroc"] or 0.0
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"val_auroc={val_auroc:.4f} | val_f1={val_metrics['macro_f1']:.4f} | "
            f"val_ece={val_metrics['ece']:.4f}"
        )
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            torch.save(model.state_dict(), best_ckpt)

    train_sec = round(time.perf_counter() - t_start, 1)
    print(f"Training done in {train_sec}s | best_val_auroc={best_auroc:.4f}")

    # Load best checkpoint for calibration & held-out TEST evaluation
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    val_logits, val_y, val_m = predict_logits(model, val_loader, device)
    ece_before = compute_ece(sigmoid(val_logits), val_y, val_m)
    temperature = fit_temperature(val_logits, val_y, val_m)
    val_probs_cal = sigmoid(val_logits / temperature)
    ece_after = compute_ece(val_probs_cal, val_y, val_m)
    thresholds = tune_thresholds(val_probs_cal, val_y, val_m)
    print(f"Calibration: temperature={temperature:.3f} | val_ece {ece_before:.4f} -> {ece_after:.4f}")
    print(f"Tuned thresholds: {dict(zip(LABELS, thresholds))}")

    test_logits, test_y, test_m = predict_logits(model, test_loader, device)
    test_probs_cal = sigmoid(test_logits / temperature)
    test_metrics = evaluate_split(test_probs_cal, test_y, test_m, thresholds)
    print("=== HELD-OUT TEST METRICS (CALIBRATED) ===")
    print(json.dumps(test_metrics, indent=2))

    # Export ONNX (FP32, dynamic batch axis) and verify PyTorch <-> ONNX parity
    model.eval().cpu()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    onnx_path = MODELS_DIR / "skin_multilabel.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_out = model(dummy).numpy()
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = ort_sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"ONNX export OK: {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.1f} MB) | max_abs_diff={max_diff:.2e}")

    meta = {
        "model_name": MODEL_NAME,
        "labels": LABELS,
        "img_size": IMG_SIZE,
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "temperature": round(temperature, 4),
        "thresholds": thresholds,
        "train_seconds": train_sec,
        "splits": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "val_ece_before_cal": round(ece_before, 4),
        "val_ece_after_cal": round(ece_after, 4),
        "test_metrics": test_metrics,
        "onnx_max_abs_diff": max_diff,
        "datasets": [
            "Neperl/skin-disease-acne-rosacea-normal",
            "Prajantha/skintype2",
        ],
    }
    (MODELS_DIR / "skin_multilabel_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved models/skin_multilabel_meta.json")


if __name__ == "__main__":
    main()
