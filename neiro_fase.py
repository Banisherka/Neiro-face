"""
Классификация аниме-персонажей по изображению лица.

Улучшенная версия: исправлен баг с трансформами, добавлены стратификация,
дискриминативный learning rate, TTA, K-fold кросс-валидация, macro-F1 и
матрица ошибок.

Запуск:
    python neiro_fase.py --manifest train.csv --model resnet18 --epochs 30
    python neiro_fase.py --manifest train.csv --benchmark resnet18,resnet34,efficientnet_b0
    python neiro_fase.py --manifest train.csv --folds 5 --model resnet18 --epochs 30 --tta
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.models import (
    ConvNeXt_Tiny_Weights, DenseNet121_Weights, EfficientNet_B0_Weights,
    MobileNet_V3_Small_Weights, ResNet18_Weights, ResNet34_Weights,
    ResNet50_Weights, ViT_B_16_Weights, convnext_tiny, densenet121,
    efficientnet_b0, mobilenet_v3_small, resnet18, resnet34, resnet50, vit_b_16,
)

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_ZOO = {
    "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1, "resnet"),
    "resnet34": (resnet34, ResNet34_Weights.IMAGENET1K_V1, "resnet"),
    "resnet50": (resnet50, ResNet50_Weights.IMAGENET1K_V2, "resnet"),
    "mobilenet_v3_small": (mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1, "mobilenet"),
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1, "efficientnet"),
    "densenet121": (densenet121, DenseNet121_Weights.IMAGENET1K_V1, "densenet"),
    "convnext_tiny": (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "convnext"),
    "vit_b_16": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_V1, "vit"),
}


@dataclass
class TrainConfig:
    manifest: str = "train.csv"
    train_dir: str = ""
    test_dir: str = ""
    classes: List[str] = field(default_factory=list)

    model_name: str = "resnet18"
    img_size: int = 224
    batch_size: int = 32
    epochs: int = 30
    lr: float = 3e-4
    backbone_lr_mult: float = 0.1
    weight_decay: float = 5e-4
    label_smoothing: float = 0.05
    unfreeze_epoch: int = 1
    patience: int = 8
    monitor: str = "f1"          # acc | f1 | loss
    val_ratio: float = 0.2
    folds: int = 0
    tta: bool = False
    use_amp: bool = True
    num_workers: int = 2
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = "."
    quick: bool = False
    class_weights: bool = False
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    mix_prob: float = 0.5


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------

class ManifestDataset(Dataset):
    """Датасет из таблицы с колонками path и class."""

    def __init__(self, frame: pd.DataFrame, classes: Sequence[str],
                 transform=None, root: str = ""):
        self.frame = frame.reset_index(drop=True)
        self.classes = list(classes)
        self.transform = transform
        self.root = root
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        path = row["path"]
        if self.root and not os.path.isabs(path):
            path = os.path.join(self.root, path)
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.class_to_idx[row["class"]]

    @property
    def labels(self) -> List[int]:
        return [self.class_to_idx[c] for c in self.frame["class"]]


def load_manifest(cfg: TrainConfig) -> Tuple[pd.DataFrame, List[str]]:
    if cfg.manifest and os.path.isfile(cfg.manifest):
        frame = pd.read_csv(cfg.manifest)
        if not {"path", "class"}.issubset(frame.columns):
            raise ValueError("В манифесте нужны колонки 'path' и 'class'")
        classes = cfg.classes or sorted(frame["class"].unique().tolist())
        return frame, classes

    # режим совместимости: папки train_dir/<класс>/*
    if not cfg.train_dir or not os.path.isdir(cfg.train_dir):
        raise RuntimeError(
            "Нет ни манифеста, ни каталога с данными. "
            "Укажите --manifest train.csv или --train_dir train/train"
        )
    rows = []
    classes = cfg.classes or sorted(
        d for d in os.listdir(cfg.train_dir)
        if os.path.isdir(os.path.join(cfg.train_dir, d))
    )
    for name in classes:
        folder = os.path.join(cfg.train_dir, name)
        if not os.path.isdir(folder):
            continue
        for file_name in sorted(os.listdir(folder)):
            if file_name.startswith("."):
                continue
            rows.append({"path": os.path.join(folder, file_name), "class": name})
    return pd.DataFrame(rows), list(classes)


def build_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.85, 1.18)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(round(img_size * 1.14))),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------

def get_head(model: nn.Module, family: str) -> nn.Module:
    if family == "resnet":
        return model.fc
    if family == "vit":
        return model.heads
    if family == "convnext":
        return model.classifier
    if family == "densenet":
        return model.classifier
    return model.classifier  # mobilenet / efficientnet


def replace_head(model: nn.Module, family: str, num_classes: int) -> nn.Module:
    if family == "resnet":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif family == "vit":
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
    elif family == "convnext":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif family == "densenet":
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    else:
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> Tuple[nn.Module, str]:
    if model_name not in MODEL_ZOO:
        raise ValueError(f"Неизвестная модель {model_name}. Доступны: {', '.join(MODEL_ZOO)}")
    factory, weights_enum, family = MODEL_ZOO[model_name]
    weights = weights_enum if pretrained else None
    model = factory(weights=weights)
    model = replace_head(model, family, num_classes)
    return model, family


def set_backbone_frozen(model: nn.Module, family: str, frozen: bool) -> None:
    head = get_head(model, family)
    head_param_ids = {id(p) for p in head.parameters()}
    for param in model.parameters():
        if id(param) in head_param_ids:
            param.requires_grad = True
        else:
            param.requires_grad = not frozen


def set_bn_eval(model: nn.Module) -> None:
    """Пока бэкбон заморожен, BatchNorm должен считать статистику, а не обновлять её."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def make_param_groups(model: nn.Module, family: str, lr: float,
                      backbone_lr_mult: float, weight_decay: float):
    head = get_head(model, family)
    head_param_ids = {id(p) for p in head.parameters()}
    backbone, head_params = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (head_params if id(param) in head_param_ids else backbone).append(param)
    groups = [{"params": head_params, "lr": lr, "weight_decay": weight_decay}]
    if backbone:
        groups.append({
            "params": backbone,
            "lr": lr * backbone_lr_mult,
            "weight_decay": weight_decay,
        })
    return groups


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int],
                    num_classes: int) -> Dict[str, object]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(num_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels,
                                      average="weighted", zero_division=0)),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.tolist(),
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion(matrix: List[List[int]], classes: Sequence[str], path: str,
                   title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    array = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(array, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("предсказано")
    ax.set_ylabel("истина")
    ax.set_title(title)
    threshold = array.max() / 2 if array.size else 0
    for i in range(array.shape[0]):
        for j in range(array.shape[1]):
            ax.text(j, i, str(array[i, j]), ha="center", va="center",
                    color="white" if array[i, j] > threshold else "black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(history: Dict[str, List[float]], path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("эпоха")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train acc")
    axes[1].plot(epochs, history["val_acc"], label="val acc")
    axes[1].plot(epochs, history["val_f1"], label="val macro-F1", linestyle="--")
    axes[1].set_title("Accuracy и macro-F1")
    axes[1].set_xlabel("эпоха")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------

def mixup_batch(images: torch.Tensor, labels: torch.Tensor, alpha: float):
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[index]
    return mixed, labels, labels[index], lam


def cutmix_batch(images: torch.Tensor, labels: torch.Tensor, alpha: float):
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(images.size(0), device=images.device)
    height, width = images.size(2), images.size(3)
    ratio = np.sqrt(1.0 - lam)
    box_h, box_w = int(height * ratio), int(width * ratio)
    if box_h < 1 or box_w < 1:
        return mixup_batch(images, labels, alpha)
    center_y = np.random.randint(height)
    center_x = np.random.randint(width)
    y1 = max(0, center_y - box_h // 2)
    y2 = min(height, center_y + box_h // 2)
    x1 = max(0, center_x - box_w // 2)
    x2 = min(width, center_x + box_w // 2)
    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
    lam = 1.0 - ((y2 - y1) * (x2 - x1) / (height * width))
    return mixed, labels, labels[index], lam


def run_epoch(model, loader, criterion, device, optimizer=None,
              scaler=None, use_amp=False, max_batches=None,
              mixup_alpha: float = 0.0, cutmix_alpha: float = 0.0,
              mix_prob: float = 0.5):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    all_true, all_pred = [], []

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        targets_a, targets_b, lam = labels, None, 1.0
        if training and (mixup_alpha > 0 or cutmix_alpha > 0) and \
                float(np.random.rand()) < mix_prob:
            if cutmix_alpha > 0 and (mixup_alpha <= 0 or np.random.rand() < 0.5):
                images, targets_a, targets_b, lam = cutmix_batch(images, labels, cutmix_alpha)
            else:
                images, targets_a, targets_b, lam = mixup_batch(images, labels, mixup_alpha)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.split(":")[0],
                                enabled=use_amp and device.startswith("cuda")):
                logits = model(images)
                if targets_b is not None:
                    loss = lam * criterion(logits, targets_a) + (1.0 - lam) * criterion(logits, targets_b)
                else:
                    loss = criterion(logits, labels)
            if training:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

        batch = labels.size(0)
        total += batch
        correct += int((logits.detach().argmax(dim=1) == labels).sum().item())
        total_loss += float(loss.detach()) * batch
        all_true.extend(labels.detach().cpu().tolist())
        all_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())

    if total == 0:
        return 0.0, 0.0, 0.0, [], []
    return (total_loss / total, correct / total,
            float(f1_score(all_true, all_pred, average="macro", zero_division=0)),
            all_true, all_pred)


def fit(cfg: TrainConfig, train_frame: pd.DataFrame, val_frame: pd.DataFrame,
        classes: Sequence[str], tag: str = "", verbose: bool = True):
    seed_everything(cfg.seed)
    device = cfg.device
    num_classes = len(classes)

    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    train_tf, eval_tf = build_transforms(cfg.img_size)
    train_ds = ManifestDataset(train_frame, classes, transform=train_tf)
    val_ds = ManifestDataset(val_frame, classes, transform=eval_tf)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=device.startswith("cuda"),
        worker_init_fn=worker_init_fn,
        persistent_workers=cfg.num_workers > 0,
        drop_last=len(train_ds) > cfg.batch_size,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=device.startswith("cuda"),
        worker_init_fn=worker_init_fn,
        persistent_workers=cfg.num_workers > 0,
    )

    model, family = build_model(cfg.model_name, num_classes)
    model = model.to(device)

    class_weights = None
    if cfg.class_weights:
        counts = np.bincount(train_ds.labels, minlength=num_classes).astype(float)
        weights = counts.sum() / np.maximum(counts, 1) / num_classes
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights,
                                    label_smoothing=cfg.label_smoothing)

    set_backbone_frozen(model, family, frozen=True)
    optimizer = torch.optim.AdamW(
        make_param_groups(model, family, cfg.lr, cfg.backbone_lr_mult, cfg.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs - cfg.unfreeze_epoch), eta_min=cfg.lr * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp and device.startswith("cuda"))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0
    started = time.time()

    for epoch in range(1, cfg.epochs + 1):
        if epoch == cfg.unfreeze_epoch + 1:
            set_backbone_frozen(model, family, frozen=False)
            optimizer = torch.optim.AdamW(
                make_param_groups(model, family, cfg.lr, cfg.backbone_lr_mult, cfg.weight_decay)
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, cfg.epochs - epoch + 1), eta_min=cfg.lr * 0.01
            )

        backbone_frozen = epoch <= cfg.unfreeze_epoch
        max_batches = 2 if cfg.quick else None

        train_loss, train_acc, _, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler,
            cfg.use_amp, max_batches,
            cfg.mixup_alpha, cfg.cutmix_alpha, cfg.mix_prob,
        )
        if backbone_frozen:
            set_bn_eval(model)

        val_loss, val_acc, val_f1, y_true, y_pred = run_epoch(
            model, val_loader, criterion, device, None, None, cfg.use_amp, max_batches,
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        if verbose:
            print(f"[{tag or cfg.model_name}] {epoch:03d}/{cfg.epochs} "
                  f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.3f} f1 {val_f1:.3f}")

        score = {"acc": val_acc, "f1": val_f1, "loss": -val_loss}[cfg.monitor]
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if not cfg.quick and epochs_no_improve >= cfg.patience:
                if verbose:
                    print(f"Ранняя остановка на эпохе {epoch}")
                break

    duration = time.time() - started
    if best_state is not None:
        model.load_state_dict(best_state)

    final_loss, final_acc, final_f1, y_true, y_pred = run_epoch(
        model, val_loader, criterion, device, None, None, cfg.use_amp, None
    )
    metrics = compute_metrics(y_true, y_pred, num_classes)

    os.makedirs(cfg.out_dir, exist_ok=True)
    if best_state is not None:
        torch.save(
            {"model_state_dict": best_state, "classes": list(classes),
             "model_name": cfg.model_name, "img_size": cfg.img_size,
             "family": family},
            os.path.join(cfg.out_dir, f"model_best_{tag or cfg.model_name}.pth"),
        )

    plot_confusion(metrics["confusion"], classes,
                   os.path.join(cfg.out_dir, f"confusion_{tag or cfg.model_name}.png"),
                   f"Матрица ошибок: {tag or cfg.model_name}")
    plot_curves(history, os.path.join(cfg.out_dir, f"curves_{tag or cfg.model_name}.png"),
                tag or cfg.model_name)

    result = {
        "model": cfg.model_name,
        "tag": tag or cfg.model_name,
        "img_size": cfg.img_size,
        "epochs_planned": cfg.epochs,
        "epochs_done": len(history["val_loss"]),
        "best_epoch": best_epoch,
        "best_val_loss": final_loss,
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "val_weighted_f1": metrics["weighted_f1"],
        "duration_sec": round(duration, 1),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "tta": cfg.tta,
    }
    return model, history, metrics, result, (y_true, y_pred)


# ---------------------------------------------------------------------------
# Инференс
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_proba(model, frame: pd.DataFrame, classes: Sequence[str],
                  img_size: int, device: str, batch_size: int = 64,
                  num_workers: int = 2, tta: bool = False) -> np.ndarray:
    _, eval_tf = build_transforms(img_size)
    dataset = ManifestDataset(frame, classes, transform=eval_tf)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.startswith("cuda"))
    model.eval()
    probabilities = []
    for images, _ in loader:
        images = images.to(device)
        logits = model(images).softmax(dim=1)
        if tta:
            flipped = torch.flip(images, dims=[3])
            logits = (logits + model(flipped).softmax(dim=1)) / 2.0
        probabilities.append(logits.cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def save_submission(frame: pd.DataFrame, probabilities: np.ndarray,
                    classes: Sequence[str], path: str) -> None:
    ids = frame["id"] if "id" in frame.columns else frame["path"]
    predicted = [classes[i] for i in probabilities.argmax(axis=1)]
    pd.DataFrame({"id": ids, "class": predicted}).to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Сравнение моделей
# ---------------------------------------------------------------------------

def append_result(result: Dict[str, object], path: str) -> None:
    frame = pd.DataFrame([result])
    if os.path.exists(path):
        existing = pd.read_csv(path)
        # не дублируем прогоны одной модели с теми же настройками
        same = ((existing.get("tag") == result["tag"]) &
                (existing.get("epochs_planned") == result["epochs_planned"]) &
                (existing.get("img_size") == result["img_size"]))
        if same.any():
            existing = existing[~same]
        frame = pd.concat([existing, frame], ignore_index=True)
    frame.to_csv(path, index=False)


def benchmark(cfg: TrainConfig, models: List[str], frame: pd.DataFrame,
              classes: Sequence[str], results_path: str) -> str:
    train_frame, val_frame = stratified_split(frame, cfg.val_ratio, cfg.seed)
    best_name, best_score = "", -float("inf")
    for name in models:
        local = TrainConfig(**{**asdict(cfg), "model_name": name, "folds": 0})
        _, _, _, result, _ = fit(local, train_frame, val_frame, classes, tag=name)
        append_result(result, results_path)
        score = result["val_macro_f1"] if cfg.monitor == "f1" else result["val_accuracy"]
        if score > best_score:
            best_score, best_name = score, name
    return best_name


def stratified_split(frame: pd.DataFrame, val_ratio: float,
                     seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_frame, val_frame = train_test_split(
        frame, test_size=val_ratio, random_state=seed, stratify=frame["class"]
    )
    return train_frame.reset_index(drop=True), val_frame.reset_index(drop=True)


def cross_validate(cfg: TrainConfig, frame: pd.DataFrame, classes: Sequence[str],
                   results_path: str) -> Dict[str, object]:
    skf = StratifiedKFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)
    oof_true, oof_pred = [], []
    fold_results = []
    test_probabilities = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(frame, frame["class"]), start=1):
        train_frame = frame.iloc[train_idx].reset_index(drop=True)
        val_frame = frame.iloc[val_idx].reset_index(drop=True)
        tag = f"{cfg.model_name}_fold{fold}"
        model, _, metrics, result, (y_true, y_pred) = fit(
            cfg, train_frame, val_frame, classes, tag=tag
        )
        oof_true.extend(y_true)
        oof_pred.extend(y_pred)
        fold_results.append(result)
        append_result(result, results_path)

        if cfg.test_dir:
            test_frame = build_test_frame(cfg.test_dir)
            if len(test_frame):
                test_probabilities.append(predict_proba(
                    model, test_frame, classes, cfg.img_size, cfg.device,
                    cfg.batch_size, cfg.num_workers, cfg.tta,
                ))

    oof_metrics = compute_metrics(oof_true, oof_pred, len(classes))
    summary = {
        "model": cfg.model_name,
        "folds": cfg.folds,
        "oof_accuracy": oof_metrics["accuracy"],
        "oof_macro_f1": oof_metrics["macro_f1"],
        "fold_accuracy_mean": float(np.mean([r["val_accuracy"] for r in fold_results])),
        "fold_accuracy_std": float(np.std([r["val_accuracy"] for r in fold_results])),
        "fold_f1_mean": float(np.mean([r["val_macro_f1"] for r in fold_results])),
        "fold_f1_std": float(np.std([r["val_macro_f1"] for r in fold_results])),
    }

    pd.DataFrame({"y_true": oof_true, "y_pred": oof_pred}).to_csv(
        os.path.join(cfg.out_dir, f"oof_{cfg.model_name}.csv"), index=False
    )
    plot_confusion(oof_metrics["confusion"], classes,
                   os.path.join(cfg.out_dir, f"confusion_oof_{cfg.model_name}.png"),
                   f"OOF матрица ошибок: {cfg.model_name}")

    if test_probabilities:
        mean_probs = np.mean(np.stack(test_probabilities, axis=0), axis=0)
        test_frame = build_test_frame(cfg.test_dir)
        save_submission(test_frame, mean_probs, classes,
                        os.path.join(cfg.out_dir, f"submission_{cfg.model_name}.csv"))
        summary["ensembled_test"] = True

    return summary


def build_test_frame(test_dir: str) -> pd.DataFrame:
    if not test_dir or not os.path.isdir(test_dir):
        return pd.DataFrame(columns=["id", "path", "class"])
    files = sorted(f for f in os.listdir(test_dir)
                   if not f.startswith(".") and os.path.isfile(os.path.join(test_dir, f)))
    return pd.DataFrame({
        "id": [os.path.splitext(f)[0] for f in files],
        "path": [os.path.join(test_dir, f) for f in files],
        "class": [""] * len(files),
    })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Классификация аниме-лиц")
    parser.add_argument("--manifest", type=str, default="train.csv")
    parser.add_argument("--train_dir", type=str, default="")
    parser.add_argument("--test_dir", type=str, default="")
    parser.add_argument("--classes", type=str, default="",
                        help="Список классов через запятую (иначе берутся из данных)")
    parser.add_argument("--model", type=str, default="resnet18",
                        help="|".join(MODEL_ZOO))
    parser.add_argument("--benchmark", type=str, default="")
    parser.add_argument("--auto_select", action="store_true")
    parser.add_argument("--epochs_long", type=int, default=30)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone_lr_mult", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--unfreeze_epoch", type=int, default=1)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--monitor", type=str, default="f1", choices=["acc", "f1", "loss"])
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--class_weights", action="store_true")
    parser.add_argument("--mixup", type=float, default=0.0,
                        help="alpha для Mixup, например 0.4 (0 = выключен)")
    parser.add_argument("--cutmix", type=float, default=0.0,
                        help="alpha для CutMix, например 1.0 (0 = выключен)")
    parser.add_argument("--mix_prob", type=float, default=0.5,
                        help="вероятность применить Mixup/CutMix к батчу")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=".")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--dry_run", action="store_true",
                        help="Проверить данные и разбиение, не обучая")
    args = parser.parse_args()

    return TrainConfig(
        manifest=args.manifest,
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        classes=[c.strip() for c in args.classes.split(",") if c.strip()],
        model_name=args.model,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        backbone_lr_mult=args.backbone_lr_mult,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        unfreeze_epoch=args.unfreeze_epoch,
        patience=args.patience,
        monitor=args.monitor,
        val_ratio=args.val_ratio,
        folds=args.folds,
        tta=args.tta,
        use_amp=not args.no_amp,
        class_weights=args.class_weights,
        mixup_alpha=args.mixup,
        cutmix_alpha=args.cutmix,
        mix_prob=args.mix_prob,
        num_workers=args.num_workers,
        seed=args.seed,
        out_dir=args.out_dir,
        quick=args.quick,
    ), args


def main() -> None:
    cfg, args = parse_args()
    os.makedirs(cfg.out_dir, exist_ok=True)
    results_path = os.path.join(cfg.out_dir, "results.csv")

    frame, classes = load_manifest(cfg)
    if frame.empty:
        raise RuntimeError("Данные не найдены")
    missing = [p for p in frame["path"].head(200)
               if not os.path.isabs(p) and not os.path.isfile(p)]
    if missing:
        print(f"Внимание: не найдено {len(missing)} файлов из первых 200. "
              f"Пример: {missing[0]}")

    counts = frame["class"].value_counts()
    print(f"Устройство: {cfg.device}")
    print(f"Изображений: {len(frame)}, классов: {len(classes)}")
    for name, count in counts.items():
        print(f"  {name}: {count}")
    imbalance = counts.max() / max(1, counts.min())
    if imbalance > 1.5:
        print(f"Дисбаланс классов x{imbalance:.1f}. Рекомендуется --class_weights")

    if args.dry_run:
        train_frame, val_frame = stratified_split(frame, cfg.val_ratio, cfg.seed)
        print(f"Train: {len(train_frame)}, Val: {len(val_frame)}")
        print(val_frame["class"].value_counts().to_string())
        return

    if args.auto_select:
        models = [m.strip() for m in
                  (args.benchmark or "resnet18,resnet34,efficientnet_b0").split(",")
                  if m.strip()]
        best = benchmark(cfg, models, frame, classes, results_path)
        print(f"Лучшая модель по валидации: {best}")
        cfg.model_name = best
        cfg.epochs = args.epochs_long

    if cfg.folds and cfg.folds >= 2:
        summary = cross_validate(cfg, frame, classes, results_path)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        with open(os.path.join(cfg.out_dir, f"cv_summary_{cfg.model_name}.json"),
                  "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        return

    if args.benchmark and not args.auto_select:
        models = [m.strip() for m in args.benchmark.split(",") if m.strip()]
        benchmark(cfg, models, frame, classes, results_path)
        return

    train_frame, val_frame = stratified_split(frame, cfg.val_ratio, cfg.seed)
    model, history, metrics, result, _ = fit(cfg, train_frame, val_frame, classes)
    append_result(result, results_path)

    print("\nИтог:")
    print(f"  accuracy   {metrics['accuracy']:.4f}")
    print(f"  macro-F1   {metrics['macro_f1']:.4f}")
    print(f"  weighted-F1 {metrics['weighted_f1']:.4f}")
    for index, name in enumerate(classes):
        precision = metrics["per_class"]["precision"][index]
        recall = metrics["per_class"]["recall"][index]
        support = metrics["per_class"]["support"][index]
        print(f"  {name:<12} P {precision:.3f}  R {recall:.3f}  n={support}")

    if cfg.test_dir:
        test_frame = build_test_frame(cfg.test_dir)
        if len(test_frame):
            probabilities = predict_proba(
                model, test_frame, classes, cfg.img_size, cfg.device,
                cfg.batch_size, cfg.num_workers, cfg.tta,
            )
            save_submission(test_frame, probabilities, classes,
                            os.path.join(cfg.out_dir, "submission.csv"))
            print("Сохранено: submission.csv")


if __name__ == "__main__":
    main()
