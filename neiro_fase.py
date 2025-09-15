import os
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import (
    resnet18, resnet34, mobilenet_v3_small, efficientnet_b0,
    ResNet18_Weights, ResNet34_Weights,
    MobileNet_V3_Small_Weights, EfficientNet_B0_Weights
)
import matplotlib.pyplot as plt

# опциональные зависимости для прогресса/логов
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None  # type: ignore
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x  # без прогресса


CLASSES: List[str] = ['Гароу', 'Генос', 'Сайтама', 'Соник', 'Татсумаки', 'Фубуки']


@dataclass
class TrainConfig:
    train_dir: str = os.path.join('train', 'train')
    test_dir: str = os.path.join('test', 'test')
    img_size: int = 224
    batch_size: int = 32
    epochs: int = 5
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42
    quick: bool = False
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_name: str = 'resnet18'
    label_smoothing: float = 0.05
    unfreeze_epoch: int = 1
    patience: int = 5
    val_ratio: float = 0.2
    weighted_sampler: bool = False
    resume_from: Optional[str] = None
    use_progress: bool = False
    use_tensorboard: bool = False
    run_name: Optional[str] = None


class AnimeDataset(Dataset):
    def __init__(self, base_path: str, classes: List[str], transform=None):
        self.base_path = base_path
        self.classes = classes
        self.transform = transform
        self.images: List[str] = []
        self.labels: List[int] = []
        for class_index, class_name in enumerate(classes):
            class_path = os.path.join(base_path, class_name)
            if not os.path.isdir(class_path):
                continue
            for file_name in sorted(os.listdir(class_path)):
                file_path = os.path.join(class_path, file_name)
                self.images.append(file_path)
                self.labels.append(class_index)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.images[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


class TestDataset(Dataset):
    def __init__(self, base_path: str, transform=None):
        self.base_path = base_path
        self.transform = transform
        self.images = sorted([f for f in os.listdir(base_path) if not f.startswith('.')])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        file_name = self.images[idx]
        img_path = os.path.join(self.base_path, file_name)
        img = Image.open(img_path).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img, file_name


def get_transforms(img_size: int):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, eval_tf


def build_model(model_name: str, num_classes: int, device: str) -> nn.Module:
    name = model_name.lower()
    if name == 'resnet18':
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif name == 'resnet34':
        weights = ResNet34_Weights.IMAGENET1K_V1
        model = resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif name == 'mobilenet_v3_small':
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif name == 'efficientnet_b0':
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")
    return model.to(device)


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool):
    name = model_name.lower()
    if name in ('resnet18', 'resnet34'):
        for param in model.parameters():
            param.requires_grad = trainable
        for param in model.fc.parameters():
            param.requires_grad = True
    elif name in ('mobilenet_v3_small', 'efficientnet_b0'):
        for param in model.parameters():
            param.requires_grad = trainable
        for param in model.classifier.parameters():
            param.requires_grad = True


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).float().mean().item()
    return correct


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer, device: str, max_batches: Optional[int] = None) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.detach().cpu().item()
        running_acc += accuracy_from_logits(logits.detach(), labels)

    steps = max(1, min(len(loader), max_batches or len(loader)))
    return running_loss / steps, running_acc / steps


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device: str, max_batches: Optional[int] = None) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        running_loss += loss.detach().cpu().item()
        running_acc += accuracy_from_logits(logits.detach(), labels)

    steps = max(1, min(len(loader), max_batches or len(loader)))
    return running_loss / steps, running_acc / steps


def plot_class_distribution(dataset: AnimeDataset, out_path: str):
    counts = np.bincount(np.array(dataset.labels), minlength=len(CLASSES))
    plt.figure(figsize=(8, 4))
    plt.bar(range(len(CLASSES)), counts)
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=45, ha='right')
    plt.title('Распределение классов')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_curves(history: Dict[str, List[float]], out_path: str):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='train')
    plt.plot(epochs, history['val_loss'], label='val')
    plt.title('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='train')
    plt.plot(epochs, history['val_acc'], label='val')
    plt.title('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _compute_sample_weights_for_subset(full_labels: List[int], indices: List[int]) -> List[float]:
    subset_labels = [full_labels[i] for i in indices]
    class_counts = np.bincount(np.array(subset_labels), minlength=len(CLASSES))
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = [class_weights[label] for label in subset_labels]
    return sample_weights


def fit(cfg: TrainConfig) -> Tuple[nn.Module, Dict[str, List[float]], float]:
    torch.manual_seed(cfg.seed)

    os.makedirs('plots', exist_ok=True)

    writer = None
    if cfg.use_tensorboard and SummaryWriter is not None:
        run_name = cfg.run_name or f"{cfg.model_name}_img{cfg.img_size}_bs{cfg.batch_size}"
        writer = SummaryWriter(log_dir=os.path.join('runs', run_name))

    train_tf, eval_tf = get_transforms(cfg.img_size)
    full_train = AnimeDataset(cfg.train_dir, CLASSES, transform=train_tf)
    if len(full_train) == 0:
        raise RuntimeError(f"Не найдены изображения в каталоге '{cfg.train_dir}'. Проверьте пути.")

    plot_class_distribution(full_train, os.path.join('plots', 'class_distribution.png'))

    val_size = max(1, int(len(full_train) * cfg.val_ratio))
    train_size = len(full_train) - val_size
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size])

    val_dataset.dataset.transform = eval_tf

    if cfg.weighted_sampler:
        sample_weights = _compute_sample_weights_for_subset(full_train.labels, train_dataset.indices)
        sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights), num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers)
    else:
        train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    model = build_model(cfg.model_name, num_classes=len(CLASSES), device=cfg.device)

    if cfg.resume_from and os.path.isfile(cfg.resume_from):
        ckpt = torch.load(cfg.resume_from, map_location=cfg.device)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"Загружены веса из {cfg.resume_from}")

    set_backbone_trainable(model, cfg.model_name, trainable=False)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0
    best_path = f'model_best_{cfg.model_name}.pth'
    epochs_no_improve = 0

    for epoch in range(cfg.epochs):
        if epoch == cfg.unfreeze_epoch:
            set_backbone_trainable(model, cfg.model_name, trainable=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

        max_batches = 2 if cfg.quick else None
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        iterator = enumerate(train_loader)
        if cfg.use_progress:
            iterator = tqdm(iterator, total=min(len(train_loader), max_batches or len(train_loader)), desc=f"Epoch {epoch+1}/{cfg.epochs}")
        for it in iterator:
            if cfg.use_progress:
                batch_index, (images, labels) = it
            else:
                batch_index, (images, labels) = it
            if max_batches is not None and batch_index >= max_batches:
                break
            images = images.to(cfg.device)
            labels = labels.to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.detach().cpu().item()
            running_acc += accuracy_from_logits(logits.detach(), labels)
            if cfg.use_progress and writer is not None:
                writer.add_scalar('train/iter_loss', loss.detach().cpu().item(), epoch * len(train_loader) + batch_index)
        steps = max(1, min(len(train_loader), max_batches or len(train_loader)))
        train_loss, train_acc = running_loss / steps, running_acc / steps
        val_loss, val_acc = evaluate(model, val_loader, criterion, cfg.device, max_batches)
        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        if writer is not None:
            writer.add_scalar('train/epoch_loss', train_loss, epoch)
            writer.add_scalar('train/epoch_acc', train_acc, epoch)
            writer.add_scalar('val/loss', val_loss, epoch)
            writer.add_scalar('val/acc', val_acc, epoch)
        print(f"[{cfg.model_name}] Epoch {epoch + 1}/{cfg.epochs} - train_loss: {train_loss:.4f} acc: {train_acc:.3f} | val_loss: {val_loss:.4f} acc: {val_acc:.3f}")

        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            torch.save({'model_state_dict': model.state_dict(), 'classes': CLASSES}, best_path)
            print(f"Saved new best model to {best_path} (val_acc={best_val_acc:.3f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if not cfg.quick and epochs_no_improve >= cfg.patience:
                print("Early stopping: нет улучшений по валидации")
                break

    if os.path.isfile(best_path):
        ckpt_best = torch.load(best_path, map_location=cfg.device)
        model.load_state_dict(ckpt_best['model_state_dict'])

    plot_curves(history, os.path.join('plots', f'loss_acc_{cfg.model_name}.png'))

    if writer is not None:
        writer.flush()
        writer.close()

    return model, history, best_val_acc


@torch.no_grad()
def predict_test(model: nn.Module, test_dir: str, img_size: int, device: str) -> pd.DataFrame:
    _, eval_tf = get_transforms(img_size)
    dataset = TestDataset(test_dir, transform=eval_tf)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    model.eval()
    results: List[Tuple[str, str]] = []
    for images, file_names in loader:
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().numpy().tolist()
        for file_name, pred_idx in zip(file_names, preds):
            results.append((os.path.splitext(file_name)[0], CLASSES[pred_idx]))
    df = pd.DataFrame(results, columns=['id', 'class'])
    return df


def append_results(model_name: str, history: Dict[str, List[float]], best_val_acc: float, epochs: int):
    df = pd.DataFrame([
        {
            'model': model_name,
            'epochs': epochs,
            'best_val_acc': best_val_acc,
            'last_val_acc': history['val_acc'][-1] if history['val_acc'] else np.nan,
            'last_train_acc': history['train_acc'][-1] if history['train_acc'] else np.nan,
            'last_val_loss': history['val_loss'][-1] if history['val_loss'] else np.nan,
            'last_train_loss': history['train_loss'][-1] if history['train_loss'] else np.nan,
        }
    ])
    csv_path = 'results.csv'
    if os.path.exists(csv_path):
        base = pd.read_csv(csv_path)
        base = pd.concat([base, df], ignore_index=True)
        base.to_csv(csv_path, index=False)
    else:
        df.to_csv(csv_path, index=False)


def benchmark(cfg: TrainConfig, models: List[str]) -> str:
    best_name = ''
    best_acc = -1.0
    for name in models:
        cfg_local = TrainConfig(
            train_dir=cfg.train_dir,
            test_dir=cfg.test_dir,
            img_size=cfg.img_size,
            batch_size=cfg.batch_size,
            epochs=cfg.epochs,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            num_workers=cfg.num_workers,
            seed=cfg.seed,
            quick=cfg.quick,
            device=cfg.device,
            model_name=name,
            label_smoothing=cfg.label_smoothing,
            unfreeze_epoch=cfg.unfreeze_epoch,
            patience=cfg.patience,
            val_ratio=cfg.val_ratio,
            weighted_sampler=cfg.weighted_sampler,
            resume_from=cfg.resume_from,
        )
        _, history, best_val_acc = fit(cfg_local)
        append_results(name, history, best_val_acc, cfg_local.epochs)
        if best_val_acc > best_acc:
            best_acc = best_val_acc
            best_name = name
    return best_name


def main():
    parser = argparse.ArgumentParser(description='Классификация аниме-лиц (ResNet/EfficientNet/MobileNet)')
    parser.add_argument('--train_dir', type=str, default=os.path.join('train', 'train'))
    parser.add_argument('--test_dir', type=str, default=os.path.join('test', 'test'))
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--quick', action='store_true', help='Быстрый прогон: по 2 батча на эпоху')
    parser.add_argument('--model', type=str, default='resnet18', help='resnet18|resnet34|mobilenet_v3_small|efficientnet_b0')
    parser.add_argument('--benchmark', type=str, default='', help='Список моделей через запятую для сравнения')
    parser.add_argument('--auto_select', action='store_true', help='Выбрать лучшую модель по валидации и дообучить дольше')
    parser.add_argument('--epochs_long', type=int, default=20, help='Эпох для финального дообучения лучшей модели')
    parser.add_argument('--label_smoothing', type=float, default=0.05)
    parser.add_argument('--unfreeze_epoch', type=int, default=1)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--interactive', action='store_true', help='Интерактивный выбор модели (меню 1–4)')
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--weighted_sampler', action='store_true')
    parser.add_argument('--resume_from', type=str, default='')
    parser.add_argument('--progress', action='store_true', help='Показывать прогресс-бар (tqdm)')
    parser.add_argument('--tensorboard', action='store_true', help='Логировать метрики в TensorBoard (runs/)')
    parser.add_argument('--run_name', type=str, default='')
    args = parser.parse_args()

    model_map = {
        '1': 'resnet18',
        '2': 'resnet34',
        '3': 'mobilenet_v3_small',
        '4': 'efficientnet_b0',
    }

    chosen_model = args.model
    if args.interactive:
        print('Выберите модель:')
        print('  1) resnet18')
        print('  2) resnet34')
        print('  3) mobilenet_v3_small')
        print('  4) efficientnet_b0')
        choice = input('Введите номер модели (1-4): ').strip()
        chosen_model = model_map.get(choice, args.model)
        print(f"Выбрана модель: {chosen_model}")

    cfg = TrainConfig(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        quick=bool(args.quick),
        device='cuda' if torch.cuda.is_available() else 'cpu',
        model_name=chosen_model,
        label_smoothing=args.label_smoothing,
        unfreeze_epoch=args.unfreeze_epoch,
        patience=args.patience,
        val_ratio=args.val_ratio,
        weighted_sampler=bool(args.weighted_sampler),
        resume_from=(args.resume_from or None),
        use_progress=bool(args.progress),
        use_tensorboard=bool(args.tensorboard),
        run_name=(args.run_name or None),
    )

    print(f"Device: {cfg.device}")
    print(f"Train dir: {cfg.train_dir} | Test dir: {cfg.test_dir}")

    if args.auto_select:
        models = [m.strip() for m in (args.benchmark or 'resnet18,resnet34,mobilenet_v3_small,efficientnet_b0').split(',') if m.strip()]
        print(f"Auto-select: сравниваю {models}")
        best_name = benchmark(cfg, models)
        print(f"Лучшая модель по валидации: {best_name}")
        cfg_final = cfg
        cfg_final.model_name = best_name
        cfg_final.epochs = args.epochs_long
        cfg_final.quick = False
        model, history, best_val_acc = fit(cfg_final)
        append_results(cfg_final.model_name + '_final', history, best_val_acc, cfg_final.epochs)
        df_sub = predict_test(model, cfg_final.test_dir, cfg_final.img_size, cfg_final.device)
        df_sub.to_csv('submission.csv', index=False)
        print("Saved submission.csv")
    elif args.benchmark:
        models = [m.strip() for m in args.benchmark.split(',') if m.strip()]
        benchmark(cfg, models)
    else:
        model, history, best_val_acc = fit(cfg)
        append_results(cfg.model_name, history, best_val_acc, cfg.epochs)
        df_sub = predict_test(model, cfg.test_dir, cfg.img_size, cfg.device)
        df_sub.to_csv('submission.csv', index=False)
        print("Saved submission.csv")


if __name__ == '__main__':
    main()