# -*- coding: utf-8 -*-
"""
文件编号：train_lib
所属周次：Week 2
实训步骤：训练公共逻辑
功能作用：提供 PyTorch Dataset、Transform、训练/验证循环、模型保存与评估指标。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import random

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# 保证 models/ 可导入
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import week2_utils as utils
from models.emotion_models import create_model

cfg = utils.cfg


class EmotionImageDataset(Dataset):
    def __init__(self, rows: Sequence[Tuple[Path, int]], transform=None):
        self.rows = list(rows)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        path, label = self.rows[index]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            # 极少数损坏图像回退为黑图，避免课堂训练中断；同时保留路径方便后续检查。
            image = Image.new("RGB", (cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), (0, 0, 0))
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label), str(path)


class Compose:
    def __init__(self, ops):
        self.ops = list(ops)

    def __call__(self, image):
        for op in self.ops:
            image = op(image)
        return image


class ResizeSquare:
    def __init__(self, size: int):
        self.size = int(size)

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.resize((self.size, self.size), Image.BILINEAR)


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = float(p)

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() < self.p:
            return image.transpose(Image.FLIP_LEFT_RIGHT)
        return image


class RandomRotation:
    def __init__(self, degrees: float = 8):
        self.degrees = float(degrees)

    def __call__(self, image: Image.Image) -> Image.Image:
        angle = random.uniform(-self.degrees, self.degrees)
        return image.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))


class ColorJitterSimple:
    def __init__(self, brightness: float = 0.25, contrast: float = 0.25, saturation: float = 0.15):
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)

    def _factor(self, amount: float) -> float:
        return random.uniform(max(0.0, 1.0 - amount), 1.0 + amount)

    def __call__(self, image: Image.Image) -> Image.Image:
        image = ImageEnhance.Brightness(image).enhance(self._factor(self.brightness))
        image = ImageEnhance.Contrast(image).enhance(self._factor(self.contrast))
        image = ImageEnhance.Color(image).enhance(self._factor(self.saturation))
        return image


class ToTensorNormalize:
    def __init__(self, mean=None, std=None):
        self.mean = np.asarray(mean or [0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std or [0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        arr = arr[:, :, :3].transpose(2, 0, 1)
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr.astype(np.float32))


def get_transforms(image_size: int, split: str, strong_aug: bool = False):
    ops = [ResizeSquare(image_size)]
    if split == "train":
        ops.extend([RandomHorizontalFlip(p=0.5), RandomRotation(degrees=8)])
        if strong_aug:
            ops.append(ColorJitterSimple(brightness=0.25, contrast=0.25, saturation=0.15))
    ops.append(ToTensorNormalize())
    return Compose(ops)


def build_loaders(prepared_dir: Path, batch_size: int, image_size: int, num_workers: int, strong_aug: bool = False):
    train_rows = utils.read_split_txt(prepared_dir, "train")
    val_rows = utils.read_split_txt(prepared_dir, "val")
    test_rows = utils.read_split_txt(prepared_dir, "test")

    if not train_rows:
        raise RuntimeError(f"未找到训练集，请先运行 week2_1_prepare_rafdb.py 或检查目录: {prepared_dir}")
    if not val_rows:
        print("[提示] 未找到验证集，将使用测试集作为验证集；正式实验不建议这样做。")
        val_rows = test_rows
    if not val_rows:
        print("[提示] 未找到验证/测试集，将从训练集中临时划分验证集。")
        splits = utils.stratified_split(train_rows, val_ratio=0.2, test_ratio=0.0, seed=cfg.RANDOM_SEED)
        train_rows = splits["train"]
        val_rows = splits["val"]

    train_ds = EmotionImageDataset(train_rows, transform=get_transforms(image_size, "train", strong_aug=strong_aug))
    val_ds = EmotionImageDataset(val_rows, transform=get_transforms(image_size, "val"))
    test_ds = EmotionImageDataset(test_rows, transform=get_transforms(image_size, "test")) if test_rows else None

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = None
    if test_ds is not None and len(test_ds) > 0:
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader, train_rows, val_rows, test_rows


def choose_device(device_arg: str = "auto") -> torch.device:
    if device_arg and device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    pred = torch.argmax(logits, dim=1)
    return float((pred == targets).float().mean().item())


def macro_f1_np(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> float:
    f1s: List[float] = []
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        f1s.append(float(f1))
    return float(np.mean(f1s))


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer, device: torch.device, scaler=None) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    use_amp = scaler is not None and device.type == "cuda"

    pbar = tqdm(loader, desc="train", leave=False)
    for images, labels, _paths in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(1) == labels).sum().item())
        total += bs
        pbar.set_postfix(loss=total_loss / max(total, 1), acc=total_correct / max(total, 1))

    return {"loss": total_loss / max(total, 1), "acc": total_correct / max(total, 1)}


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, criterion, device: torch.device) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    probs_all: List[List[float]] = []
    paths_all: List[str] = []

    pbar = tqdm(loader, desc="eval", leave=False)
    for images, labels, paths in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((pred == labels).sum().item())
        total += bs
        y_true.extend(labels.cpu().numpy().astype(int).tolist())
        y_pred.extend(pred.cpu().numpy().astype(int).tolist())
        probs_all.extend(probs.cpu().numpy().tolist())
        paths_all.extend(list(paths))

    acc = total_correct / max(total, 1)
    f1 = macro_f1_np(y_true, y_pred, len(cfg.EMOTION_CLASSES)) if y_true else 0.0
    return {
        "loss": total_loss / max(total, 1),
        "acc": acc,
        "macro_f1": f1,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_all,
        "paths": paths_all,
    }


def save_checkpoint(path: Path, model: nn.Module, optimizer, epoch: int, args_dict: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "args": args_dict,
        "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))},
        "classes": cfg.EMOTION_CLASSES,
        "class_to_id": cfg.CLASS_TO_ID,
        "image_size": int(args_dict.get("image_size", cfg.IMAGE_SIZE)),
        "model_name": args_dict.get("model", cfg.DEFAULT_MODEL_NAME),
    }
    torch.save(payload, str(path))


def load_checkpoint_model(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    model_name = ckpt.get("model_name") or ckpt.get("args", {}).get("model", cfg.DEFAULT_MODEL_NAME)
    image_size = int(ckpt.get("image_size") or ckpt.get("args", {}).get("image_size", cfg.IMAGE_SIZE))
    model = create_model(model_name=model_name, num_classes=len(cfg.EMOTION_CLASSES), pretrained=False)
    state = ckpt.get("model_state", ckpt)
    new_state = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module."):]
        new_state[k] = v
    model.load_state_dict(new_state, strict=True)
    model.to(device)
    model.eval()
    return model, ckpt, model_name, image_size


def write_history_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"])
        writer.writeheader()
