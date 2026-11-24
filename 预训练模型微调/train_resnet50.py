# -*- coding: utf-8 -*-
"""
ResNet50 表情识别训练（140轮对比实验）
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import csv
from collections import defaultdict

# 路径配置
DATA_DIR = Path(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\03_student_prepared")
OUTPUT_DIR = Path(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\02_rafdb_train\runs\resnet50_140epochs")

# 表情类别
EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}


class EmotionDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform
        for emotion in EMOTIONS:
            emotion_dir = root_dir / emotion
            if emotion_dir.exists():
                for img_path in emotion_dir.iterdir():
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        self.samples.append((str(img_path), EMOTION_TO_ID[emotion]))
        print(f"  加载 {len(self.samples)} 张图片 from {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def get_transform(image_size=224, is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return total_loss / total, 100. * correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return total_loss / total, 100. * correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载数据
    print("\n加载训练集...")
    train_dataset = EmotionDataset(DATA_DIR / "train", transform=get_transform(224, is_train=True))
    print("加载验证集...")
    val_dataset = EmotionDataset(DATA_DIR / "val", transform=get_transform(224, is_train=False))
    print("加载测试集...")
    test_dataset = EmotionDataset(DATA_DIR / "test", transform=get_transform(224, is_train=False))

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

    print(f"训练集: {len(train_dataset)} 张")
    print(f"验证集: {len(val_dataset)} 张")
    print(f"测试集: {len(test_dataset)} 张")

    # 创建 ResNet50 模型（使用预训练权重）
    print("\n加载 ResNet50 预训练模型...")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 7)  # 7个表情类别
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=140)

    # 训练
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_acc = 0

    print("\n开始训练 ResNet50 (140轮)...")
    print("预计时间较长，请耐心等待...\n")

    for epoch in range(1, 141):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), OUTPUT_DIR / "best.pt")
            print(f"  [保存] best.pt (val_acc={val_acc:.2f}%)")

        print(f"Epoch {epoch:3d}/140 | train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | val_loss={val_loss:.4f} val_acc={val_acc:.2f}%")

        # 每20轮打印一次进度
        if epoch % 20 == 0:
            print(f"\n--- 已完成 {epoch}/140 轮，当前最佳验证准确率: {best_val_acc:.2f}% ---\n")

    # 测试最佳模型
    model.load_state_dict(torch.load(OUTPUT_DIR / "best.pt"))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\n测试集准确率: {test_acc:.2f}%")

    # 保存结果
    with open(OUTPUT_DIR / "history.csv", 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc'])
        writer.writeheader()
        writer.writerows(history)

    print(f"\n训练完成！")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print(f"测试准确率: {test_acc:.2f}%")
    print(f"模型保存位置: {OUTPUT_DIR / 'best.pt'}")


if __name__ == "__main__":
    main()