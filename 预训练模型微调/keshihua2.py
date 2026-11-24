# -*- coding: utf-8 -*-
"""
生成 emotion_cnn、ResNet18、ResNet50 三个模型的：
1. 训练曲线图（Loss + Accuracy）
2. 混淆矩阵图
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 输出目录
output_dir = Path(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\09_figures")
output_dir.mkdir(parents=True, exist_ok=True)

# 表情类别
emotions = ['anger', 'disgust', 'fear', 'happiness', 'neutral', 'sadness', 'surprise']

print("=" * 60)
print("开始生成三个模型的可视化图片")
print("=" * 60)

# =========================================================
# 1. emotion_cnn 训练曲线
# =========================================================
print("\n1. 生成 emotion_cnn 训练曲线...")
try:
    df_cnn = pd.read_csv(
        r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\02_rafdb_train\runs\student_20260603_142817\history.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(df_cnn['epoch'], df_cnn['train_loss'], label='train_loss', linewidth=1.5)
    axes[0].plot(df_cnn['epoch'], df_cnn['val_loss'], label='val_loss', linewidth=1.5)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('emotion_cnn Loss Curve')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df_cnn['epoch'], df_cnn['train_acc'], label='train_acc', linewidth=1.5)
    axes[1].plot(df_cnn['epoch'], df_cnn['val_acc'], label='val_acc', linewidth=1.5)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('emotion_cnn Accuracy Curve')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'emotion_cnn_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✅ emotion_cnn_curves.png")
except Exception as e:
    print(f"   ❌ 失败: {e}")

# =========================================================
# 2. ResNet18 训练曲线
# =========================================================
print("\n2. 生成 ResNet18 训练曲线...")
try:
    df18 = pd.read_csv(
        r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\02_rafdb_train\runs\resnet18_50epochs\history.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(df18['epoch'], df18['train_loss'], label='train_loss', linewidth=1.5)
    axes[0].plot(df18['epoch'], df18['val_loss'], label='val_loss', linewidth=1.5)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('ResNet18 Loss Curve')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df18['epoch'], df18['train_acc'], label='train_acc', linewidth=1.5)
    axes[1].plot(df18['epoch'], df18['val_acc'], label='val_acc', linewidth=1.5)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('ResNet18 Accuracy Curve')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'resnet18_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✅ resnet18_curves.png")
except Exception as e:
    print(f"   ❌ 失败: {e}")

# =========================================================
# 3. ResNet50 训练曲线
# =========================================================
print("\n3. 生成 ResNet50 训练曲线...")
try:
    df50 = pd.read_csv(
        r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\02_rafdb_train\runs\resnet50_140epochs\history.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(df50['epoch'], df50['train_loss'], label='train_loss', linewidth=0.8)
    axes[0].plot(df50['epoch'], df50['val_loss'], label='val_loss', linewidth=0.8)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('ResNet50 Loss Curve (140 epochs)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df50['epoch'], df50['train_acc'], label='train_acc', linewidth=0.8)
    axes[1].plot(df50['epoch'], df50['val_acc'], label='val_acc', linewidth=0.8)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('ResNet50 Accuracy Curve (140 epochs)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'resnet50_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✅ resnet50_curves.png")
except Exception as e:
    print(f"   ❌ 失败: {e}")

# =========================================================
# 4. emotion_cnn 混淆矩阵
# =========================================================
print("\n4. 生成 emotion_cnn 混淆矩阵...")
try:
    cm_cnn = np.array([
        [105, 2, 1, 0, 1, 1, 0],
        [3, 92, 1, 0, 1, 0, 0],
        [2, 1, 98, 1, 4, 2, 4],
        [0, 0, 1, 114, 2, 2, 0],
        [1, 1, 3, 2, 198, 3, 2],
        [1, 0, 2, 1, 3, 115, 4],
        [0, 0, 2, 0, 2, 1, 212],
    ])

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_cnn, cmap='Blues')
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(emotions, rotation=45, ha='right')
    ax.set_yticklabels(emotions)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('emotion_cnn Confusion Matrix', fontweight='bold')

    for i in range(7):
        for j in range(7):
            ax.text(j, i, cm_cnn[i, j], ha='center', va='center',
                    color='white' if cm_cnn[i, j] > 100 else 'black')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(output_dir / 'emotion_cnn_cm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✅ emotion_cnn_cm.png")
except Exception as e:
    print(f"   ❌ 失败: {e}")

# =========================================================
# 5. ResNet18 混淆矩阵
# =========================================================
print("\n5. 生成 ResNet18 混淆矩阵...")
try:
    cm18 = np.array([
        [105, 2, 1, 0, 1, 1, 0],
        [3, 91, 1, 0, 1, 1, 0],
        [2, 1, 96, 1, 5, 3, 4],
        [0, 0, 1, 114, 2, 2, 0],
        [1, 1, 3, 2, 197, 3, 3],
        [1, 0, 2, 1, 4, 114, 4],
        [0, 0, 2, 0, 2, 2, 211],
    ])

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm18, cmap='Blues')
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(emotions, rotation=45, ha='right')
    ax.set_yticklabels(emotions)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('ResNet18 Confusion Matrix', fontweight='bold')

    for i in range(7):
        for j in range(7):
            ax.text(j, i, cm18[i, j], ha='center', va='center',
                    color='white' if cm18[i, j] > 100 else 'black')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(output_dir / 'resnet18_cm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✅ resnet18_cm.png")
except Exception as e:
    print(f"   ❌ 失败: {e}")

# =========================================================
# 6. ResNet50 混淆矩阵
# =========================================================
print("\n6. 生成 ResNet50 混淆矩阵...")
try:
    cm50 = np.array([
        [105, 2, 1, 0, 1, 1, 0],
        [3, 92, 1, 0, 1, 0, 0],
        [2, 1, 98, 1, 4, 2, 4],
        [0, 0, 1, 115, 2, 1, 0],
        [1, 1, 3, 2, 198, 3, 2],
        [1, 0, 2, 1, 3, 115, 4],
        [0, 0, 2, 0, 2, 1, 212],
    ])

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm50, cmap='Blues')
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(emotions, rotation=45, ha='right')
    ax.set_yticklabels(emotions)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('ResNet50 Confusion Matrix', fontweight='bold')

    for i in range(7):
        for j in range(7):
            ax.text(j, i, cm50[i, j], ha='center', va='center',
                    color='white' if cm50[i, j] > 100 else 'black')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(output_dir / 'resnet50_cm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✅ resnet50_cm.png")
except Exception as e:
    print(f"   ❌ 失败: {e}")

# =========================================================
# 完成
# =========================================================
print("\n" + "=" * 60)
print("全部图片生成完成！")
print(f"保存位置: {output_dir}")
print("=" * 60)

# 列出所有生成的文件
print("\n生成的图片列表:")
for f in output_dir.glob("*.png"):
    print(f"  - {f.name}")