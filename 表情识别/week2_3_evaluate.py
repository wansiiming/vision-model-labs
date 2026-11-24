# -*- coding: utf-8 -*-
"""
文件编号：3
所属周次：Week 2
实训步骤：模型评估
功能作用：加载 best.pt，在 val/test 数据集上生成准确率、宏平均 F1、混淆矩阵和错误样本清单。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import week2_train_lib as train_lib
import week2_utils as utils

cfg = utils.cfg


def confusion_matrix_np(y_true: List[int], y_pred: List[int], num_classes: int) -> np.ndarray:
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        mat[int(t), int(p)] += 1
    return mat


def save_confusion_matrix(mat: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mat)
    ax.set_xticks(np.arange(len(cfg.EMOTION_CLASSES)))
    ax.set_yticks(np.arange(len(cfg.EMOTION_CLASSES)))
    ax.set_xticklabels(cfg.EMOTION_CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(cfg.EMOTION_CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def classification_rows(mat: np.ndarray):
    rows = []
    for i, cls in enumerate(cfg.EMOTION_CLASSES):
        tp = mat[i, i]
        fp = mat[:, i].sum() - tp
        fn = mat[i, :].sum() - tp
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        rows.append({
            "class_id": i,
            "class_name": cls,
            "class_cn": cfg.EMOTION_CN[cls],
            "support": int(mat[i, :].sum()),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        })
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2-3 模型评估")
    parser.add_argument("--checkpoint", default=None, help="模型 checkpoint；默认自动寻找最新 RAF-DB best.pt")
    parser.add_argument("--data", default=str(cfg.PREPARED_RAFDB_DIR), help="数据集目录")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="评估划分")
    parser.add_argument("--output", default=str(cfg.EVAL_OUTPUT_DIR), help="评估输出目录")
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE, help="batch size")
    parser.add_argument("--num-workers", type=int, default=cfg.NUM_WORKERS, help="num_workers")
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    args = parser.parse_args(argv)

    cfg.ensure_week2_dirs()
    checkpoint = Path(args.checkpoint) if args.checkpoint else utils.find_latest_checkpoint(cfg.RAFDB_TRAIN_DIR, "best.pt")
    if checkpoint is None or not checkpoint.exists():
        raise FileNotFoundError("未找到 checkpoint，请先运行 week2_2_train_rafdb.py，或使用 --checkpoint 指定 best.pt")

    device = train_lib.choose_device(args.device)
    model, ckpt, model_name, image_size = train_lib.load_checkpoint_model(checkpoint, device)
    rows = utils.read_split_txt(Path(args.data), args.split)
    if not rows:
        raise RuntimeError(f"未找到 {args.split} 数据: {args.data}")

    ds = train_lib.EmotionImageDataset(rows, transform=train_lib.get_transforms(image_size, "val"))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    criterion = nn.CrossEntropyLoss()
    metrics = train_lib.evaluate_model(model, loader, criterion, device)

    out_dir = Path(args.output) / f"{args.split}_{checkpoint.parent.parent.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    mat = confusion_matrix_np(metrics["y_true"], metrics["y_pred"], len(cfg.EMOTION_CLASSES))
    save_confusion_matrix(mat, out_dir / "confusion_matrix.png")
    utils.save_json({
        "checkpoint": str(checkpoint),
        "model_name": model_name,
        "split": args.split,
        "loss": metrics["loss"],
        "accuracy": metrics["acc"],
        "macro_f1": metrics["macro_f1"],
        "num_samples": len(rows),
    }, out_dir / "metrics.json")
    utils.save_rows_csv(out_dir / "classification_report.csv", classification_rows(mat))

    wrong_rows = []
    for path, t, p, prob in zip(metrics["paths"], metrics["y_true"], metrics["y_pred"], metrics["probs"]):
        if int(t) != int(p):
            wrong_rows.append({
                "image_path": path,
                "true_id": int(t),
                "true_class": cfg.ID_TO_CLASS[int(t)],
                "pred_id": int(p),
                "pred_class": cfg.ID_TO_CLASS[int(p)],
                "pred_prob": float(max(prob)),
            })
    utils.save_rows_csv(out_dir / "incorrect_samples.csv", wrong_rows)

    print("\n[完成] 模型评估结束")
    print(f"  checkpoint : {checkpoint}")
    print(f"  split      : {args.split}")
    print(f"  samples    : {len(rows)}")
    print(f"  accuracy   : {metrics['acc']:.4f}")
    print(f"  macro_f1   : {metrics['macro_f1']:.4f}")
    print(f"  输出目录   : {out_dir}")


if __name__ == "__main__":
    main()
