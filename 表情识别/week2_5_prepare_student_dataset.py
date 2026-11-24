# -*- coding: utf-8 -*-
"""
文件编号：5
所属周次：Week 2
实训步骤：学生自采数据准备
功能作用：将 Week1 标注输出或学生手工整理的表情图片转换为统一 train/val/test 结构，用于迁移学习微调。

默认输入：data/week1_output/05_dataset
也可输入学生自采目录，例如：data/第一组_表情数据，其中子目录可为 0-6、英文类别或中文类别。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import week2_utils as utils

cfg = utils.cfg


def collect_from_week1_dataset(root: Path) -> Dict[str, List[Tuple[Path, int]]]:
    splits = {"train": [], "val": [], "test": []}
    for split in splits:
        rows = utils.read_split_txt(root, split)
        if rows:
            print(f"[读取] Week1 {split:<5}: {len(rows)} 张")
            splits[split].extend(rows)
    return splits


def collect_from_labels_csv(root: Path) -> List[Tuple[Path, int]]:
    csv_path = root / "labels.csv"
    rows: List[Tuple[Path, int]] = []
    if not csv_path.exists():
        return rows
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_token = row.get("image_path", "") or row.get("path", "") or row.get("file", "")
            label_token = row.get("label", "") or row.get("class", "") or row.get("emotion", "")
            label_id = utils.label_to_id(label_token)
            if label_id is None:
                continue
            img = Path(img_token)
            if not img.is_absolute():
                img = root / img
            if img.exists():
                rows.append((img.resolve(), label_id))
    if rows:
        print(f"[读取] labels.csv: {len(rows)} 张")
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2-5 学生自采数据准备")
    parser.add_argument("--input", default=str(cfg.WEEK1_DATASET_DIR), help="输入目录：Week1 数据集或学生整理好的类别文件夹")
    parser.add_argument("--output", default=str(cfg.STUDENT_PREPARED_DIR), help="输出目录")
    parser.add_argument("--clean", action="store_true", help="构建前清空输出目录")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="自动划分验证集比例")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="自动划分测试集比例")
    parser.add_argument("--seed", type=int, default=cfg.RANDOM_SEED, help="随机种子")
    args = parser.parse_args(argv)

    cfg.ensure_week2_dirs()
    root = Path(args.input)
    if not root.exists():
        raise FileNotFoundError(f"未找到学生数据目录: {root}")

    print(f"[开始] 学生数据准备: {root}")
    splits = collect_from_week1_dataset(root)
    total_split = sum(len(v) for v in splits.values())

    if total_split == 0:
        rows = collect_from_labels_csv(root)
        if not rows:
            rows = utils.scan_imagefolder(root)
            if rows:
                print(f"[读取] ImageFolder: {len(rows)} 张")
        if not rows:
            raise RuntimeError("未能识别学生数据。请使用 0-6/英文/中文类别文件夹，或提供 labels.csv。")
        splits = utils.stratified_split(rows, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed)

    utils.write_prepared_dataset(splits, Path(args.output), clean=args.clean)

    print("\n[完成] 学生自采数据已准备完成")
    for split in ["train", "val", "test"]:
        print(f"  {split:<5}: {len(splits[split])} 张  {utils.count_by_label(splits[split])}")
    print(f"  输出目录: {args.output}")
    print("  下一步: python week2_6_finetune_student.py --base-checkpoint <RAF-DB best.pt>")


if __name__ == "__main__":
    main()
