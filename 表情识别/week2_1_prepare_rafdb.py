# -*- coding: utf-8 -*-
"""
文件编号：1
所属周次：Week 2
实训步骤：RAF-DB 数据准备
功能作用：将项目中的 RAF-DB 转换为统一 ImageFolder + train/val/test.txt 结构，供训练脚本直接读取。

兼容常见目录：
1. RAF-DB/Training/train.txt 与 RAF-DB/Training/validation.txt
2. RAF-DB/train.txt、validation.txt、test.txt
3. RAF-DB/PublicTest/0-6 或 RAF-DB/PubTest/0-6
4. RAF-DB/Image/aligned + 标注 txt
5. 已整理好的 ImageFolder 结构
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import week2_utils as utils

cfg = utils.cfg


def find_text_file(root: Path, names: List[str]) -> List[Path]:
    hits: List[Path] = []
    for name in names:
        hits.extend(sorted(root.rglob(name)))
    # 去重保序
    unique: List[Path] = []
    seen = set()
    for p in hits:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def collect_from_texts(root: Path) -> Dict[str, List[Tuple[Path, int]]]:
    print("[索引] 正在建立图片文件名索引，首次运行可能需要几十秒...")
    filename_index = utils.build_filename_index(root)

    train_names = ["train.txt", "training.txt", "train_labels.txt", "list_train_label.txt"]
    val_names = ["validation.txt", "val.txt", "valid.txt", "list_val_label.txt"]
    test_names = ["test.txt", "PublicTest.txt", "pubtest.txt", "list_test_label.txt"]
    all_label_names = ["list_patition_label.txt", "list_partition_label.txt", "labels.txt", "label.txt"]

    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    for p in find_text_file(root, train_names):
        rows = utils.parse_label_text_file(p, root, filename_index)
        if rows:
            print(f"[读取] train <- {p}：{len(rows)} 条")
            splits["train"].extend(rows)

    for p in find_text_file(root, val_names):
        rows = utils.parse_label_text_file(p, root, filename_index)
        if rows:
            print(f"[读取] val   <- {p}：{len(rows)} 条")
            splits["val"].extend(rows)

    for p in find_text_file(root, test_names):
        rows = utils.parse_label_text_file(p, root, filename_index)
        if rows:
            print(f"[读取] test  <- {p}：{len(rows)} 条")
            splits["test"].extend(rows)

    # RAF-DB 原始 list_patition_label.txt 中可通过文件名前缀区分 train/test。
    if not splits["train"]:
        for p in find_text_file(root, all_label_names):
            rows = utils.parse_label_text_file(p, root, filename_index)
            if not rows:
                continue
            train_rows = [(img, y) for img, y in rows if img.name.lower().startswith("train")]
            test_rows = [(img, y) for img, y in rows if img.name.lower().startswith("test")]
            other_rows = [(img, y) for img, y in rows if not img.name.lower().startswith(("train", "test"))]
            if train_rows or test_rows:
                print(f"[读取] RAF-DB 原始标注 <- {p}：train={len(train_rows)}, test={len(test_rows)}")
                splits["train"].extend(train_rows)
                splits["test"].extend(test_rows)
            elif other_rows:
                print(f"[读取] 通用标注 <- {p}：{len(other_rows)} 条，将后续自动划分")
                splits["train"].extend(other_rows)
    return splits


def collect_from_imagefolder(root: Path) -> Dict[str, List[Tuple[Path, int]]]:
    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    candidates = {
        "train": [root / "train", root / "Training", root / "Train"],
        "val": [root / "val", root / "validation", root / "Validation", root / "valid"],
        "test": [root / "test", root / "PublicTest", root / "PubTest", root / "Test"],
    }
    for split, dirs in candidates.items():
        for d in dirs:
            rows = utils.scan_imagefolder(d)
            if rows:
                print(f"[读取] {split:<5} ImageFolder <- {d}：{len(rows)} 张")
                splits[split].extend(rows)
    return splits


def deduplicate(rows: List[Tuple[Path, int]]) -> List[Tuple[Path, int]]:
    seen = set()
    out: List[Tuple[Path, int]] = []
    for img, y in rows:
        key = (str(img.resolve()), int(y))
        if key not in seen:
            seen.add(key)
            out.append((img, y))
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2-1 准备 RAF-DB 表情识别训练数据")
    parser.add_argument("--raf-root", default=str(cfg.RAF_DB_DIR), help="RAF-DB 根目录")
    parser.add_argument("--output", default=str(cfg.PREPARED_RAFDB_DIR), help="统一数据集输出目录")
    parser.add_argument("--clean", action="store_true", help="构建前清空输出目录")
    parser.add_argument("--val-ratio", type=float, default=cfg.VAL_RATIO_WHEN_NEEDED, help="没有验证集时，从训练集划分的比例")
    parser.add_argument("--test-ratio", type=float, default=cfg.TEST_RATIO_WHEN_NEEDED, help="没有测试集时，从训练集划分的比例")
    parser.add_argument("--seed", type=int, default=cfg.RANDOM_SEED, help="随机种子")
    args = parser.parse_args(argv)

    cfg.ensure_week2_dirs()
    root = Path(args.raf_root)
    output = Path(args.output)
    if not root.exists():
        raise FileNotFoundError(f"未找到 RAF-DB 目录: {root}")

    print(f"[开始] RAF-DB 数据准备: {root}")
    text_splits = collect_from_texts(root)
    folder_splits = collect_from_imagefolder(root)

    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    for split in splits:
        splits[split].extend(text_splits.get(split, []))
        splits[split].extend(folder_splits.get(split, []))
        splits[split] = deduplicate(splits[split])

    # 如果只找到训练集，则自动分层划分 train/val/test。
    if splits["train"] and not splits["val"] and not splits["test"]:
        print("[提示] 仅发现训练集，将自动分层划分 train/val/test。")
        splits = utils.stratified_split(splits["train"], args.val_ratio, args.test_ratio, args.seed)
    elif splits["train"] and not splits["val"]:
        print("[提示] 未发现验证集，将从训练集中划分验证集。")
        tmp = utils.stratified_split(splits["train"], args.val_ratio, 0.0, args.seed)
        splits["train"] = tmp["train"]
        splits["val"] = tmp["val"]
    elif not splits["train"]:
        # 最后兜底：根目录本身是否就是七类文件夹。
        rows = utils.scan_imagefolder(root)
        if rows:
            print("[读取] 根目录被识别为 ImageFolder，将自动分层划分。")
            splits = utils.stratified_split(rows, args.val_ratio, args.test_ratio, args.seed)

    if not splits["train"]:
        raise RuntimeError("未能识别 RAF-DB 训练数据。请检查 train.txt 格式或目录是否为 0-6/英文类别文件夹。")

    utils.write_prepared_dataset(splits, output, clean=args.clean)

    print("\n[完成] RAF-DB 已转换为统一训练目录")
    for split in ["train", "val", "test"]:
        print(f"  {split:<5}: {len(splits[split])} 张  {utils.count_by_label(splits[split])}")
    print(f"  输出目录: {output}")
    print("  下一步: python week2_2_train_rafdb.py --epochs 5")


if __name__ == "__main__":
    main()
