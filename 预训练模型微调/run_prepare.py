# -*- coding: utf-8 -*-
"""
直接运行此脚本生成 YOLO 检测数据集
"""
import sys
import os
from pathlib import Path

# 添加代码路径
sys.path.insert(0, r"C:\wangziming\PycharmProjects\PycharmProject34\Week2_toolkit - S\detection")

import config_week2 as cfg
from week2_1_prepare_detection_dataset import build_from_week1_metadata, split_and_write_dataset

# 强制设置正确路径
cfg.PROJECT_ROOT = Path(r"C:\wangziming\PycharmProjects\PycharmProject34")
cfg.DATA_DIR = cfg.PROJECT_ROOT / "data"
cfg.WEEK1_OUTPUT_DIR = cfg.DATA_DIR / "week1_output"
cfg.WEEK1_METADATA_PATH = cfg.WEEK1_OUTPUT_DIR / "01_faces_raw" / "metadata.csv"
cfg.DETECTION_DATASET_DIR = cfg.DATA_DIR / "week2_output" / "01_detection_dataset"

print(f"metadata路径: {cfg.WEEK1_METADATA_PATH}")
print(f"是否存在: {cfg.WEEK1_METADATA_PATH.exists()}")

if not cfg.WEEK1_METADATA_PATH.exists():
    raise FileNotFoundError(f"找不到: {cfg.WEEK1_METADATA_PATH}")

# 生成数据集
output_dir = cfg.DETECTION_DATASET_DIR
records = build_from_week1_metadata(cfg.WEEK1_METADATA_PATH, output_dir, min_size=24, max_items=0)
print(f"生成了 {len(records)} 条记录")

# 划分数据集
stats = split_and_write_dataset(output_dir, records, train_ratio=0.7, val_ratio=0.2, seed=2026)
print(f"train: {stats['num_train']}, val: {stats['num_val']}, test: {stats['num_test']}")
print(f"输出目录: {output_dir}")