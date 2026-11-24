# -*- coding: utf-8 -*-
"""
文件编号：0
所属周次：Week 2
实训步骤：训练环境检查
功能作用：检查 PyTorch、TorchVision、CUDA、RAF-DB 目录、Week1 数据集衔接目录与 Week2 输出目录。
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Optional, Tuple

import week2_utils as utils

cfg = utils.cfg


def check_import(package: str, import_name: Optional[str] = None) -> Tuple[bool, str]:
    name = import_name or package
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "已安装，未提供版本号")
        return True, str(version)
    except Exception as exc:
        return False, str(exc)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2-0 训练环境检查")
    parser.add_argument("--show-config", action="store_true", help="显示 Week2 配置摘要")
    args = parser.parse_args(argv)

    cfg.ensure_week2_dirs()
    if args.show_config:
        cfg.print_config_summary()

    print("\n[1] Python 关键依赖")
    packages = [
        ("numpy", "numpy"),
        ("Pillow", "PIL"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("tqdm", "tqdm"),
        ("matplotlib", "matplotlib"),
        ("scikit-learn", "sklearn"),
    ]
    for package, import_name in packages:
        ok, info = check_import(package, import_name)
        print(f"  {utils.mark(ok):<8} {package:<16} {info}")

    print("\n[2] CUDA / 设备")
    ok_torch, _ = check_import("torch", "torch")
    if ok_torch:
        import torch
        print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA 设备数量: {torch.cuda.device_count()}")
            print(f"  当前设备: {torch.cuda.get_device_name(0)}")
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024 / 1024
            print(f"  显存容量: {total_mem:.1f} GB")
            print("  建议：RTX 2060 6GB 可先使用 --batch-size 32；显存不足时改为 16。")
        else:
            print("  当前将使用 CPU。课堂演示建议使用 --epochs 2 --batch-size 16 做流程演示。")

    print("\n[3] 项目路径")
    paths = [
        ("项目根目录", cfg.PROJECT_ROOT),
        ("RAF-DB", cfg.RAF_DB_DIR),
        ("data", cfg.DATA_DIR),
        ("Week1 数据集", cfg.WEEK1_DATASET_DIR),
        ("Week2 输出", cfg.WEEK2_OUTPUT_DIR),
    ]
    for name, path in paths:
        print(f"  {utils.mark(Path(path).exists()):<8} {name:<12} {path}")

    print("\n[4] RAF-DB 可识别信息")
    if cfg.RAF_DB_DIR.exists():
        txts = cfg.list_texts(cfg.RAF_DB_DIR)
        imgs = cfg.list_images(cfg.RAF_DB_DIR)
        print(f"  文本标注文件数量: {len(txts)}")
        for t in txts[:10]:
            print(f"    - {t.relative_to(cfg.RAF_DB_DIR)}")
        if len(txts) > 10:
            print("    ...")
        print(f"  图片数量: {len(imgs)}")
        for p in imgs[:5]:
            print(f"    - {p.relative_to(cfg.RAF_DB_DIR)}")
    else:
        print("  未发现 RAF-DB 目录，请确认 vision-prac/RAF-DB 已放入项目。")

    print("\n[5] Week2 推荐首跑命令")
    print(r"  python week2_1_prepare_rafdb.py --clean")
    print(r"  python week2_2_train_rafdb.py --epochs 5 --batch-size 32")
    print(r"  python week2_3_evaluate.py --split test")


if __name__ == "__main__":
    main()
