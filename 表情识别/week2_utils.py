# -*- coding: utf-8 -*-
"""
文件编号：utils
所属周次：Week 2
实训步骤：公共工具
功能作用：提供配置加载、随机种子、图像路径解析、数据集读写、指标计算等公共函数。
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def load_config():
    cfg_path = Path(__file__).with_name("config_week2.py")
    spec = importlib.util.spec_from_file_location("config_week2", cfg_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载配置文件: {cfg_path}")
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


cfg = load_config()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def mark(ok: bool) -> str:
    return "[OK]" if ok else "[缺失]"


def safe_mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def remove_if_exists(path: Path) -> None:
    if path.exists():
        if path.is_dir():
            shutil.rmtree(str(path))
        else:
            path.unlink()


def safe_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    final = dst
    if final.exists():
        final = dst.parent / f"{dst.stem}_{abs(hash(str(src))) % 100000}{dst.suffix}"
    shutil.copy2(str(src), str(final))
    return final


def normalize_class_name(name: str) -> Optional[str]:
    key = str(name).strip().lower().replace(" ", "_")
    return cfg.FOLDER_NAME_TO_CLASS.get(key)


def label_to_id(raw_label: str) -> Optional[int]:
    s = str(raw_label).strip()
    if not s:
        return None
    cls = normalize_class_name(s)
    if cls is not None:
        return cfg.CLASS_TO_ID[cls]
    try:
        value = int(float(s))
    except Exception:
        return None

    if cfg.RAFDB_LABEL_MODE == "zero_based":
        return value if 0 <= value <= 6 else None
    if cfg.RAFDB_LABEL_MODE == "one_based":
        return value - 1 if 1 <= value <= 7 else None

    # auto：优先按 0~6；若出现 7 则按 1~7。单行无法判断时两种都兼容。
    if 0 <= value <= 6:
        return value
    if 1 <= value <= 7:
        return value - 1
    return None


def id_to_class(label_id: int) -> str:
    return cfg.ID_TO_CLASS[int(label_id)]


def build_filename_index(root: Path) -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = defaultdict(list)
    for img in cfg.list_images(root):
        index[img.name].append(img)
        index[img.stem].append(img)
    return index


def resolve_image_path(token: str, txt_path: Path, dataset_root: Path, filename_index: Optional[Dict[str, List[Path]]] = None) -> Optional[Path]:
    token = str(token).strip().strip('"').strip("'")
    if not token:
        return None
    p = Path(token)
    candidates: List[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.extend([
            txt_path.parent / p,
            dataset_root / p,
            dataset_root / "Training" / p,
            dataset_root / "PublicTest" / p,
            dataset_root / "PubTest" / p,
            dataset_root / "Image" / p,
            dataset_root / "Image" / "aligned" / p,
            dataset_root / "Image" / "original" / p,
        ])
        # RAF-DB 常见：train_00001.jpg -> train_00001_aligned.jpg
        if p.suffix.lower() in cfg.IMAGE_SUFFIXES and not p.stem.endswith("_aligned"):
            aligned_name = f"{p.stem}_aligned{p.suffix}"
            candidates.extend([
                dataset_root / aligned_name,
                dataset_root / "Image" / "aligned" / aligned_name,
                dataset_root / "Training" / aligned_name,
            ])

    for c in candidates:
        if c.exists() and c.is_file():
            return c.resolve()

    if filename_index is not None:
        keys = [p.name, p.stem]
        if p.suffix.lower() in cfg.IMAGE_SUFFIXES and not p.stem.endswith("_aligned"):
            keys.append(f"{p.stem}_aligned{p.suffix}")
            keys.append(f"{p.stem}_aligned")
        for k in keys:
            hits = filename_index.get(k)
            if hits:
                return hits[0].resolve()
    return None


def parse_label_text_file(txt_path: Path, dataset_root: Path, filename_index: Optional[Dict[str, List[Path]]] = None) -> List[Tuple[Path, int]]:
    rows: List[Tuple[Path, int]] = []
    if not txt_path.exists():
        return rows

    parsed: List[Tuple[str, str]] = []
    numeric_labels: List[int] = []
    with txt_path.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # 支持空格、逗号、制表符；常见格式：image.jpg 3 或 image.jpg,3
            line_norm = line.replace(",", " ").replace("\t", " ")
            parts = [x for x in line_norm.split(" ") if x]
            if len(parts) < 2:
                continue
            img_token = parts[0]
            label_token = parts[-1]
            parsed.append((img_token, label_token))
            try:
                numeric_labels.append(int(float(label_token)))
            except Exception:
                pass

    # RAF-DB 原始标注常用 1~7；课堂整理数据常用 0~6。
    # 这里按“整个文件”的标签范围判断，避免把 one-based 的 1 错映射为 disgust。
    local_mode = cfg.RAFDB_LABEL_MODE
    if local_mode == "auto" and numeric_labels:
        values = set(numeric_labels)
        if 0 in values:
            local_mode = "zero_based"
        elif min(values) >= 1 and max(values) <= 7:
            local_mode = "one_based"

    for img_token, label_token in parsed:
        if local_mode == "one_based":
            try:
                value = int(float(label_token))
                label_id = value - 1 if 1 <= value <= 7 else None
            except Exception:
                label_id = label_to_id(label_token)
        elif local_mode == "zero_based":
            try:
                value = int(float(label_token))
                label_id = value if 0 <= value <= 6 else None
            except Exception:
                label_id = label_to_id(label_token)
        else:
            label_id = label_to_id(label_token)
        if label_id is None:
            continue
        img_path = resolve_image_path(img_token, txt_path, dataset_root, filename_index)
        if img_path is None:
            continue
        rows.append((img_path, label_id))
    return rows


def scan_imagefolder(root: Path) -> List[Tuple[Path, int]]:
    rows: List[Tuple[Path, int]] = []
    if not root.exists():
        return rows
    for class_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        cls = normalize_class_name(class_dir.name)
        if cls is None:
            continue
        label_id = cfg.CLASS_TO_ID[cls]
        for img in cfg.list_images(class_dir):
            rows.append((img.resolve(), label_id))
    return rows


def stratified_split(rows: Sequence[Tuple[Path, int]], val_ratio: float, test_ratio: float, seed: int) -> Dict[str, List[Tuple[Path, int]]]:
    rng = random.Random(seed)
    by_label: Dict[int, List[Tuple[Path, int]]] = defaultdict(list)
    for item in rows:
        by_label[item[1]].append(item)

    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    for label_id, items in by_label.items():
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        if n <= 1:
            splits["train"].extend(items)
        elif n == 2:
            splits["train"].append(items[0])
            splits["val"].append(items[1])
        else:
            n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
            n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1 if n >= 4 else 0
            n_train = n - n_val - n_test
            splits["train"].extend(items[:n_train])
            splits["val"].extend(items[n_train:n_train + n_val])
            splits["test"].extend(items[n_train + n_val:])
    for k in splits:
        rng.shuffle(splits[k])
    return splits


def write_prepared_dataset(splits: Dict[str, List[Tuple[Path, int]]], output_dir: Path, clean: bool = False) -> None:
    if clean and output_dir.exists():
        shutil.rmtree(str(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    for split, rows in splits.items():
        txt_rows: List[Tuple[str, int]] = []
        for src, label_id in rows:
            cls = id_to_class(label_id)
            dst = output_dir / split / cls / src.name
            copied = safe_copy(src, dst)
            rel = copied.relative_to(output_dir).as_posix()
            txt_rows.append((rel, label_id))
        with (output_dir / f"{split}.txt").open("w", encoding="utf-8") as f:
            for rel, label_id in txt_rows:
                f.write(f"{rel} {label_id}\n")

    with (output_dir / "classes.txt").open("w", encoding="utf-8") as f:
        for idx, cls in enumerate(cfg.EMOTION_CLASSES):
            f.write(f"{idx} {cls} {cfg.EMOTION_CN[cls]}\n")

    stats = {split: count_by_label(rows) for split, rows in splits.items()}
    save_json(stats, output_dir / "dataset_stats.json")


def count_by_label(rows: Sequence[Tuple[Path, int]]) -> Dict[str, int]:
    c = Counter([label for _, label in rows])
    return {id_to_class(i): int(c.get(i, 0)) for i in range(len(cfg.EMOTION_CLASSES))}


def read_split_txt(prepared_dir: Path, split: str) -> List[Tuple[Path, int]]:
    txt = prepared_dir / f"{split}.txt"
    rows: List[Tuple[Path, int]] = []
    if not txt.exists():
        # 回退为 ImageFolder
        return scan_imagefolder(prepared_dir / split)
    with txt.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            path_token = parts[0]
            label_token = parts[-1]
            label_id = label_to_id(label_token)
            if label_id is None:
                continue
            img_path = prepared_dir / path_token
            if img_path.exists():
                rows.append((img_path.resolve(), label_id))
    return rows


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def append_history_csv(path: Path, row: Dict[str, Any], header: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    fieldnames = header or list(row.keys())
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_rows_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        for row in rows:
            for k in row.keys():
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def compute_class_weights(rows: Sequence[Tuple[Path, int]], num_classes: int) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.float32)
    for _, label in rows:
        counts[int(label)] += 1
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return weights.astype(np.float32)


def now_run_name(prefix: str) -> str:
    from datetime import datetime
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def find_latest_checkpoint(root: Path, keyword: str = "best.pt") -> Optional[Path]:
    if not root.exists():
        return None
    hits = sorted(root.rglob(keyword), key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0] if hits else None
