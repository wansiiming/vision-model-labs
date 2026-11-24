# -*- coding: utf-8 -*-
"""
文件编号：7
所属周次：Week 2
实训步骤：训练日志可视化
功能作用：读取 history.csv，绘制 loss、accuracy、macro_f1 曲线，便于课堂讲解过拟合、欠拟合和迁移学习效果。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt

import week2_utils as utils

cfg = utils.cfg


def read_history(path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            item: Dict[str, float] = {}
            for k, v in row.items():
                try:
                    item[k] = float(v)
                except Exception:
                    pass
            rows.append(item)
    return rows


def find_history(run_root: Path) -> Optional[Path]:
    hits = sorted(run_root.rglob("history.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0] if hits else None


def plot_metric(rows: List[Dict[str, float]], keys: List[str], title: str, ylabel: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(r.get("epoch", i + 1)) for i, r in enumerate(rows)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for key in keys:
        values = [r.get(key) for r in rows]
        if any(v is not None for v in values):
            ax.plot(epochs, values, marker="o", label=key)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2-7 训练日志可视化")
    parser.add_argument("--history", default=None, help="history.csv 路径；默认自动寻找最新日志")
    parser.add_argument("--run-root", default=str(cfg.WEEK2_OUTPUT_DIR), help="自动查找 history.csv 的根目录")
    parser.add_argument("--output", default=str(cfg.FIGURE_OUTPUT_DIR), help="图片输出目录")
    args = parser.parse_args(argv)

    cfg.ensure_week2_dirs()
    history = Path(args.history) if args.history else find_history(Path(args.run_root))
    if history is None or not history.exists():
        raise FileNotFoundError("未找到 history.csv，请先运行训练脚本或使用 --history 指定。")

    rows = read_history(history)
    if not rows:
        raise RuntimeError(f"history.csv 为空: {history}")

    out_dir = Path(args.output) / history.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_metric(rows, ["train_loss", "val_loss"], "Training / Validation Loss", "Loss", out_dir / "loss_curve.png")
    plot_metric(rows, ["train_acc", "val_acc"], "Training / Validation Accuracy", "Accuracy", out_dir / "accuracy_curve.png")
    plot_metric(rows, ["val_macro_f1"], "Validation Macro-F1", "Macro-F1", out_dir / "macro_f1_curve.png")

    print("\n[完成] 训练日志可视化结束")
    print(f"  history: {history}")
    print(f"  输出目录: {out_dir}")


if __name__ == "__main__":
    main()
