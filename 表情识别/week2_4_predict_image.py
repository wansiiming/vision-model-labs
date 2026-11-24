# -*- coding: utf-8 -*-
"""
文件编号：4
所属周次：Week 2
实训步骤：单图 / 文件夹预测
功能作用：加载训练好的表情识别模型，对单张图片或整目录图片进行预测，输出 CSV。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
from PIL import Image

import week2_train_lib as train_lib
import week2_utils as utils

cfg = utils.cfg


def predict_one(model, image_path: Path, transform, device: torch.device, topk: int = 3):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    order = probs.argsort()[::-1][:topk]
    return [(int(i), cfg.ID_TO_CLASS[int(i)], cfg.EMOTION_CN[cfg.ID_TO_CLASS[int(i)]], float(probs[int(i)])) for i in order]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2-4 表情识别预测")
    parser.add_argument("--checkpoint", default=None, help="模型 checkpoint；默认自动寻找最新 best.pt")
    parser.add_argument("--input", required=True, help="输入图片或图片目录")
    parser.add_argument("--output", default=str(cfg.PREDICT_OUTPUT_DIR), help="预测结果输出目录")
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--topk", type=int, default=3, help="输出 Top-K")
    args = parser.parse_args(argv)

    cfg.ensure_week2_dirs()
    checkpoint = Path(args.checkpoint) if args.checkpoint else utils.find_latest_checkpoint(cfg.RAFDB_TRAIN_DIR, "best.pt")
    if checkpoint is None or not checkpoint.exists():
        raise FileNotFoundError("未找到 checkpoint，请使用 --checkpoint 指定 best.pt")

    input_path = Path(args.input)
    if input_path.is_file():
        images = [input_path]
    else:
        images = cfg.list_images(input_path)
    if not images:
        raise RuntimeError(f"未找到输入图片: {input_path}")

    device = train_lib.choose_device(args.device)
    model, _ckpt, model_name, image_size = train_lib.load_checkpoint_model(checkpoint, device)
    transform = train_lib.get_transforms(image_size, "val")

    rows: List[dict] = []
    print(f"[预测] checkpoint: {checkpoint}")
    print(f"[预测] 图片数量: {len(images)}")
    for img in images:
        top_items = predict_one(model, img, transform, device, topk=args.topk)
        row = {"image_path": str(img)}
        for rank, (idx, cls, cn, prob) in enumerate(top_items, start=1):
            row[f"top{rank}_id"] = idx
            row[f"top{rank}_class"] = cls
            row[f"top{rank}_cn"] = cn
            row[f"top{rank}_prob"] = prob
        rows.append(row)
        best = top_items[0]
        print(f"  {img.name:<35} -> {best[1]} / {best[2]}  prob={best[3]:.4f}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "predict_results.csv"
    utils.save_rows_csv(out_csv, rows)
    print("\n[完成] 预测结束")
    print(f"  输出 CSV: {out_csv}")


if __name__ == "__main__":
    main()
