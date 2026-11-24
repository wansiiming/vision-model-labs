# -*- coding: utf-8 -*-
"""
文件编号：6
所属周次：Week 2
实训步骤：迁移学习微调
功能作用：加载 RAF-DB 基础模型，在学生自采表情数据上进行小学习率微调。

推荐流程：
1. python week2_5_prepare_student_dataset.py --input ..\\data\\week1_output\\05_dataset --clean
2. python week2_6_finetune_student.py --epochs 10 --freeze-epochs 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

import week2_train_lib as train_lib
import week2_utils as utils
from models.emotion_models import create_model, freeze_backbone, load_state_dict_safely, unfreeze_all

cfg = utils.cfg


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2-6 学生自采数据迁移学习微调")
    parser.add_argument("--data", default=str(cfg.STUDENT_PREPARED_DIR), help="学生数据准备目录")
    parser.add_argument("--base-checkpoint", default=None, help="RAF-DB best.pt；默认自动寻找最新 best.pt")
    parser.add_argument("--output", default=str(cfg.STUDENT_FINETUNE_DIR), help="微调输出根目录")
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS_FINETUNE, help="微调轮数")
    parser.add_argument("--freeze-epochs", type=int, default=3, help="前几轮冻结骨干，仅训练分类头")
    parser.add_argument("--batch-size", type=int, default=16, help="小数据集建议 8 或 16")
    parser.add_argument("--lr", type=float, default=cfg.FINETUNE_LR, help="微调学习率")
    parser.add_argument("--weight-decay", type=float, default=cfg.WEIGHT_DECAY, help="权重衰减")
    parser.add_argument("--num-workers", type=int, default=cfg.NUM_WORKERS, help="num_workers")
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--seed", type=int, default=cfg.RANDOM_SEED, help="随机种子")
    parser.add_argument("--no-amp", action="store_true", help="禁用混合精度")
    parser.add_argument("--strong-aug", action="store_true", help="学生小数据集建议开启增强")
    parser.add_argument("--run-name", default=None, help="运行名称")
    args = parser.parse_args(argv)

    cfg.ensure_week2_dirs()
    utils.set_random_seed(args.seed)
    device = train_lib.choose_device(args.device)
    base_ckpt = Path(args.base_checkpoint) if args.base_checkpoint else utils.find_latest_checkpoint(cfg.RAFDB_TRAIN_DIR, "best.pt")
    if base_ckpt is None or not base_ckpt.exists():
        raise FileNotFoundError("未找到 RAF-DB best.pt，请先训练基础模型，或用 --base-checkpoint 指定。")

    base = torch.load(str(base_ckpt), map_location=device)
    model_name = base.get("model_name") or base.get("args", {}).get("model", cfg.DEFAULT_MODEL_NAME)
    image_size = int(base.get("image_size") or base.get("args", {}).get("image_size", cfg.IMAGE_SIZE))
    model = create_model(model_name=model_name, num_classes=len(cfg.EMOTION_CLASSES), pretrained=False)
    load_state_dict_safely(model, base.get("model_state", base))
    model.to(device)

    run_name = args.run_name or utils.now_run_name("student_finetune")
    run_dir = Path(args.output) / "runs" / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_dir / "history.csv"

    print("\n[Week2-6] 学生自采数据迁移学习微调")
    print(f"  base_checkpoint: {base_ckpt}")
    print(f"  data           : {args.data}")
    print(f"  run_dir        : {run_dir}")
    print(f"  model          : {model_name}")
    print(f"  image_size     : {image_size}")
    print(f"  device         : {device}")

    train_loader, val_loader, _test_loader, train_rows, val_rows, _test_rows = train_lib.build_loaders(
        Path(args.data), args.batch_size, image_size, args.num_workers, strong_aug=args.strong_aug
    )
    print(f"  train: {len(train_rows)} 张 {utils.count_by_label(train_rows)}")
    print(f"  val  : {len(val_rows)} 张 {utils.count_by_label(val_rows)}")

    weights = utils.compute_class_weights(train_rows, len(cfg.EMOTION_CLASSES))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device))

    if args.freeze_epochs > 0:
        freeze_backbone(model, model_name)
        print(f"  [阶段1] 前 {args.freeze_epochs} 轮冻结骨干，只训练分类头。")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler() if (cfg.USE_AMP and not args.no_amp and device.type == "cuda") else None
    train_lib.write_history_header(history_path)

    best_f1 = -1.0
    best_epoch = 0
    args_dict = vars(args).copy()
    args_dict["model"] = model_name
    args_dict["image_size"] = image_size

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            print("  [阶段2] 解冻全部参数，进行小学习率整体微调。")
            unfreeze_all(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.5, weight_decay=args.weight_decay)

        lr_now = optimizer.param_groups[0]["lr"]
        print("\n" + "=" * 80)
        print(f"Finetune Epoch {epoch}/{args.epochs}  lr={lr_now:.6f}")
        print("=" * 80)
        train_metrics = train_lib.train_one_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler)
        val_metrics = train_lib.evaluate_model(model, val_loader, criterion, device)

        utils.append_history_csv(history_path, {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_macro_f1": val_metrics["macro_f1"],
        }, header=["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"])

        print(f"  train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f}")
        print(f"  val_loss  ={val_metrics['loss']:.4f} val_acc  ={val_metrics['acc']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}")
        train_lib.save_checkpoint(ckpt_dir / "last.pt", model, optimizer, epoch, args_dict, val_metrics)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            train_lib.save_checkpoint(ckpt_dir / "best.pt", model, optimizer, epoch, args_dict, val_metrics)
            print(f"  [保存] student best.pt 更新：epoch={best_epoch}, macro_f1={best_f1:.4f}")

    utils.save_json({
        "base_checkpoint": str(base_ckpt),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_checkpoint": str(ckpt_dir / "best.pt"),
    }, run_dir / "summary.json")

    print("\n[完成] 学生数据迁移微调结束")
    print(f"  best.pt    : {ckpt_dir / 'best.pt'}")
    print(f"  history.csv: {history_path}")


if __name__ == "__main__":
    main()
