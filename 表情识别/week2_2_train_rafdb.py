# -*- coding: utf-8 -*-
"""
文件编号：2
所属周次：Week 2
实训步骤：RAF-DB 基础模型训练
功能作用：在 RAF-DB 上训练 7 类表情识别基础模型，保存 best.pt、last.pt、history.csv。

推荐首跑：
python week2_2_train_rafdb.py --epochs 5 --batch-size 32
正式训练：
python week2_2_train_rafdb.py --epochs 20 --batch-size 32 --strong-aug
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

import week2_train_lib as train_lib
import week2_utils as utils
from models.emotion_models import create_model

cfg = utils.cfg


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2-2 RAF-DB 表情识别基础模型训练")
    parser.add_argument("--data", default=str(cfg.PREPARED_RAFDB_DIR), help="week2_1_prepare_rafdb.py 输出目录")
    parser.add_argument("--output", default=str(cfg.RAFDB_TRAIN_DIR), help="训练输出根目录")
    parser.add_argument("--model", default=cfg.DEFAULT_MODEL_NAME, choices=["emotion_cnn", "resnet18", "mobilenet_v2"], help="模型结构")
    parser.add_argument("--pretrained", action="store_true", help="使用 torchvision 本地缓存预训练权重；不建议课堂首跑联网下载")
    parser.add_argument("--image-size", type=int, default=cfg.IMAGE_SIZE, help="输入图像尺寸")
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS_RAFDB, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE, help="batch size")
    parser.add_argument("--lr", type=float, default=cfg.LEARNING_RATE, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=cfg.WEIGHT_DECAY, help="权重衰减")
    parser.add_argument("--num-workers", type=int, default=cfg.NUM_WORKERS, help="Windows 课堂环境建议 0")
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--seed", type=int, default=cfg.RANDOM_SEED, help="随机种子")
    parser.add_argument("--strong-aug", action="store_true", help="启用更强的数据增强")
    parser.add_argument("--no-class-weight", action="store_true", help="不使用类别权重")
    parser.add_argument("--no-amp", action="store_true", help="禁用混合精度")
    parser.add_argument("--patience", type=int, default=cfg.EARLY_STOP_PATIENCE, help="早停耐心轮数")
    parser.add_argument("--run-name", default=None, help="运行名称，默认自动生成")
    args = parser.parse_args(argv)

    cfg.ensure_week2_dirs()
    utils.set_random_seed(args.seed)
    device = train_lib.choose_device(args.device)
    run_name = args.run_name or utils.now_run_name("rafdb")
    run_dir = Path(args.output) / "runs" / run_name
    ckpt_dir = run_dir / "checkpoints"
    history_path = run_dir / "history.csv"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("\n[Week2-2] RAF-DB 基础模型训练")
    print(f"  data      : {args.data}")
    print(f"  run_dir   : {run_dir}")
    print(f"  model     : {args.model}")
    print(f"  image_size: {args.image_size}")
    print(f"  device    : {device}")

    train_loader, val_loader, _test_loader, train_rows, val_rows, _test_rows = train_lib.build_loaders(
        Path(args.data), args.batch_size, args.image_size, args.num_workers, strong_aug=args.strong_aug
    )
    print(f"  train: {len(train_rows)} 张 {utils.count_by_label(train_rows)}")
    print(f"  val  : {len(val_rows)} 张 {utils.count_by_label(val_rows)}")

    model = create_model(model_name=args.model, num_classes=len(cfg.EMOTION_CLASSES), pretrained=args.pretrained)
    model.to(device)

    if cfg.USE_CLASS_WEIGHT and not args.no_class_weight:
        weights = utils.compute_class_weights(train_rows, len(cfg.EMOTION_CLASSES))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device))
        print(f"  class_weight: {weights.round(3).tolist()}")
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.cuda.amp.GradScaler() if (cfg.USE_AMP and not args.no_amp and device.type == "cuda") else None

    train_lib.write_history_header(history_path)
    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0

    args_dict = vars(args).copy()
    for epoch in range(1, args.epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{args.epochs}  lr={lr_now:.6f}")
        print("=" * 80)

        train_metrics = train_lib.train_one_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler)
        val_metrics = train_lib.evaluate_model(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        utils.append_history_csv(history_path, row, header=["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"])

        print(f"  train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f}")
        print(f"  val_loss  ={val_metrics['loss']:.4f} val_acc  ={val_metrics['acc']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}")

        train_lib.save_checkpoint(ckpt_dir / "last.pt", model, optimizer, epoch, args_dict, val_metrics)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            no_improve = 0
            train_lib.save_checkpoint(ckpt_dir / "best.pt", model, optimizer, epoch, args_dict, val_metrics)
            print(f"  [保存] best.pt 更新：epoch={best_epoch}, macro_f1={best_f1:.4f}")
        else:
            no_improve += 1
            print(f"  [早停计数] {no_improve}/{args.patience}")
            if args.patience > 0 and no_improve >= args.patience:
                print("  [早停] 验证集 macro_f1 长时间未提升，提前结束训练。")
                break

    utils.save_json({
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "run_dir": str(run_dir),
        "best_checkpoint": str(ckpt_dir / "best.pt"),
        "last_checkpoint": str(ckpt_dir / "last.pt"),
    }, run_dir / "summary.json")

    print("\n[完成] RAF-DB 基础模型训练结束")
    print(f"  best_epoch : {best_epoch}")
    print(f"  best_f1    : {best_f1:.4f}")
    print(f"  best.pt    : {ckpt_dir / 'best.pt'}")
    print(f"  history.csv: {history_path}")
    print("  下一步: python week2_3_evaluate.py --checkpoint 上面的best.pt --split test")


if __name__ == "__main__":
    main()
