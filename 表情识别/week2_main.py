# -*- coding: utf-8 -*-
"""
文件编号：main
所属周次：Week 2
实训步骤：一键主流程
功能作用：按照 0→1→2→3→4→5→6→7 串联第二周表情识别训练流程。

建议课堂使用：
python week2_main.py --check
python week2_main.py --prepare-rafdb --train-rafdb --epochs 5
python week2_main.py --evaluate --split test
python week2_main.py --prepare-student --finetune --student-input ..\\data\\week1_output\\05_dataset
"""
from __future__ import annotations

import argparse
from pathlib import Path

import week2_utils as utils

cfg = utils.cfg


def run_module(file_name: str, argv=None) -> None:
    module = cfg.load_module(file_name)
    if not hasattr(module, "main"):
        raise AttributeError(f"模块 {file_name} 未提供 main(argv=None) 函数")
    print("\n" + "=" * 80)
    print(f"运行 {file_name}")
    print("=" * 80)
    module.main(argv or [])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Week2 一键流程")
    parser.add_argument("--check", action="store_true", help="环境检查")
    parser.add_argument("--prepare-rafdb", action="store_true", help="准备 RAF-DB")
    parser.add_argument("--train-rafdb", action="store_true", help="训练 RAF-DB 基础模型")
    parser.add_argument("--evaluate", action="store_true", help="评估模型")
    parser.add_argument("--predict", action="store_true", help="图片预测")
    parser.add_argument("--prepare-student", action="store_true", help="准备学生自采数据")
    parser.add_argument("--finetune", action="store_true", help="学生数据微调")
    parser.add_argument("--visualize", action="store_true", help="训练曲线可视化")
    parser.add_argument("--all-rafdb-demo", action="store_true", help="检查、准备 RAF-DB、短轮数训练、评估、可视化")

    parser.add_argument("--raf-root", default=None, help="RAF-DB 根目录")
    parser.add_argument("--epochs", type=int, default=5, help="训练或微调轮数")
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE, help="batch size")
    parser.add_argument("--model", default=cfg.DEFAULT_MODEL_NAME, help="模型名称")
    parser.add_argument("--checkpoint", default=None, help="评估/预测/微调使用的 checkpoint")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="评估划分")
    parser.add_argument("--input", default=None, help="预测图片或图片目录")
    parser.add_argument("--student-input", default=str(cfg.WEEK1_DATASET_DIR), help="学生数据输入目录")
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--clean", action="store_true", help="准备数据时清空输出目录")
    args = parser.parse_args(argv)

    if not any([args.check, args.prepare_rafdb, args.train_rafdb, args.evaluate, args.predict, args.prepare_student, args.finetune, args.visualize, args.all_rafdb_demo]):
        args.check = True

    if args.all_rafdb_demo:
        args.check = args.prepare_rafdb = args.train_rafdb = args.evaluate = args.visualize = True

    if args.check:
        run_module("week2_0_check_env.py", ["--show-config"])

    if args.prepare_rafdb:
        prepare_args = []
        if args.raf_root:
            prepare_args += ["--raf-root", args.raf_root]
        if args.clean:
            prepare_args.append("--clean")
        run_module("week2_1_prepare_rafdb.py", prepare_args)

    if args.train_rafdb:
        train_args = [
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--model", args.model,
            "--device", args.device,
        ]
        run_module("week2_2_train_rafdb.py", train_args)

    if args.evaluate:
        eval_args = ["--split", args.split, "--device", args.device]
        if args.checkpoint:
            eval_args += ["--checkpoint", args.checkpoint]
        run_module("week2_3_evaluate.py", eval_args)

    if args.predict:
        if not args.input:
            raise ValueError("使用 --predict 时必须提供 --input 图片或目录")
        pred_args = ["--input", args.input, "--device", args.device]
        if args.checkpoint:
            pred_args += ["--checkpoint", args.checkpoint]
        run_module("week2_4_predict_image.py", pred_args)

    if args.prepare_student:
        student_args = ["--input", args.student_input]
        if args.clean:
            student_args.append("--clean")
        run_module("week2_5_prepare_student_dataset.py", student_args)

    if args.finetune:
        ft_args = ["--epochs", str(args.epochs), "--batch-size", str(min(args.batch_size, 16)), "--device", args.device]
        if args.checkpoint:
            ft_args += ["--base-checkpoint", args.checkpoint]
        run_module("week2_6_finetune_student.py", ft_args)

    if args.visualize:
        run_module("week2_7_visualize_train_log.py", [])

    print("\n[Week2] 流程结束。")


if __name__ == "__main__":
    main()
