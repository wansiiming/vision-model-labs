# -*- coding: utf-8 -*-
"""
合并你们组和别人组的表情识别数据
"""
import shutil
from pathlib import Path

# 目标目录（合并后）
target_dir = Path(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\03_student_prepared")

# 你们组的数据
your_data = Path(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week1_output\05_dataset")

# 别人组的数据
other_data = Path(r"C:\wangziming\PycharmProjects\PycharmProject34\dataset_split")

# 表情类别
emotions = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
splits = ["train", "val", "test"]

# 统计
stats = {split: {emotion: 0 for emotion in emotions} for split in splits}

for split in splits:
    for emotion in emotions:
        dst_dir = target_dir / split / emotion
        dst_dir.mkdir(parents=True, exist_ok=True)

        # 复制你们组的数据
        src_your = your_data / split / emotion
        if src_your.exists():
            for f in src_your.iterdir():
                if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    dst_file = dst_dir / f"your_{f.name}"
                    shutil.copy2(f, dst_file)
                    stats[split][emotion] += 1

        # 复制别人组的数据
        src_other = other_data / split / emotion
        if src_other.exists():
            for f in src_other.iterdir():
                if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    dst_file = dst_dir / f"other_{f.name}"
                    shutil.copy2(f, dst_file)
                    stats[split][emotion] += 1

print("\n=== 合并完成 ===")
print(f"输出目录: {target_dir}")
print("\n各分类图片数量:")
for split in splits:
    total = sum(stats[split].values())
    print(f"\n{split}: 总计 {total} 张")
    for emotion in emotions:
        if stats[split][emotion] > 0:
            print(f"  {emotion}: {stats[split][emotion]}")