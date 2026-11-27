# 视觉模型实验：YOLO、表情识别与 ResNet 微调

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

视觉模型应用开发实训中的三个子实验，覆盖目标检测、表情分类和预训练模型微调。

## 子项目

| 目录 | 内容 | 主要文件 |
| --- | --- | --- |
| YOLO | YOLO 目标检测推理 | `yolo.py`、`技术路线.md` |
| 表情识别 | RAF-DB 表情分类 | `week2_2_train_rafdb.py`、`week2_3_evaluate.py`、`week2_4_predict_image.py` |
| 预训练模型微调 | ResNet18/50 微调 | `train_resnet18.py`、`train_resnet50.py`、`keshihua.py` |

## 表情识别流程

```text
RAF-DB 数据
  → 预处理
  → 训练/验证划分
  → 模型训练
  → 评估
  → 单图预测
```

相关脚本：

- `week2_1_prepare_rafdb.py`：数据准备
- `week2_2_train_rafdb.py`：训练
- `week2_3_evaluate.py`：评估
- `week2_4_predict_image.py`：预测
- `week2_5_prepare_student_dataset.py`、`week2_6_finetune_student.py`：自定义数据微调

## 运行

```bash
cd 表情识别
pip install -r 03_requirements_week2.txt
python week2_2_train_rafdb.py
```

YOLO：

```bash
cd YOLO
pip install -r requestments.txt
python yolo.py
```

运行前按脚本里的路径准备数据集和权重。

训练完成后用 `表情识别/week2_7_visualize_train_log.py` 把日志画成准确率/损失曲线：

```bash
python week2_7_visualize_train_log.py
```

## 数据与权重

- RAF-DB、YOLO 权重、训练输出均未上传
- 仓库只保留代码和说明，避免体积过大
- 需要复现时按脚本顶部注释准备数据目录

## 局限与后续

- 三个子项目都是课程实验，脚本按周次命名，没有统一的工程结构
- 训练输出、权重、数据集未上传，指标无法复现，因此 README 不列准确率数字
- 后续计划把表情识别一条线抽成 `data / model / train / infer`，补齐单测后再单独建仓库

## 说明

这三个子项目偏课程实验，适合作为视觉方向的补充材料，不建议单独作为主推仓库。
