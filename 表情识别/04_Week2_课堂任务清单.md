# Week2 课堂任务清单

## 第 1 次课：RAF-DB 数据理解与准备

- 检查 RAF-DB 目录结构。
- 运行 `week2_0_check_env.py --show-config`。
- 运行 `week2_1_prepare_rafdb.py --clean`。
- 查看 `dataset_stats.json`，分析类别是否均衡。

## 第 2 次课：基础模型训练

- 讲解 7 类表情分类任务。
- 讲解 `EmotionCNN` 的卷积、池化、全局平均池化和分类头。
- 运行 `week2_2_train_rafdb.py --epochs 5 --batch-size 32`。
- 观察 `history.csv` 中 loss 和 accuracy 的变化。

## 第 3 次课：模型评估与错误分析

- 运行 `week2_3_evaluate.py --split test`。
- 查看 `confusion_matrix.png`。
- 查看 `incorrect_samples.csv`。
- 讨论 fear/surprise、sadness/neutral 等容易混淆的类别。

## 第 4 次课：学生自采数据迁移学习

- 运行 `week2_5_prepare_student_dataset.py`。
- 运行 `week2_6_finetune_student.py --epochs 10 --freeze-epochs 3 --batch-size 16 --strong-aug`。
- 比较微调前后预测效果。

## 第 5 次课：汇报与验收

- 每组展示训练曲线、混淆矩阵、错误样本和预测结果。
- 说明模型结构、训练参数、性能指标和不足。
- 提交 best.pt、history.csv、评估结果和简短报告。
