# Week2 工具包：RAF-DB 表情识别训练与学生自采数据迁移学习

> 课程：视觉模型应用开发实训（20252011）  
> 阶段：第二周  
> 推荐放置目录：`vision-prac/week2_toolkit/`  
> 代码风格：延续 Week1 的“编号脚本 + 配置中心 + 一键主流程 + Windows CMD 可运行”。

---

## 1. 本周目标

第二周只聚焦一件事：**训练表情识别模型**。

核心流程：

```text
RAF-DB 数据准备
→ RAF-DB 基础模型训练
→ 模型评估与可视化
→ 学生自采数据整理
→ 迁移学习微调
→ 单图/目录预测
```

表情类别固定为 7 类：

```text
0 anger      生气
1 disgust    厌恶
2 fear       恐惧
3 happiness  高兴
4 sadness    悲伤
5 surprise   惊讶
6 neutral    中性
```

---

## 2. 推荐目录结构

把本工具包解压到项目根目录下：

```text
vision-prac/
├── data/
│   ├── 第一组/
│   ├── 答辩视频数据/
│   ├── week1_output/
│   └── week2_output/                 # Week2 脚本自动生成
├── RAF-DB/
├── week1_toolkit/
├── week2_toolkit/                     # 本工具包
└── Yolo/
```

Week2 自动输出：

```text
vision-prac/data/week2_output/
├── 01_rafdb_prepared/                 # RAF-DB 统一数据集
├── 02_rafdb_train/                    # RAF-DB 训练结果
├── 03_student_prepared/               # 学生自采数据统一数据集
├── 04_student_finetune/               # 学生数据微调结果
├── 05_evaluate/                       # 评估报告、混淆矩阵、错误样本
├── 06_predict/                        # 预测 CSV
└── 07_figures/                        # 训练曲线
```

---

## 3. 文件清单

| 编号 | 文件名 | 功能 |
|:---:|:---|:---|
| config | `config_week2.py` | 全局配置中心：路径、类别、训练超参数 |
| utils | `week2_utils.py` | 公共工具：路径解析、数据集读写、分层划分、CSV/JSON |
| train_lib | `week2_train_lib.py` | PyTorch Dataset、Transform、训练/评估循环 |
| models | `models/emotion_models.py` | EmotionCNN、ResNet18、MobileNetV2 模型创建 |
| 0 | `week2_0_check_env.py` | 环境、CUDA、RAF-DB、Week1 数据集检查 |
| 1 | `week2_1_prepare_rafdb.py` | 将 RAF-DB 转成统一 ImageFolder + train/val/test.txt |
| 2 | `week2_2_train_rafdb.py` | 在 RAF-DB 上训练基础表情分类模型 |
| 3 | `week2_3_evaluate.py` | 评估模型，生成混淆矩阵、指标和错误样本清单 |
| 4 | `week2_4_predict_image.py` | 单图或文件夹预测 |
| 5 | `week2_5_prepare_student_dataset.py` | 准备学生自采数据 |
| 6 | `week2_6_finetune_student.py` | 加载 RAF-DB 基础模型并在学生数据上微调 |
| 7 | `week2_7_visualize_train_log.py` | 绘制 loss、accuracy、macro-F1 曲线 |
| main | `week2_main.py` | 一键流程入口 |
| - | `02_quick_run_week2_windows.bat` | Windows CMD 快速演示脚本 |
| - | `03_requirements_week2.txt` | 依赖清单 |

---

## 4. 安装依赖

进入 PyCharm Terminal，使用 CMD，并激活已有环境：

```bat
conda activate retinaface_arcface
cd /d 你的地址+\vision-prac\week2_toolkit
pip install -r 03_requirements_week2.txt
```

如果已经安装过 PyTorch、TorchVision、OpenCV、tqdm、matplotlib、scikit-learn，可以不重复安装。

---

## 5. 课堂推荐运行流程

### 5.1 环境检查

```bat
python week2_0_check_env.py --show-config
```

或：

```bat
python week2_main.py --check
```

---

### 5.2 准备 RAF-DB

```bat
python week2_1_prepare_rafdb.py --clean
```

该脚本兼容多种 RAF-DB 结构：

```text
RAF-DB/Training/train.txt
RAF-DB/Training/validation.txt
RAF-DB/PublicTest/0-6/
RAF-DB/PubTest/0-6/
RAF-DB/Image/aligned/
RAF-DB/list_patition_label.txt
```

输出：

```text
data/week2_output/01_rafdb_prepared/
├── train/
├── val/
├── test/
├── train.txt
├── val.txt
├── test.txt
├── classes.txt
└── dataset_stats.json
```

---

### 5.3 训练 RAF-DB 基础模型

课堂短流程：

```bat
python week2_2_train_rafdb.py --epochs 5 --batch-size 32
```

正式训练：

```bat
python week2_2_train_rafdb.py --epochs 20 --batch-size 32 --strong-aug
```

RTX 2060 6GB 显存不足时：

```bat
python week2_2_train_rafdb.py --epochs 20 --batch-size 16 --strong-aug
```

默认模型是轻量 `emotion_cnn`，训练快、适合课堂。如果想测试 torchvision 模型：

```bat
python week2_2_train_rafdb.py --model resnet18 --epochs 10 --batch-size 16
python week2_2_train_rafdb.py --model mobilenet_v2 --epochs 10 --batch-size 16
```

训练输出：

```text
data/week2_output/02_rafdb_train/runs/rafdb_时间戳/
├── checkpoints/
│   ├── best.pt
│   └── last.pt
├── history.csv
└── summary.json
```

---

### 5.4 评估模型

默认自动找最新的 RAF-DB `best.pt`：

```bat
python week2_3_evaluate.py --split test
```

指定 checkpoint：

```bat
python week2_3_evaluate.py --checkpoint ..\data\week2_output\02_rafdb_train\runs\rafdb_xxx\checkpoints\best.pt --split test
```

输出：

```text
data/week2_output/05_evaluate/
├── metrics.json
├── classification_report.csv
├── confusion_matrix.png
└── incorrect_samples.csv
```

---

### 5.5 绘制训练曲线

```bat
python week2_7_visualize_train_log.py
```

输出：

```text
data/week2_output/07_figures/
├── loss_curve.png
├── accuracy_curve.png
└── macro_f1_curve.png
```

---

### 5.6 学生自采数据准备

默认衔接 Week1 构建的数据集：

```bat
python week2_5_prepare_student_dataset.py --input ..\data\week1_output\05_dataset --clean
```

也可以指定某个小组整理好的表情数据目录：

```bat
python week2_5_prepare_student_dataset.py --input ..\data\第一组_表情数据 --clean
```

支持以下类别文件夹命名：

```text
0/1/2/3/4/5/6
anger/disgust/fear/happiness/sadness/surprise/neutral
生气/厌恶/恐惧/高兴/悲伤/惊讶/中性
```

---

### 5.7 学生数据迁移学习微调

默认自动加载最新 RAF-DB `best.pt`：

```bat
python week2_6_finetune_student.py --epochs 10 --freeze-epochs 3 --batch-size 16 --strong-aug
```

指定基础模型：

```bat
python week2_6_finetune_student.py --base-checkpoint ..\data\week2_output\02_rafdb_train\runs\rafdb_xxx\checkpoints\best.pt --epochs 10
```

输出：

```text
data/week2_output/04_student_finetune/runs/student_finetune_时间戳/
├── checkpoints/
│   ├── best.pt
│   └── last.pt
├── history.csv
└── summary.json
```

---

### 5.8 单图或目录预测

```bat
python week2_4_predict_image.py --input ..\data\week1_output\05_dataset\test
```

或使用微调后的模型：

```bat
python week2_4_predict_image.py --checkpoint ..\data\week2_output\04_student_finetune\runs\student_finetune_xxx\checkpoints\best.pt --input ..\data\第一组_测试图片
```

输出：

```text
data/week2_output/06_predict/predict_results.csv
```

---

## 6. 一键演示命令

只检查环境：

```bat
python week2_main.py --check
```

课堂快速跑通 RAF-DB 流程：

```bat
python week2_main.py --all-rafdb-demo --epochs 5 --batch-size 32 --clean
```

分步跑学生数据微调：

```bat
python week2_main.py --prepare-student --student-input ..\data\week1_output\05_dataset --clean
python week2_main.py --finetune --epochs 10 --batch-size 16
```

---

## 7. 常见问题

### 问题 1：CUDA 可用，但显存不足

把 batch size 降低：

```bat
python week2_2_train_rafdb.py --batch-size 16
```

再不行：

```bat
python week2_2_train_rafdb.py --batch-size 8 --no-amp
```

### 问题 2：PyCharm 运行卡住

Windows 课堂机建议保持：

```text
NUM_WORKERS = 0
```

本工具包默认已经设置为 0。

### 问题 3：RAF-DB 识别不到

先运行：

```bat
python week2_0_check_env.py --show-config
```

确认输出中 `RAF-DB 目录` 是否正确。如果项目根目录识别不正确，可以设置：

```bat
set VISION_PRAC_ROOT=E:\工程\QQ工作文件下载\2026春 上课\[20252011]视觉模型应用开发13-16周\vision-prac
```

### 问题 4：训练准确率很低

课堂中需要强调以下原因：

1. 表情类别本身相似，尤其 fear/surprise、sadness/neutral。
2. RAF-DB 与答辩视频存在明显域差异。
3. 学生自采数据数量较少，类别不均衡。
4. 检测裁剪的人脸质量会直接影响训练效果。
5. 训练轮数过少时，只能用于流程演示，不能代表最终性能。

---

## 8. 第二周建议提交物

每组建议提交：

```text
1. RAF-DB 训练 history.csv
2. best.pt 模型文件
3. confusion_matrix.png
4. classification_report.csv
5. incorrect_samples.csv
6. 学生自采数据准备后的 dataset_stats.json
7. 微调后的 best.pt
8. predict_results.csv
9. 简短实验报告：模型结构、训练参数、准确率、失败案例分析、改进方向
```
