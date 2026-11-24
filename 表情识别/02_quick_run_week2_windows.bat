@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM Week2 快速演示脚本：环境检查 -> 准备 RAF-DB -> 短轮数训练 -> 测试集评估 -> 训练曲线
REM 请在 PyCharm Terminal / Windows CMD 中运行。

call conda activate retinaface_arcface

cd /d %~dp0

echo.
echo [1/5] 检查环境
python week2_0_check_env.py --show-config
if errorlevel 1 goto error

echo.
echo [2/5] 准备 RAF-DB
python week2_1_prepare_rafdb.py --clean
if errorlevel 1 goto error

echo.
echo [3/5] 训练 RAF-DB 基础模型（课堂演示 5 epoch）
python week2_2_train_rafdb.py --epochs 5 --batch-size 32
if errorlevel 1 goto error

echo.
echo [4/5] 测试集评估
python week2_3_evaluate.py --split test
if errorlevel 1 goto error

echo.
echo [5/5] 绘制训练曲线
python week2_7_visualize_train_log.py
if errorlevel 1 goto error

echo.
echo Week2 快速演示流程完成。
pause
exit /b 0

:error
echo.
echo 运行中断，请查看上方错误信息。
pause
exit /b 1
