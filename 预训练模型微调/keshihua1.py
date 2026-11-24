# 生成 ResNet18 和 ResNet50 的曲线图
import pandas as pd
import matplotlib.pyplot as plt

# ResNet18
df18 = pd.read_csv(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\02_rafdb_train\runs\resnet18_50epochs\history.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(df18['epoch'], df18['train_loss'], label='train_loss')
axes[0].plot(df18['epoch'], df18['val_loss'], label='val_loss')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].set_title('ResNet18 Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(df18['epoch'], df18['train_acc'], label='train_acc')
axes[1].plot(df18['epoch'], df18['val_acc'], label='val_acc')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)'); axes[1].set_title('ResNet18 Accuracy'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\09_figures\resnet18_curves.png", dpi=300)
plt.close()

# ResNet50
df50 = pd.read_csv(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\02_rafdb_train\runs\resnet50_140epochs\history.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(df50['epoch'], df50['train_loss'], label='train_loss', linewidth=0.8)
axes[0].plot(df50['epoch'], df50['val_loss'], label='val_loss', linewidth=0.8)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].set_title('ResNet50 Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(df50['epoch'], df50['train_acc'], label='train_acc', linewidth=0.8)
axes[1].plot(df50['epoch'], df50['val_acc'], label='val_acc', linewidth=0.8)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)'); axes[1].set_title('ResNet50 Accuracy'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\wangziming\PycharmProjects\PycharmProject34\data\week2_output\09_figures\resnet50_curves.png", dpi=300)
plt.close()

print("已生成 resnet18_curves.png 和 resnet50_curves.png")