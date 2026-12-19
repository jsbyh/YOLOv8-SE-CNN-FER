"""
评估与可视化工具：生成训练曲线、混淆矩阵、分类报告
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

from utils.dataset import EMOTIONS


def plot_training_curves(history, save_path):
    """
    绘制训练曲线（Loss 和 Accuracy 随 epoch 的变化）
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["epoch"], history["train_loss"], "b-", label="Train Loss")
    axes[0].plot(history["epoch"], history["val_loss"], "r-", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["epoch"], history["train_acc"], "b-", label="Train Acc")
    axes[1].plot(history["epoch"], history["val_acc"], "r-", label="Val Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved: {save_path}")


def plot_confusion_matrix(labels, preds, save_path):
    """
    绘制混淆矩阵：看出哪些表情经常被互相误判
    """
    cm = confusion_matrix(labels, preds)
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS,
                ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")

    for i in range(7):
        for j in range(7):
            ax.text(j + 0.5, i + 0.72, f"({cm[i][j]})",
                    ha="center", va="top", fontsize=7, color="gray")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved: {save_path}")


def save_classification_report(labels, preds, save_path):
    """
    保存每类的 precision/recall/f1 到文本文件
    """
    report = classification_report(labels, preds,
                                    target_names=EMOTIONS, digits=4)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("Classification Report\n")
        f.write("=" * 60 + "\n")
        f.write(report)
        f.write("\n" + "=" * 60 + "\n")
    print(f"Report saved: {save_path}")
    print(report)


def load_history(exp_path):
    """加载训练历史"""
    with open(Path(exp_path) / "history.json", "r") as f:
        return json.load(f)
