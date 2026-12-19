"""
FER2013 数据集加载与预处理

功能：从 fer2013.csv 读取数据，解析像素，划分训练/验证/测试集
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 七类表情标签
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
EMOTION_MAP = {i: name for i, name in enumerate(EMOTIONS)}


class FER2013Dataset(Dataset):
    """FER2013 PyTorch Dataset"""

    def __init__(self, csv_path, split="Training", transform=None):
        """
        Args:
            csv_path: fer2013.csv 路径
            split: "Training" / "PublicTest" / "PrivateTest"
            transform: torchvision 数据增强/预处理
        """
        self.transform = transform
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["Usage"] == split].reset_index(drop=True)

        # 解析像素列：空格分隔的字符串 -> numpy array
        self.images = self.df["pixels"].apply(
            lambda x: np.array(x.split(), dtype=np.uint8).reshape(48, 48)
        ).values
        self.labels = self.df["emotion"].values

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # (48,48) -> (1,48,48) 灰度图 -> 归一化到 [0,1]
        img = self.images[idx].astype(np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)  # [1, 48, 48]
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.transform:
            # transform 期望 (C,H,W) 或 (H,W,C)，这里已经是 (C,H,W)
            img = self.transform(img)

        return img, label


def get_dataloaders(csv_path, batch_size=64, train_transform=None, val_transform=None):
    """返回 train/val/test DataLoader"""
    train_dataset = FER2013Dataset(csv_path, "Training", transform=train_transform)
    val_dataset = FER2013Dataset(csv_path, "PublicTest", transform=val_transform)
    test_dataset = FER2013Dataset(csv_path, "PrivateTest", transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader


def plot_label_distribution(csv_path, save_path=None):
    """绘制标签分布直方图"""
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, split in zip(axes, ["Training", "PublicTest", "PrivateTest"]):
        subset = df[df["Usage"] == split]
        counts = subset["emotion"].value_counts().sort_index()
        colors = sns.color_palette("husl", 7)
        ax.bar(range(7), [counts.get(i, 0) for i in range(7)], color=colors)
        ax.set_xticks(range(7))
        ax.set_xticklabels(EMOTIONS, rotation=30)
        ax.set_title(f"{split} ({len(subset)} samples)")
        ax.set_ylabel("Count")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"分布图已保存: {save_path}")
    plt.show()


def show_sample_images(csv_path, save_path=None):
    """显示每个类别的样本示例"""
    df = pd.read_csv(csv_path)
    df_train = df[df["Usage"] == "Training"]

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.flatten()

    for i in range(7):
        sample = df_train[df_train["emotion"] == i].iloc[0]
        pixels = np.array(sample["pixels"].split(), dtype=np.uint8).reshape(48, 48)
        axes[i].imshow(pixels, cmap="gray")
        axes[i].set_title(f"{i}: {EMOTIONS[i]}")
        axes[i].axis("off")

    axes[7].axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"样本图已保存: {save_path}")
    plt.show()


if __name__ == "__main__":
    csv_path = Path(__file__).resolve().parents[1] / "data" / "fer2013.csv"
    # 绘制并保存分布图
    plot_label_distribution(csv_path, "experiments/label_distribution.png")
    show_sample_images(csv_path, "experiments/sample_images.png")
    print("数据集验证完成")
