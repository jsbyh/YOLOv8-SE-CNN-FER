"""
CNN 表情分类模型

架构：4层卷积 + 2层全连接
输入：1×48×48 灰度图 → 输出：7 类表情
"""

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """SE 通道注意力，依据 Hu 等人的 Squeeze-and-Excitation Networks。

    全局平均池化 → 通道降维 → ReLU → 通道升维 → Sigmoid → 通道加权。
    本模块在当前项目中实现，SE 方法本身属于已有方法。
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        if reduction < 1:
            raise ValueError("reduction must be positive")
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        batch, channels = x.shape[:2]
        weights = self.pool(x).reshape(batch, channels)
        weights = self.excitation(weights).reshape(batch, channels, 1, 1)
        return x * weights


class FaceExpressionCNN(nn.Module):
    """CNN，可选在第三、第四个卷积模块（含池化）之后加入 SE。"""

    def __init__(self, num_classes=7, use_se=False, se_reduction=16):
        super().__init__()
        # 卷积层
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 48×48 → 24×24
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24×24 → 12×12
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12×12 → 6×6
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 6×6 → 3×3
        )
        # Identity 不包含参数，默认模型仍兼容已有三组权重。
        self.se3 = SEBlock(128, se_reduction) if use_se else nn.Identity()
        self.se4 = SEBlock(256, se_reduction) if use_se else nn.Identity()
        # 全连接层
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 3 * 3, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.se3(x)
        x = self.conv4(x)
        x = self.se4(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.classifier(x)
        return x


def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    model = FaceExpressionCNN()
    total, trainable = count_parameters(model)
    print(f"Total params: {total:,}")
    print(f"Trainable params: {trainable:,}")

    # 测试前向传播
    dummy = torch.randn(4, 1, 48, 48)
    out = model(dummy)
    print(f"Input: {dummy.shape} -> Output: {out.shape}")
    print("Model OK")

    # 打印模型结构
    print(model)

