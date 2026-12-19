"""
训练脚本：支持基线 / 数据增强 / 类别加权 / SE 注意力实验

整个训练流程：
  数据加载 → 模型初始化 → 循环训练(前向→算loss→反向传播→更新参数) → 验证 → 测试

用法:
    python train.py                              # 基线训练
    python train.py --aug                        # +数据增强
    python train.py --aug --weighted             # +增强+类别加权
    python train.py --aug --se                   # 第四组：增强+SE，不加类别权重
"""

# ======================== 导入依赖 ========================
import argparse        # 解析命令行参数
import torch           # PyTorch 核心
import torch.nn as nn  # 神经网络模块（损失函数等）
import torch.optim as optim  # 优化器（Adam）
from torchvision import transforms  # 图像预处理/增强工具
import numpy as np
from pathlib import Path  # 跨平台路径处理
import json

# 导入自定义模块
from models.cnn import FaceExpressionCNN, count_parameters
from utils.dataset import FER2013Dataset, get_dataloaders, EMOTIONS
from utils.evaluate import plot_training_curves, plot_confusion_matrix, save_classification_report


# ======================== 数据增强 ========================
def get_transform(augment=False):
    """
    数据增强流水线

    参数:
        augment: True → 开启增强，False → 不做任何处理

    数据增强的作用：
        训练时对原始图片做随机变化（翻转、旋转、调亮度），
        相当于变出更多样本来，防止模型过拟合。

    注意：这里 transforms 是 torchvision 的图像处理工具，
          和 Transformer 架构完全无关。
    """
    if augment:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),   # 50%概率水平翻转
            transforms.RandomRotation(10),            # 随机旋转 ±10度
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # 微调亮度/对比度
        ])
    return None  # 不做增强


# ======================== 类别加权 ========================
def get_class_weights(csv_path):
    """
    计算类别权重（用于解决类别不平衡问题）

    原理：
        样本数越少的类别，权重越大。
        这样模型误判少数类时，loss 会更大，迫使模型更关注这些类。

    比如 Disgust（厌恶）只有 300 张，权重 ≈ 6.0
         Happy（高兴）有 8000 张，权重 ≈ 0.7
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    # 只统计训练集
    train_df = df[df["Usage"] == "Training"]
    counts = train_df["emotion"].value_counts().sort_index().values

    # 权重 = 1 / 样本数（样本越少权重越高）
    weights = 1.0 / counts
    # 归一化：让权重均值为 1，保持 loss 尺度稳定
    weights = weights / weights.sum() * len(counts)
    return torch.FloatTensor(weights)


# ======================== 训练一个 epoch ========================
def train_epoch(model, loader, criterion, optimizer, device):
    """
    训练一个完整周期（遍历一次训练集）

    流程（每个 batch）：
        ① 前向传播：图片 → 模型 → 预测值
        ② 算 loss：比较预测值和真实标签
        ③ 反向传播：自动算每个参数的梯度（PyTorch 自动完成）
        ④ 更新参数：优化器用梯度更新权重

    参数:
        model:      CNN 模型
        loader:     训练数据加载器
        criterion:  损失函数（CrossEntropyLoss）
        optimizer:  优化器（Adam）
        device:     CPU / CUDA
    """
    model.train()  # 切换到训练模式（启用 Dropout）
    total_loss, correct, total = 0, 0, 0

    for images, labels in loader:
        # 把数据搬到 GPU/CPU
        images, labels = images.to(device), labels.to(device)

        # === 核心三行 ===
        optimizer.zero_grad()   # ① 清空上一次的梯度
        outputs = model(images) # ② 前向传播：图片 → 预测值
        loss = criterion(outputs, labels)  # ③ 计算损失
        loss.backward()         # ④ 反向传播：自动算梯度
        optimizer.step()        # ⑤ Adam 更新所有层的参数

        # 统计
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)  # 取分数最高的类别
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    # 返回：平均 loss 和 准确率
    return total_loss / total, 100.0 * correct / total


# ======================== 验证/测试 ========================
@torch.no_grad()  # 禁用梯度计算（省显存、加速）
def evaluate(model, loader, criterion, device):
    """
    验证或测试（不更新参数，只评估性能）

    和 train_epoch 的区别：
        - 没有 optimizer
        - 没有 backward() 和 step()
        - 多了 F1 分数计算
        - @torch.no_grad() 禁止自动求梯度
    """
    model.eval()  # 切换到评估模式（关闭 Dropout）
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []  # 收集所有预测，用于算 F1

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # 收集预测结果
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = 100.0 * correct / total
    from sklearn.metrics import f1_score
    # Macro-F1：先算每个类别的 F1，再取平均
    # 比 Accuracy 更能反映少数类的表现
    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / total, acc, f1, all_preds, all_labels


# ======================== 主函数 ========================
def main():
    # ========== 1. 解析命令行参数 ==========
    parser = argparse.ArgumentParser()
    parser.add_argument("--aug", action="store_true", help="启用数据增强")
    parser.add_argument("--weighted", action="store_true", help="启用类别加权")
    parser.add_argument("--se", action="store_true", help="启用第三、第四卷积模块后的 SE 注意力")
    parser.add_argument("--se-reduction", type=int, default=16, help="SE 通道压缩比例，默认 16")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=64, help="每次喂入 64 张图")
    parser.add_argument("--lr", type=float, default=0.001, help="学习率（步长）")
    project_root = Path(__file__).resolve().parent
    parser.add_argument("--csv", type=str, default=str(project_root / "data" / "fer2013.csv"), help="数据集路径")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.se_reduction < 1:
        parser.error("epochs、batch-size、lr 和 se-reduction 必须大于 0")

    # ========== 2. 确定实验名称 ==========
    parts = []
    if args.aug:
        parts.append("aug")
    if args.weighted:
        parts.append("weighted")
    if args.se:
        parts.append("se")
    exp_name = "_".join(parts) if parts else "baseline"

    # ========== 3. 选择设备 ==========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Experiment: {exp_name}")

    # ========== 4. 加载数据 ==========
    # 训练集用（可能开启）数据增强，验证/测试集不用
    train_transform = get_transform(augment=args.aug)
    val_transform = None
    train_loader, val_loader, test_loader = get_dataloaders(
        args.csv, args.batch_size, train_transform, val_transform
    )
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")

    # ========== 5. 初始化模型 ==========
    model = FaceExpressionCNN(num_classes=7, use_se=args.se, se_reduction=args.se_reduction).to(device)
    total, trainable = count_parameters(model)
    print(f"Model params: {total:,} (trainable: {trainable:,})")

    # ========== 6. 定义损失函数 ==========
    if args.weighted:
        # 类别加权：少数类判错时惩罚更高
        weights = get_class_weights(args.csv).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        print(f"Class weights: {weights.cpu().numpy().round(2)}")
    else:
        # 普通交叉熵：所有类一视同仁
        criterion = nn.CrossEntropyLoss()

    # ========== 7. 定义优化器 ==========
    # Adam：自适应学习率的优化器
    #   - 传入 model.parameters() → 优化器会更新所有层（Conv + FC）的参数
    #   - lr：学习率，控制每次更新的步长
    #   - weight_decay：正则化，防止过拟合
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # 学习率调度器：当验证 loss 连续 5 轮不下降时，学习率减半
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # ========== 8. 准备训练 ==========
    best_val_acc = -1.0
    best_epoch = None
    history = {  # 记录训练过程，用于画图
        "epoch": [], "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_f1": []
    }

    save_dir = project_root / "checkpoints" / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args), "experiment": exp_name, "device": str(device),
        "model": "FaceExpressionCNN", "num_classes": 7,
        "se_positions": ["after_conv3_pool", "after_conv4_pool"] if args.se else [],
        "parameters": total, "optimizer": "Adam", "weight_decay": 1e-4,
        "scheduler": {"name": "ReduceLROnPlateau", "patience": 5, "factor": 0.5},
        "selection_metric": "val_acc", "torch_version": str(torch.__version__),
    }
    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"Checkpoints: {save_dir}")
    print(f"SE attention: {args.se}; class weighting: {args.weighted}")

    # ========== 9. 训练循环 ==========
    for epoch in range(1, args.epochs + 1):
        # 一个 epoch = 遍历一次全部训练数据
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        # 每轮结束后在验证集上评估
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)  # 根据验证 loss 调整学习率

        # 记录历史
        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))
        history["val_f1"].append(round(val_f1, 4))

        print(f"Epoch {epoch:2d}/{args.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% F1: {val_f1:.4f}")

        # 保存验证集上表现最好的模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), save_dir / "best_model.pt")
            print(f"  >> Best model saved (val_acc: {val_acc:.2f}%)")

    # ========== 10. 最终测试 ==========
    # 用最好的模型在测试集上做最终评估
    model.load_state_dict(torch.load(save_dir / "best_model.pt", map_location=device, weights_only=True))
    test_loss, test_acc, test_f1, preds, labels = evaluate(model, test_loader, criterion, device)
    print()
    print("=== Test Results ===")
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | Macro-F1: {test_f1:.4f}")

    # 保存结果
    history["test_acc"] = test_acc
    history["test_f1"] = test_f1
    history["best_epoch"] = best_epoch
    history["best_val_acc"] = best_val_acc
    history["config"] = config
    with open(save_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    # ========== 11. 生成可视化图表 ==========
    exp_dir = project_root / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 训练曲线
    plot_training_curves(history, f"{exp_dir}/training_curves.png")

    # 混淆矩阵 & 分类报告
    plot_confusion_matrix(labels, preds, f"{exp_dir}/confusion_matrix.png")
    save_classification_report(labels, preds, f"{exp_dir}/classification_report.txt")

    print(f"All results saved to {exp_dir}/")
    print("Done!")


if __name__ == "__main__":
    main()
