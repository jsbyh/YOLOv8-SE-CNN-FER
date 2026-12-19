"""
推理脚本：用训练好的 CNN 模型识别照片中的人脸表情

使用 CNN + SE 模型，将整张图片缩放分类，适合自拍特写照。
需要自动检测、裁剪人脸时使用 yolo_inference.py。

用法:
    python inference.py                    # 弹窗选图片
    python inference.py --image 图片.jpg    # 直接指定
"""

import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from models.cnn import FaceExpressionCNN
from utils.dataset import EMOTIONS

CNN_MODEL = Path(__file__).resolve().parent / "checkpoints" / "aug_se" / "best_model.pt"


def configure_chinese_font():
    """为窗口和保存图片选择本机中文字体，避免默认字体显示方框。"""
    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC",
        "Source Han Sans SC", "PingFang SC", "WenQuanYi Micro Hei",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.family"] = "sans-serif"
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    raise RuntimeError("未找到中文字体，请安装微软雅黑、黑体或 Noto Sans CJK SC 后重新运行。")


configure_chinese_font()


def select_image():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="选择一张人脸照片",
        filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp")]
    )
    root.destroy()
    return path


def preprocess_image(image):
    """转灰度 → 缩放到 48x48 → 归一化"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48))
    tensor = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(tensor).unsqueeze(0).unsqueeze(0)
    return tensor, resized


def predict(image_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FaceExpressionCNN(num_classes=7, use_se=True, se_reduction=16).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"读取失败: {image_path}")
        return

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print(f"图片: {image.shape[1]}x{image.shape[0]}")

    # 预处理 + 预测
    input_tensor, resized_face = preprocess_image(image)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_idx = outputs.argmax(dim=1).item()
        emotion = EMOTIONS[pred_idx]
        conf = probs[pred_idx].item()

    print(f"结果: {emotion}（{conf:.1%}）")

    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image_rgb)
    axes[0].set_title(f"原图 ({image.shape[1]}x{image.shape[0]})")
    axes[0].axis("off")

    axes[1].imshow(resized_face, cmap="gray")
    axes[1].set_title("缩放后 (48x48)")
    axes[1].axis("off")

    colors = ["#e74c3c", "#9b59b6", "#f39c12", "#2ecc71", "#3498db", "#1abc9c", "#95a5a6"]
    probs_np = probs.cpu().numpy()
    bars = axes[2].barh(EMOTIONS, probs_np, color=colors)
    bars[pred_idx].set_edgecolor("black")
    bars[pred_idx].set_linewidth(3)
    axes[2].set_xlim(0, 1)
    axes[2].set_xlabel("概率")
    axes[2].set_title(f"预测: {emotion} ({conf:.1%})", fontweight="bold")

    plt.tight_layout()
    save_path = Path(image_path).parent / f"{Path(image_path).stem}_result.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"结果已保存: {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="人脸表情识别 - 推理")
    parser.add_argument("--image", type=str, default=None, help="图片路径（不填则弹窗选择）")
    parser.add_argument("--model", type=str, default=str(CNN_MODEL), help="CNN + SE 权重路径（压缩比例 16）")
    args = parser.parse_args()

    image_path = args.image
    if image_path is None:
        print("选择图片...")
        image_path = select_image()
        if not image_path:
            print("已取消")
            return

    predict(image_path, args.model)


if __name__ == "__main__":
    main()
