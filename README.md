# 基于 YOLOv8 与 SE-CNN 的人脸表情识别系统设计与实现

系统支持单人特写分类、多人图片检测和摄像头逐帧识别。YOLOv8 定位人脸，SE-CNN 对 48×48 灰度图进行愤怒、厌恶、恐惧、高兴、悲伤、惊讶和中性七分类。第三和第四个池化层后各接入一个 SE 模块，通道压缩比例为 16。

## 快速运行

在仓库根目录打开 Windows PowerShell。依赖按本项目 Python 3.12、CUDA 12.4 环境记录，需要带 Tk 的 Python 和中文字体（如微软雅黑）。

~~~powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe inference.py
~~~

选择人脸特写即可使用仓库内的 checkpoints/aug_se/best_model.pt。程序将结果保存到原图旁。三个推理入口均使用 SE 结构，不能直接加载前三组普通 CNN 权重。

## 检测与摄像头

另行将兼容 Ultralytics 的人脸检测权重放在根目录并命名为 yolov8n-face.pt。原始下载链接尚未核实，仓库未分发该权重。静态图片未检出人脸时会回退到整图分类。摄像头按 Q 或 Esc 退出。

~~~powershell
.\venv\Scripts\python.exe yolo_inference.py
.\venv\Scripts\python.exe yolo_webcam.py --display-fps
~~~

## FER2013 实验

自行准备 data/fer2013.csv，列名为 emotion、pixels、Usage。Training、PublicTest、PrivateTest 分别用于训练、验证和测试。训练不需要检测权重。重新训练会覆盖同名实验输出，请先备份。每组默认训练 50 轮，以验证准确率选择权重。

| 方案 | 训练命令（虚拟环境内） | 测试准确率 | Macro-F1 |
|---|---|---:|---:|
| 基础 CNN | python train.py | 61.52% | 0.5890 |
| 数据增强 | python train.py --aug | 67.57% | 0.6529 |
| 增强与类别加权 | python train.py --aug --weighted | 63.64% | 0.6185 |
| 增强与 SE | python train.py --aug --se | 67.76% | 0.6513 |

在 3589 张测试图像上，SE 组比仅增强组净多判对 7 张，宏平均 F1 略低。每组仅运行一次，未固定随机种子。结果仅衡量人脸分类。

模型定义见 models/cnn.py，数据处理及评价见 utils/。checkpoints/ 保存各组权重与历史记录，experiments/ 保存训练曲线、混淆矩阵和分类报告。

## 方法与软件来源

- [FER2013 竞赛报告](https://arxiv.org/abs/1307.0414)
- [Hu 等，Squeeze-and-Excitation Networks，CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.pdf)
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- [PyTorch](https://pytorch.org/) 提供神经网络和优化工具，torchvision 实现训练增强，scikit-learn 计算分类指标。SE 模块接入和推理脚本修改使用了 Codex 辅助。
