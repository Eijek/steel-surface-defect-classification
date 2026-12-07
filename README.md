# 工业产品表面缺陷分类

用迁移学习微调 ResNet18，对热轧钢材表面图像进行六分类。类别为龟裂（Cr）、夹杂（In）、斑块（Pa）、麻点（PS）、轧入氧化皮（RS）和划痕（Sc）。

## 实验结果

严格划分按类别连续留出文件编号，再从训练和验证集合中筛除跨集合高相似样本。使用 RTX 4060 Laptop GPU 和 CUDA 12.4，两组各训练 10 轮，均以验证集宏平均 F1 选中第 9 轮权重。

| 严格划分 | 正确数 | 准确率 | 宏平均 F1 |
| --- | ---: | ---: | ---: |
| 无增强 | 263/270 | 97.41% | 97.39% |
| 有增强 | 266/270 | 98.52% | 98.51% |

初次随机划分的两组均为 100%，作为对照保留。原训练集和测试集间筛出了高相似图，因此正式结果以严格复跑为主。文件编号不能确定采集批次，现场效果仍需以独立生产批次验证。

[实验报告](工业表面缺陷分类实验报告.pdf) · [结果复核](实验结果复核.pdf) · [训练曲线](strict-learning.png) · [混淆矩阵](strict-confusion.png)

## 实验管理与本地演示

本次更新增加数据管理、模型配置、训练管理、模型管理和推理预测五个入口。
数据页展示六类训练样例及增强预览，模型页展示 ResNet18 参数量和结构。
训练页可配置 1–100 轮、批大小、学习率、权重衰减和 AdamW/Adam/SGD，
实时显示批次图片数、训练/验证损失、训练/验证准确率和验证/测试 F1。
最佳权重按验证集宏平均 F1 选择，逐轮测试指标用于演示观察。
支持轮次边界停止、保存模型与优化器及随机数状态、从检查点续训。
模型列表提供加载与下载，选择模型后上传识别会使用对应权重。
识别结果包含六类评分及 Grad-CAM 关注区域。

使用 Python 3.14。从 [模型发布页](https://github.com/Eijek/steel-surface-defect-classification/releases/tag/v1.0.0)
下载 `resnet18-strict-augmented.pt` 放在 `demo.py` 同目录。
按下文数据说明解压 NEU-CLS 到 `data/NEU-CLS/`，保留仓库中的 `strict_split.json`。

```powershell
python -m pip install -r requirements.txt
python demo.py --open-browser
```

打开 http://[::1]:7861/ 。现场训练需要 NVIDIA GPU 和 CUDA 版 PyTorch。
在上述环境中安装兼容的 CUDA 构建可使用：

```powershell
python -m pip install --force-reinstall torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

本机实测环境为 RTX 4060 Laptop GPU、PyTorch 2.11.0+cu128、TorchVision 0.26.0+cu128。
本次实测包括 16 张/批、10 轮增强训练、停止与续训、模型加载后识别。演示实验 459c16a0beb4 选中第 8 轮，测试准确率 98.52%、宏平均 F1 98.50%。
较早的正式对照实验使用 CUDA 12.4，报告中的 97.41% / 98.52% 对应该组记录。
现场实验结果按各次配置独立保存在 `live-runs/<实验编号>/`。
服务重启恢复最近一次完整或可续训实验，识别默认加载正式增强模型。

此版本采用 ResNet18 和固定的严格划分，保留模型选择与推理结果可追溯性。
Grad-CAM 热力图和方框用于解释模型关注区域，整图分类能力与缺陷定位能力应分别评估。

## 复现实验

从 [NEU 数据集说明](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/) 下载 NEU-CLS，或从[归档镜像](https://github.com/woody-tang/surface_defect_detection_datasets/blob/main/NEU%20surface%20defect%20database/NEU-CLS.rar)取得相同目录结构的数据。归档 SHA-256 为 `a85bcc6bfa1a40e76f28079e135694aaf5f6a4ee01203f7eaacff0ebafaa96f8`。解压到 `data/NEU-CLS/`，该目录应含 1,800 张原始图像。原始数据不随仓库分发。

使用 Python 3.10 和支持 CUDA 12.4 的 NVIDIA 环境执行以下命令。首次训练会从 TorchVision 缓存或官方站点读取 ImageNet 预训练权重。

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy pillow flask
python train.py --epochs 10 --require-cuda --split-manifest strict_split.json --output-dir local-runs/baseline
python train.py --epochs 10 --augment --require-cuda --split-manifest strict_split.json --output-dir local-runs/augmented
python predict.py data/NEU-CLS/Sc_1.bmp
```

`experiment-records.zip` 保存正式划分、配置、训练历史、逐图预测及指标。模型用于六类已知缺陷的整图初筛，评分需结合人工复核。

## 提交演示材料

[点阵风格 PPT（含训练过程）](工业表面缺陷分类项目汇报-点阵训练过程版.pptx) · [演示视频（1 分 50 秒）](demo.mp4) · [现场实验记录](live-demo-records.zip)

报告共 5 页，已补充新版实验管理界面及 GPU 实测记录。视频为中文讲解与字幕，真实训练画面采用加速剪辑并已标注。正式对照结果与本次演示结果分别保存。
