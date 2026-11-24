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

## 本地演示

使用 Python 3.14。先从 [模型下载页](https://github.com/Eijek/steel-surface-defect-classification/releases/tag/v1.0.0) 下载 `resnet18-strict-augmented.pt`，放在 `demo.py` 同一目录（仓库自带的分片权重 `resnet18-weights-part*.bin` 也会被自动识别），再安装依赖并启动。推理可在 CPU 上运行。

```powershell
python -m pip install -r requirements.txt
python demo.py
```

打开 http://127.0.0.1:7860，上传 PNG、JPEG 或 BMP 图像。可使用从 NEU-CLS 原始归档中提取的 `Sc_1.bmp` 体验。页面显示预测类别、六类评分，以及 **Grad-CAM 可解释性可视化**：模型关注区域热力图与疑似缺陷区域自动框选。

> 说明：本项目为整图分类模型，不具备目标检测能力。热力图与方框来自 Grad-CAM 类激活响应，表示模型判定时所关注的区域，属于可解释性分析，并非像素级缺陷标注。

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
