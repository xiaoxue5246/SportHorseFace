# SportHorseFace baselines

复现 SportHorseFace 论文中的六种马面部图像分类基线。六种方法均使用完整的 224 × 224 图像，并仅在训练集上拟合带类别权重的线性 SVM。训练好的分类器保存在 `models/`，每个文件同时包含归一化和训练集中心化参数。

| 方法 | 命令中的模型名 | 已训练的分类器 |
| --- | --- | --- |
| HOG | `hog` | `models/hog.joblib` |
| ResNet-50 | `resnet50` | `models/resnet50.joblib` |
| ViT-B/16 | `vit` | `models/vit.joblib` |
| DINOv2-B/14 | `dinov2` | `models/dinov2.joblib` |
| LBP | `lbp` | `models/lbp.joblib` |
| CLIP ViT-L/14 | `clip` | `models/clip.joblib` |

## 安装

克隆仓库后，从仓库根目录进入本目录。复现环境为 Linux、Python 3.10 和 CPU。HEIC/HEIF 图片需要系统安装带 HEVC 解码器的 libheif。本实验使用 libheif 1.17.6 和 libde265 1.0.15。

```bash
cd SportHorseFace-baselines
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

HOG 和 LBP 直接从像素提取特征。其余四种方法首次运行时会下载各自的冻结编码器，校验 SHA-256 后缓存在 `~/.cache/sporthorseface/`。离线运行时，可按 `weights.py` 中的文件名预先放置权重，并用 `--encoders /path/to/encoders` 指定缓存目录。CLIP 同时需要 `pytorch_model.bin` 和 `config.json`。

## 准备外部数据

将 `DATA` 指向包含六个类别子文件夹的目录。支持 JPG、JPEG、PNG、HEIC 和 HEIF。类别文件夹可以使用中文名或表中的英文标签。

| 中文目录名 | 英文标签 |
| --- | --- |
| 一般 | general |
| 警觉 | alert |
| 精神愉悦 | mentally pleased |
| 精神紧张 | mentally tense |
| 好奇 | curious |
| 不好判断 | indeterminate |

```bash
DATA=/path/to/SportHorseFace/images
WORK=/path/to/experiment-output
python split.py --images "$DATA" --out "$WORK/split.csv"
```

`split.py` 按文件内容和解码后的 RGB 像素去重，再按文件哈希排序，以种子 763 进行两次按类别分层的图像级抽样。原始论文数据生成 **106 张训练图、15 张验证图、31 张测试图**。后续命令读取同一份 CSV，并校验所用图像的哈希。论文中的划分曾依据候选划分的测试表现选定，因此下述准确率用于复现这一特定划分。

## 直接验证和测试已训练的模型

```bash
python benchmark.py validate --images "$DATA" --split "$WORK/split.csv"
python benchmark.py test --images "$DATA" --split "$WORK/split.csv"
```

默认评估全部六个模型。以下命令只测试 ResNet-50，并保存每张图的参考标签、预测标签和六个类别的决策分数。论文数据上，该模型应正确分类 27/31 张测试图，准确率为 **87.10%**。终端也会输出均衡准确率、宏平均 F1 和宏平均一对其余 ROC-AUC。

```bash
python benchmark.py test --model resnet50 --images "$DATA" --split "$WORK/split.csv" \
    --predictions "$WORK/resnet50-test.csv"
```

## 重新训练并评估

以下三条命令共用 `--models-dir`，后两条会读取第一条新拟合的模型。只训练某一种方法时，给三条命令加上相同的 `--model` 参数。默认设备为 CPU，也可用 `--device cuda` 运行深度编码器。

```bash
python benchmark.py train --images "$DATA" --split "$WORK/split.csv" --models-dir "$WORK/models"
python benchmark.py validate --images "$DATA" --split "$WORK/split.csv" --models-dir "$WORK/models"
python benchmark.py test --images "$DATA" --split "$WORK/split.csv" --models-dir "$WORK/models"
```
