# SportHorseFace baselines

This directory contains the code and trained classifiers for the six horse facial image classification baselines in the SportHorseFace paper. Each method extracts features from the full image at 224 × 224 pixels and fits a class-weighted linear SVM on the training set. Each file in `models/` contains the trained classifier and its preprocessing steps, including normalization and centering using the training-set mean.

| Method | Model name on the command line | Trained classifier |
| --- | --- | --- |
| HOG | `hog` | `models/hog.joblib` |
| ResNet-50 | `resnet50` | `models/resnet50.joblib` |
| ViT-B/16 | `vit` | `models/vit.joblib` |
| DINOv2-B/14 | `dinov2` | `models/dinov2.joblib` |
| LBP | `lbp` | `models/lbp.joblib` |
| CLIP ViT-L/14 | `clip` | `models/clip.joblib` |

## Installation

After cloning the repository, run these commands from the repository root. The paper's results were reproduced on Linux with Python 3.10 using a CPU. To read HEIC or HEIF images, install libheif with an HEVC decoder on your system. The experiments used libheif 1.17.6 and libde265 1.0.15.

```bash
cd SportHorseFace-baselines
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

HOG and LBP extract features directly from pixels. On first use, each of the other four methods downloads its frozen encoder, verifies its SHA-256 checksum, and caches it in `~/.cache/sporthorseface/`. To run offline, place the encoder files in a local directory using the filenames listed in `weights.py`, then pass `--encoders /path/to/encoders`. CLIP requires both `pytorch_model.bin` and `config.json`.

## Prepare the dataset

Set `DATA` to the directory containing the six class folders. The scripts accept JPG, JPEG, PNG, HEIC, and HEIF images. Each class folder can use either name shown in its row below.

| Chinese folder name | English class label |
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

## Validate and test the trained models

```bash
python benchmark.py validate --images "$DATA" --split "$WORK/split.csv"
python benchmark.py test --images "$DATA" --split "$WORK/split.csv"
```

Both commands evaluate all six models by default. The example below tests ResNet-50 and saves the reference label, predicted label, and six class decision scores for each image.

```bash
python benchmark.py test --model resnet50 --images "$DATA" --split "$WORK/split.csv" \
    --predictions "$WORK/resnet50-test.csv"
```

## Retrain and evaluate the models

Use the same `--models-dir` for all three commands so that validation and testing load the classifiers saved during training. To train and evaluate a single method, pass the same `--model` value to each command. The default device is the CPU. Use `--device cuda` to run the deep encoders on a GPU.

```bash
python benchmark.py train --images "$DATA" --split "$WORK/split.csv" --models-dir "$WORK/models"
python benchmark.py validate --images "$DATA" --split "$WORK/split.csv" --models-dir "$WORK/models"
python benchmark.py test --images "$DATA" --split "$WORK/split.csv" --models-dir "$WORK/models"
```
