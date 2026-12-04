# BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation [Face Parsing]

[![Downloads](https://img.shields.io/github/downloads/yakhyo/face-parsing/total.svg?label=Downloads)](https://github.com/yakhyo/face-parsing/releases)
[![GitHub Repo stars](https://img.shields.io/github/stars/yakhyo/face-parsing)](https://github.com/yakhyo/face-parsing/stargazers)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/yakhyo/face-parsing)
[![DeepWiki](https://img.shields.io/badge/DeepWiki-yakhyo%2Fface--parsing-blue.svg?logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACwAAAAyCAYAAAAnWDnqAAAAAXNSR0IArs4c6QAAA05JREFUaEPtmUtyEzEQhtWTQyQLHNak2AB7ZnyXZMEjXMGeK/AIi+QuHrMnbChYY7MIh8g01fJoopFb0uhhEqqcbWTp06/uv1saEDv4O3n3dV60RfP947Mm9/SQc0ICFQgzfc4CYZoTPAswgSJCCUJUnAAoRHOAUOcATwbmVLWdGoH//PB8mnKqScAhsD0kYP3j/Yt5LPQe2KvcXmGvRHcDnpxfL2zOYJ1mFwrryWTz0advv1Ut4CJgf5uhDuDj5eUcAUoahrdY/56ebRWeraTjMt/00Sh3UDtjgHtQNHwcRGOC98BJEAEymycmYcWwOprTgcB6VZ5JK5TAJ+fXGLBm3FDAmn6oPPjR4rKCAoJCal2eAiQp2x0vxTPB3ALO2CRkwmDy5WohzBDwSEFKRwPbknEggCPB/imwrycgxX2NzoMCHhPkDwqYMr9tRcP5qNrMZHkVnOjRMWwLCcr8ohBVb1OMjxLwGCvjTikrsBOiA6fNyCrm8V1rP93iVPpwaE+gO0SsWmPiXB+jikdf6SizrT5qKasx5j8ABbHpFTx+vFXp9EnYQmLx02h1QTTrl6eDqxLnGjporxl3NL3agEvXdT0WmEost648sQOYAeJS9Q7bfUVoMGnjo4AZdUMQku50McDcMWcBPvr0SzbTAFDfvJqwLzgxwATnCgnp4wDl6Aa+Ax283gghmj+vj7feE2KBBRMW3FzOpLOADl0Isb5587h/U4gGvkt5v60Z1VLG8BhYjbzRwyQZemwAd6cCR5/XFWLYZRIMpX39AR0tjaGGiGzLVyhse5C9RKC6ai42ppWPKiBagOvaYk8lO7DajerabOZP46Lby5wKjw1HCRx7p9sVMOWGzb/vA1hwiWc6jm3MvQDTogQkiqIhJV0nBQBTU+3okKCFDy9WwferkHjtxib7t3xIUQtHxnIwtx4mpg26/HfwVNVDb4oI9RHmx5WGelRVlrtiw43zboCLaxv46AZeB3IlTkwouebTr1y2NjSpHz68WNFjHvupy3q8TFn3Hos2IAk4Ju5dCo8B3wP7VPr/FGaKiG+T+v+TQqIrOqMTL1VdWV1DdmcbO8KXBz6esmYWYKPwDL5b5FA1a0hwapHiom0r/cKaoqr+27/XcrS5UwSMbQAAAABJRU5ErkJggg==)](https://deepwiki.com/yakhyo/face-parsing)


> [!NOTE]
> **December 2026:** v2 weights label left and right brows, eyes and ears correctly. See [Download weights](#download-weights-click-to-download).

> [!TIP]  
> The models and functionality in this repository are **integrated into [UniFace](https://github.com/yakhyo/uniface)** — an all-in-one face analysis library.  
> [![PyPI Version](https://img.shields.io/pypi/v/uniface.svg)](https://pypi.org/project/uniface/) [![GitHub Stars](https://img.shields.io/github/stars/yakhyo/uniface)](https://github.com/yakhyo/uniface/stargazers) [![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)


<!--
<h5 align="center"> If you like our project, please give us a star ⭐ on GitHub for the latest updates.</h5>
-->

This is a face parsing model for high-precision facial feature segmentation based on [BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation](https://arxiv.org/abs/1808.00897). This model accurately segments various facial components such as the eyes, nose, mouth, and the contour of the face from images. This repo provides a different training & inference code and new backbone model has been added.

<div align="center">
  <img src="assets/results/slideshow.avif" width="100%" alt="Five portraits, one after another, each shown next to its BiSeNet ResNet-34 face parsing result">
</div>

<details>
<summary>The same portraits with ResNet18</summary>
<br>

<img src="assets/results/slideshow_resnet18.avif" width="100%" alt="Five portraits, one after another, each shown next to its BiSeNet ResNet-18 face parsing result">
</details>

<table>
  <tr>
    <td style="text-align: left;"><p>Input Images</p></td>
    <td style="text-align: center;"><img src="./assets/inputs/woman_red_hair.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/inputs/man_glasses.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/inputs/woman_earrings.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/inputs/man_beard.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/inputs/woman_curly_hair.jpg" width="160"></td>
  </tr>
  <tr>
    <td style="text-align: left;"><p>ResNet34</p></td>
    <td style="text-align: center;"><img src="./assets/results/resnet34/woman_red_hair.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/results/resnet34/man_glasses.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/results/resnet34/woman_earrings.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/results/resnet34/man_beard.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/results/resnet34/woman_curly_hair.jpg" width="160"></td>
  </tr>
  <tr>
    <td style="text-align: left;"><p>ResNet18</p></td>
    <td style="text-align: center;"><img src="./assets/results/resnet18/woman_red_hair.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/results/resnet18/man_glasses.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/results/resnet18/woman_earrings.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/results/resnet18/man_beard.jpg" width="160"></td>
    <td style="text-align: center;"><img src="./assets/results/resnet18/woman_curly_hair.jpg" width="160"></td>
  </tr>
</table>

## Project Description

Face parsing model segments facial features with remarkable accuracy, making it ideal for applications in digital
makeup, augmented reality, facial recognition, and emotion detection. The model processes input images and outputs a
detailed mask that highlights individual facial components, distinguishing between skin, hair, eyes, and other key
facial landmarks.

## Installation

To get started with the Face Parsing Model, clone this repository and install the required dependencies (Python 3.11 or newer):

```bash
git clone https://github.com/yakhyo/face-parsing.git
cd face-parsing
pip install -r requirements.txt
```

## Dataset

The models are trained on [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ): 30,000 face images with hand-drawn masks for 18 face parts. CelebAMask-HQ is for non-commercial research purposes only, and the released weights were trained on it, so check its terms before using them commercially.

After downloading and unzipping it, build one label map per image with `utils/prepare_labels.py`. Set the two paths at the top of that file first:

```bash
python utils/prepare_labels.py
```

`--data-root` then points at the folder that holds the images and the new `mask/` folder:

```
CelebAMask-HQ/                  # --data-root
├── CelebA-HQ-img/              # 0.jpg ... 29999.jpg, from the download
├── CelebAMask-HQ-mask-anno/    # per-part masks, from the download
└── mask/                       # 0.png ... 29999.png, made by utils/prepare_labels.py
```

### Classes

Each mask holds one class ID per pixel:

| ID | Class | ID | Class |
| -- | ----- | -- | ----- |
| 0 | background | 10 | nose |
| 1 | skin | 11 | mouth (between the lips) |
| 2 | left eyebrow | 12 | upper lip |
| 3 | right eyebrow | 13 | lower lip |
| 4 | left eye | 14 | neck |
| 5 | right eye | 15 | necklace |
| 6 | eyeglasses | 16 | clothing |
| 7 | left ear | 17 | hair |
| 8 | right ear | 18 | hat |
| 9 | earring | | |

Left and right are the person's own: the left eye (4) is the one on the right side of the image.

## Model Performance

| Model    | Parameters | PyTorch (.pt) | ONNX  |
| -------- | ---------- | ------------- | ----- |
| ResNet18 | 13.8M      | 55 MB         | 53 MB |
| ResNet34 | 23.9M      | 96 MB         | 94 MB |

## Usage

#### Download weights (click to download):

| Model | Version | PT | ONNX |
| ----- | ------- | -- | ---- |
| ResNet18 | v2 (recommended) | [resnet18_v2.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.pt) | [resnet18_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx) |
| ResNet34 | v2 (recommended) | [resnet34_v2.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34_v2.pt) | [resnet34_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34_v2.onnx) |
| ResNet18 | v1 | [resnet18.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.pt) | [resnet18.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx) |
| ResNet34 | v1 | [resnet34.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34.pt) | [resnet34.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34.onnx) |

The v2 weights (December 2026) are the v1 ResNet18 and ResNet34 weights, each fine-tuned for two epochs with the corrected horizontal-flip augmentation from [#4](https://github.com/yakhyo/face-parsing/pull/4). v1 was trained before that fix and often labels both brows, both eyes or both ears as the left one. v2 labels each side correctly and scores the same on the other classes. The animation below shows ResNet34, with ResNet18 under it.

<img src="assets/results/compare.avif" width="100%" alt="BiSeNet ResNet-34 face parsing, v1 and v2 side by side on five portraits: v1 gives both eyes, brows and ears the left colour, v2 gives each side its own">

<details>
<summary>ResNet18, v1 and v2</summary>
<br>

<img src="assets/results/compare_resnet18.avif" width="100%" alt="BiSeNet ResNet-18 face parsing, v1 and v2 side by side on five portraits: v1 gives both eyes, brows and ears the left colour, v2 gives each side its own">
</details>

### Training

Before training, make sure you have prepared your dataset according to the [Dataset](#dataset) section.

<details>
<summary>Training arguments</summary>

```
usage: train.py [-h] [--num-classes NUM_CLASSES] [--batch-size BATCH_SIZE]
                [--num-workers NUM_WORKERS] [--image-size IMAGE_SIZE IMAGE_SIZE]
                [--data-root DATA_ROOT] [--momentum MOMENTUM] [--weight-decay WEIGHT_DECAY]
                [--lr-start LR_START] [--max-iter MAX_ITER] [--power POWER]
                [--lr-warmup-epochs LR_WARMUP_EPOCHS] [--warmup-start-lr WARMUP_START_LR]
                [--score-thres SCORE_THRES] [--epochs EPOCHS] [--backbone BACKBONE]
                [--print-freq PRINT_FREQ] [--resume] [--output-dir OUTPUT_DIR]
                [--init-weights INIT_WEIGHTS]

Argument Parser for Training Configuration

options:
  -h, --help            show this help message and exit
  --num-classes NUM_CLASSES
                        Number of classes in the dataset (default: 19)
  --batch-size BATCH_SIZE
                        Batch size for training (default: 8)
  --num-workers NUM_WORKERS
                        Number of workers for data loading (default: 12)
  --image-size IMAGE_SIZE IMAGE_SIZE
                        Size of input images (default: [448, 448])
  --data-root DATA_ROOT
                        Root directory of the dataset (default: /mnt/d/Datasets/CelebAMask-HQ/)
  --momentum MOMENTUM   Momentum for optimizer (default: 0.9)
  --weight-decay WEIGHT_DECAY
                        Weight decay for optimizer (default: 0.0005)
  --lr-start LR_START   Initial learning rate (default: 0.01)
  --max-iter MAX_ITER   Maximum number of iterations (default: 80000)
  --power POWER         Power for learning rate policy (default: 0.9)
  --lr-warmup-epochs LR_WARMUP_EPOCHS
                        Number of warmup epochs (default: 1)
  --warmup-start-lr WARMUP_START_LR
                        Warmup starting learning rate (default: 1e-05)
  --score-thres SCORE_THRES
                        Score threshold (default: 0.7)
  --epochs EPOCHS       Number of epochs for training (default: 100)
  --backbone BACKBONE   Backbone architecture (default: resnet18)
  --print-freq PRINT_FREQ
                        Print frequency during training (default: 50)
  --resume              Resume training from checkpoint (default: False)
  --output-dir OUTPUT_DIR
                        Folder for checkpoints and the final model (default: ./runs)
  --init-weights INIT_WEIGHTS
                        Start from these model weights (.pt), e.g. to fine-tune (default: None)
```
</details>

Start training with default parameters:

```bash
python train.py --data-root /path/to/your/dataset
```

Custom training example:

```bash
python train.py --data-root /path/to/dataset --backbone resnet34 --batch-size 8 --epochs 200
```

Checkpoints and the final model go to `--output-dir` (default `runs/`). `train.py` will not start if that folder already holds a final model, so earlier results are never overwritten. `--init-weights weights/resnet34.pt` starts from existing weights, for example to fine-tune.

### PyTorch Inference

PyTorch inference arguments:

```
usage: inference.py [-h] [--model {resnet18,resnet34}] [--weight WEIGHT] [--input INPUT]
                    [--output OUTPUT]

Face parsing inference

options:
  -h, --help            show this help message and exit
  --model {resnet18,resnet34}
                        model name, i.e resnet18, resnet34 (default: resnet18)
  --weight WEIGHT       path to trained model, i.e resnet18/34 (default: ./weights/resnet18_v2.pt)
  --input INPUT         path to an image or a folder of images (default: ./assets/inputs/)
  --output OUTPUT       path to save model outputs (default: ./results)
```

PyTorch inference examples:

Single image:
```bash
python inference.py --model resnet18 --weight ./weights/resnet18_v2.pt --input ./assets/inputs/woman_red_hair.jpg --output ./results
```

Batch processing:
```bash
python inference.py --model resnet18 --weight ./weights/resnet18_v2.pt --input ./assets/inputs --output ./results
```

### ONNX Export

Convert PyTorch models to ONNX format for cross-platform deployment:

```
usage: onnx_export.py [-h] [--model MODEL] [--weight WEIGHT]

Export a face parsing model to ONNX

options:
  -h, --help       show this help message and exit
  --model MODEL    model name, i.e resnet18, resnet34 (default: resnet18)
  --weight WEIGHT  path to trained model, i.e resnet18/34 (default: ./weights/resnet18_v2.pt)
```

Export examples:

```bash
# Export ResNet18 model
python onnx_export.py --model resnet18 --weight ./weights/resnet18_v2.pt

# Export ResNet34 model
python onnx_export.py --model resnet34 --weight ./weights/resnet34_v2.pt
```

This will create an ONNX file in the same directory as the PyTorch model (e.g., `resnet18_v2.onnx`).

### ONNX Inference

ONNX inference arguments:

```
usage: onnx_inference.py [-h] --model MODEL [--input INPUT] [--output OUTPUT]

Face Parsing ONNX Inference

options:
  -h, --help       show this help message and exit
  --model MODEL    Path to ONNX model file
  --input INPUT    Path to image or folder of images (default: ./assets/inputs/)
  --output OUTPUT  Path to save results (default: ./results)
```

ONNX inference example:

```bash
python onnx_inference.py --model ./weights/resnet18_v2.onnx --input ./assets/inputs --output ./results
```

## Project Structure

```
face-parsing/
├── models/                 # Model architecture definitions
│   ├── bisenet.py         # BiSeNet implementation
│   └── resnet.py          # ResNet backbone implementations
├── utils/                  # Utility modules
│   ├── common.py          # Common utility functions
│   ├── dataset.py         # Dataset loading and preprocessing
│   ├── loss.py            # Loss function definitions
│   ├── prepare_labels.py  # Label preparation utilities
│   └── transform.py       # Image transformation functions
├── assets/                 # Demo images and results
│   ├── inputs/            # Sample input images
│   └── results/           # Sample outputs and the demo animations
├── weights/                # Model checkpoints (download separately)
├── train.py               # Training script
├── inference.py           # PyTorch inference script
├── onnx_export.py         # PyTorch to ONNX conversion
├── onnx_inference.py      # ONNX inference script
├── download.sh            # Weight download script
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Acknowledged By

- The [facefusion/facefusion](https://github.com/facefusion/facefusion) (with over 20k stars) uses the main face-parsing module from this repository.
- The [FermatResearch/BiSeNet-Cog](https://github.com/FermatResearch/BiSeNet-Cog) provides a Cog implementation for containerized deployment of this BiSeNet model.

## License

The code is licensed under the [MIT license](LICENSE). The released weights were trained on [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ), which is for non-commercial research purposes only.

## Citation

```bibtex
@misc{face-parsing,
  author = {Valikhujaev, Yakhyokhuja},
  title = {face-parsing},
  year = {2024},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/yakhyo/face-parsing}},
  note = {GitHub repository}
}
```

## Reference

The project is built on top of [face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch). Model architecture and training strategy have been re-written for better performance.

<!--
## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yakhyo/face-parsing&type=Date)](https://star-history.com/#yakhyo/face-parsing&Date)
-->



