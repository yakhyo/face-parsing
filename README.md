# Face Parsing with BiSeNet and SegFormer

[![Downloads](https://img.shields.io/github/downloads/yakhyo/face-parsing/total.svg?label=Downloads)](https://github.com/yakhyo/face-parsing/releases)
[![GitHub Repo stars](https://img.shields.io/github/stars/yakhyo/face-parsing)](https://github.com/yakhyo/face-parsing/stargazers)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/yakhyo/face-parsing)
[![DeepWiki](https://img.shields.io/badge/DeepWiki-yakhyo%2Fface--parsing-blue.svg?logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACwAAAAyCAYAAAAnWDnqAAAAAXNSR0IArs4c6QAAA05JREFUaEPtmUtyEzEQhtWTQyQLHNak2AB7ZnyXZMEjXMGeK/AIi+QuHrMnbChYY7MIh8g01fJoopFb0uhhEqqcbWTp06/uv1saEDv4O3n3dV60RfP947Mm9/SQc0ICFQgzfc4CYZoTPAswgSJCCUJUnAAoRHOAUOcATwbmVLWdGoH//PB8mnKqScAhsD0kYP3j/Yt5LPQe2KvcXmGvRHcDnpxfL2zOYJ1mFwrryWTz0advv1Ut4CJgf5uhDuDj5eUcAUoahrdY/56ebRWeraTjMt/00Sh3UDtjgHtQNHwcRGOC98BJEAEymycmYcWwOprTgcB6VZ5JK5TAJ+fXGLBm3FDAmn6oPPjR4rKCAoJCal2eAiQp2x0vxTPB3ALO2CRkwmDy5WohzBDwSEFKRwPbknEggCPB/imwrycgxX2NzoMCHhPkDwqYMr9tRcP5qNrMZHkVnOjRMWwLCcr8ohBVb1OMjxLwGCvjTikrsBOiA6fNyCrm8V1rP93iVPpwaE+gO0SsWmPiXB+jikdf6SizrT5qKasx5j8ABbHpFTx+vFXp9EnYQmLx02h1QTTrl6eDqxLnGjporxl3NL3agEvXdT0WmEost648sQOYAeJS9Q7bfUVoMGnjo4AZdUMQku50McDcMWcBPvr0SzbTAFDfvJqwLzgxwATnCgnp4wDl6Aa+Ax283gghmj+vj7feE2KBBRMW3FzOpLOADl0Isb5587h/U4gGvkt5v60Z1VLG8BhYjbzRwyQZemwAd6cCR5/XFWLYZRIMpX39AR0tjaGGiGzLVyhse5C9RKC6ai42ppWPKiBagOvaYk8lO7DajerabOZP46Lby5wKjw1HCRx7p9sVMOWGzb/vA1hwiWc6jm3MvQDTogQkiqIhJV0nBQBTU+3okKCFDy9WwferkHjtxib7t3xIUQtHxnIwtx4mpg26/HfwVNVDb4oI9RHmx5WGelRVlrtiw43zboCLaxv46AZeB3IlTkwouebTr1y2NjSpHz68WNFjHvupy3q8TFn3Hos2IAk4Ju5dCo8B3wP7VPr/FGaKiG+T+v+TQqIrOqMTL1VdWV1DdmcbO8KXBz6esmYWYKPwDL5b5FA1a0hwapHiom0r/cKaoqr+27/XcrS5UwSMbQAAAABJRU5ErkJggg==)](https://deepwiki.com/yakhyo/face-parsing)


> [!NOTE]
> **December 2026:** v2 weights label left and right brows, eyes and ears correctly, and SegFormer-B0, SegFormer-B1 and SegFormer-B2 weights are released. See [Download weights](#download-weights-click-to-download).

> [!TIP]  
> The models and functionality in this repository are **integrated into [UniFace](https://github.com/yakhyo/uniface)**, a unified face analysis library for Python.  
> [![PyPI Version](https://img.shields.io/pypi/v/uniface.svg)](https://pypi.org/project/uniface/) [![GitHub Stars](https://img.shields.io/github/stars/yakhyo/uniface)](https://github.com/yakhyo/uniface/stargazers) [![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)


<!--
<h5 align="center"> If you like our project, please give us a star ⭐ on GitHub for the latest updates.</h5>
-->

This is a face parsing model for high-precision facial feature segmentation based on [BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation](https://arxiv.org/abs/1808.00897). This model accurately segments various facial components such as the eyes, nose, mouth, and the contour of the face from images. This repo provides a different training & inference code and new backbone model has been added.

The repo also trains and releases [SegFormer](https://arxiv.org/abs/2105.15203) B0, B1 and B2 for face parsing. SegFormer-B2 is the most accurate model here, SegFormer-B1 comes close at half its size, and SegFormer-B0 is smaller than both ResNets and still more accurate, see [Model Performance](#model-performance).

<div align="center">
  <img src="assets/results/slideshow_segformer_b2.avif" width="100%" alt="Five portraits, one after another, each shown next to its SegFormer-B2 face parsing result">
  <img src="assets/results/slideshow_segformer_b0.avif" width="100%" alt="Five portraits, one after another, each shown next to its SegFormer-B0 face parsing result">
</div>

<details>
<summary>The same portraits with BiSeNet ResNet34 and ResNet18</summary>
<br>

<img src="assets/results/slideshow.avif" width="100%" alt="Five portraits, one after another, each shown next to its BiSeNet ResNet-34 face parsing result">
<img src="assets/results/slideshow_resnet18.avif" width="100%" alt="Five portraits, one after another, each shown next to its BiSeNet ResNet-18 face parsing result">
</details>

<img src="assets/results/bisenet_vs_segformer.jpg" width="100%" alt="Five portraits parsed by BiSeNet ResNet18 v2, ResNet34 v2, SegFormer-B0, SegFormer-B1 and SegFormer-B2">

## Installation

To get started with the Face Parsing Model, clone this repository and install the required dependencies (Python 3.11 or newer):

```bash
git clone https://github.com/yakhyo/face-parsing.git
cd face-parsing
pip install -r requirements.txt
```

## Dataset

The models are trained on [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ): 30,000 face images with hand-drawn masks for 18 face parts.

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

| Model         | Parameters | PyTorch (.pt) | ONNX   | LaPa F1 |
| ------------- | ---------- | ------------- | ------ | ------- |
| ResNet18 (v2) | 13.3M      | 53 MB         | 53 MB  | 74.7    |
| ResNet34 (v2) | 23.4M      | 94 MB         | 94 MB  | 75.0    |
| SegFormer-B0  | 3.7M       | 15 MB         | 16 MB  | 75.9    |
| SegFormer-B1  | 13.7M      | 55 MB         | 56 MB  | 77.1    |
| SegFormer-B2  | 27.4M      | 110 MB        | 111 MB | 77.8    |

LaPa F1 is the mean F1 over brows, eyes, nose, lips and mouth on the 2,000 LaPa test images, which none of the models was trained on (see [LaPa Evaluation](#lapa-evaluation)).

<details>
<summary>More LaPa results: v1 and v2, F1 per face part, sample predictions</summary>
<br>

v1 scores lower only because it mixes up left and right.

<img src="assets/results/lapa_f1.png" width="100%" alt="Bar chart of mean F1 on LaPa: ResNet18 v1 69.7, v2 74.7; ResNet34 v1 67.7, v2 75.0; SegFormer-B0 75.9, SegFormer-B1 77.1, SegFormer-B2 77.8">
<img src="assets/results/lapa_f1_per_part.png" width="100%" alt="Heatmap of F1 on LaPa for each face part and model: v1 scores 52 to 66 on the left and right brows and eyes, where v2 and SegFormer score 70 to 75; nose, lips and mouth are close for all models">
<img src="assets/results/lapa_samples.jpg" width="100%" alt="Five LaPa test images with the LaPa label and the predictions of ResNet18 v2, ResNet34 v2, SegFormer-B0, SegFormer-B1 and SegFormer-B2">
</details>

## Usage

#### Download weights (click to download):

| Model | PT | ONNX |
| ----- | -- | ---- |
| SegFormer-B2 | [segformer_b2.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b2.pt) | [segformer_b2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b2.onnx) |
| SegFormer-B1 | [segformer_b1.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b1.pt) | [segformer_b1.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b1.onnx) |
| SegFormer-B0 | [segformer_b0.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b0.pt) | [segformer_b0.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b0.onnx) |
| ResNet18 | [resnet18_v2.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.pt) | [resnet18_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx) |
| ResNet34 | [resnet34_v2.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34_v2.pt) | [resnet34_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34_v2.onnx) |

Or download the one you need into `weights/`:

```bash
wget -P weights https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b2.pt
```

<details>
<summary>v1 weights (older, not recommended)</summary>
<br>

| Model | PT | ONNX |
| ----- | -- | ---- |
| ResNet18 v1 | [resnet18.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.pt) | [resnet18.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx) |
| ResNet34 v1 | [resnet34.pt](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34.pt) | [resnet34.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34.onnx) |

v1 stays in the release so existing links and older UniFace versions keep working. Use v2 for anything new.
</details>

The v2 ResNet weights (December 2026) are v1 fine-tuned with the corrected horizontal flip from [#4](https://github.com/yakhyo/face-parsing/pull/4): v1 often labels both brows, both eyes or both ears as the left one, v2 labels each side correctly.

<details>
<summary>v1 and v2 side by side (ResNet34, then ResNet18)</summary>
<br>

<img src="assets/results/compare.avif" width="100%" alt="BiSeNet ResNet-34 face parsing, v1 and v2 side by side on five portraits: v1 gives both eyes, brows and ears the left colour, v2 gives each side its own">
<img src="assets/results/compare_resnet18.avif" width="100%" alt="BiSeNet ResNet-18 face parsing, v1 and v2 side by side on five portraits: v1 gives both eyes, brows and ears the left colour, v2 gives each side its own">
</details>

### Training

Before training, make sure you have prepared your dataset according to the [Dataset](#dataset) section.

Each model's training recipe is in [config.py](config.py), chosen with `--backbone`. `--batch-size`, `--epochs` and `--lr-start` override it, and `python train.py --help` lists every option.

```bash
# ResNet18 with its default recipe
python train.py --data-root /path/to/dataset

# ResNet34 with a different batch size and number of epochs
python train.py --data-root /path/to/dataset --backbone resnet34 --batch-size 8 --epochs 200
```

Checkpoints, the final model and `train.log` go to `--output-dir` (default `runs/`). `--init-weights weights/resnet34_v2.pt` starts from existing weights, for example to fine-tune.

Several GPUs train one model with `torchrun`, where `--batch-size` is the total over all GPUs:

```bash
torchrun --standalone --nproc_per_node=2 train.py --data-root /path/to/dataset --backbone segformer_b2 --batch-size 16
```

If it hangs before the first step on GPUs attached to different CPUs, set `NCCL_P2P_DISABLE=1`.

#### SegFormer

SegFormer-B0, B1 and B2 start from NVIDIA's ImageNet-pretrained MiT encoders. Download them from this repo's [release](https://github.com/yakhyo/face-parsing/releases/tag/weights) into `weights/`, where `train.py` loads them for `--backbone segformer_b0`, `segformer_b1` and `segformer_b2`:

```bash
wget -P weights https://github.com/yakhyo/face-parsing/releases/download/weights/mit_b0.pt
wget -P weights https://github.com/yakhyo/face-parsing/releases/download/weights/mit_b1.pt
wget -P weights https://github.com/yakhyo/face-parsing/releases/download/weights/mit_b2.pt

python train.py --data-root /path/to/dataset --backbone segformer_b0
```

The released SegFormer-B1 was trained on two GPUs, 100 epochs at a total batch size of 64:

```bash
torchrun --standalone --nproc_per_node=2 train.py --data-root /path/to/dataset --backbone segformer_b1 --batch-size 64 --lr-start 1.2e-4
```

### PyTorch Inference

`--input` takes one image or a folder of images, and `--model` must match the weights:

```bash
# one image with ResNet18
python inference.py --model resnet18 --weight ./weights/resnet18_v2.pt --input ./assets/inputs/woman_red_hair.jpg --output ./results

# a folder of images with SegFormer-B2
python inference.py --model segformer_b2 --weight ./weights/segformer_b2.pt --input ./assets/inputs --output ./results
```

### LaPa Evaluation

[LaPa](https://github.com/JDAI-CV/lapa-dataset) is a face parsing dataset that none of these models is trained on. Download and extract it, then evaluate on its 2,000 test images:

```bash
python lapa_evaluation.py --model resnet18 --weight ./weights/resnet18_v2.pt --data-root /path/to/LaPa
```

Our 19 classes are mapped onto LaPa's 11, and only the inner face parts (brows, eyes, nose, lips and mouth) are scored. The results are in [Model Performance](#model-performance).

### ONNX Export

The released weights already come as ONNX files. To convert weights you trained yourself:

```bash
python onnx_export.py --model resnet18 --weight ./runs/resnet18.pt
```

This writes the ONNX file next to the PyTorch one (here `runs/resnet18.onnx`). All models have the same input and output (`input`: N×3×512×512, `output`: N×19×512×512).

### ONNX Inference

Any of the ONNX files runs with the same command:

```bash
python onnx_inference.py --model ./weights/resnet18_v2.onnx --input ./assets/inputs --output ./results
```

## Acknowledged By

- The [facefusion/facefusion](https://github.com/facefusion/facefusion) (with over 20k stars) uses the main face-parsing module from this repository.
- The [FermatResearch/BiSeNet-Cog](https://github.com/FermatResearch/BiSeNet-Cog) provides a Cog implementation for containerized deployment of this BiSeNet model.

## License

The code is under the [MIT license](LICENSE). The released weights were trained on [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ), which is for non-commercial research only, and the SegFormer weights also start from NVIDIA's MiT weights, which are for non-commercial use only ([NVIDIA Source Code License](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)).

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

The SegFormer models follow [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203) (Xie et al., NeurIPS 2021).

<!--
## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yakhyo/face-parsing&type=Date)](https://star-history.com/#yakhyo/face-parsing&Date)
-->



