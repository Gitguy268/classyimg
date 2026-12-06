<div align="center">

# ClassyImg

Rank an image against any labels you type, with a tuned SigLIP 2.

[![CI](https://github.com/Gitguy268/classyimg/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/classyimg/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/ClassyImg)

</div>

ClassyImg ranks an image against candidate labels supplied at prediction time. The checkpoint contains 768 learned feature gains for a frozen SigLIP 2 backbone. You can change the candidate labels between images. Each returned score is a softmax share across the supplied labels, so the scores change when the candidate set changes.

## Weights

The trained gains are small enough to ship in `weights/classyimg.json`. They are also on [Hugging Face](https://huggingface.co/Lucasgitguy-co/ClassyImg), with [GGUF](https://huggingface.co/Lucasgitguy-co/ClassyImg-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/ClassyImg-MLX) versions.

## Classify an image

Use Python 3.12. From the project directory, create an environment and install the dependencies.

```sh
python3.12 -m venv "$HOME/.venvs/classyimg"
source "$HOME/.venvs/classyimg/bin/activate"
python -m pip install -r requirements.txt
python -m classyimg photo.jpg "red fox" "raccoon" "domestic cat"
```

The default checkpoint is `weights/classyimg.json`. Use `--checkpoint PATH` for another ClassyImg run or `--base` for the pretrained baseline. The first run downloads the pinned SigLIP 2 weights to the Hugging Face cache. Set `HF_HOME` to choose another cache directory. The CLI uses CUDA when available and otherwise uses the CPU. On Apple silicon, `--device mps` selects Metal explicitly.

## Document images

```sh
python -m classyimg page.png invoice receipt menu --document
```

Document mode runs IBM Granite Docling on the page and decodes up to 2,048 new tokens of DocLang. ClassyImg strips markup and doubles the relative odds of any candidate whose full label appears in the extracted text. This fixed text-matching rule is most useful for category names printed on a page. A paraphrase or OCR error can miss a match. The Granite weights download on the first document run. The single 5.37 GB Granite weight file exceeds the FAT32 file limit. Keep the Hugging Face cache on an APFS or exFAT volume if your SD card uses FAT32. Supply a rendered page image for a PDF.

## Train on Modal

From the project directory, with an authenticated Modal CLI, run:

```sh
python -m pip install modal==1.6.4
modal run modal_train.py
```

The job requests one L4 GPU with a 30-minute execution timeout. It downloads the pinned public CIFAR-100 dataset and SigLIP 2 weights inside Modal. Training fits bounded per-dimension gains by minimizing cross-entropy against text embeddings. The seeded split uses 80 classes for training and holds 20 entire classes out for evaluation. By default the job fits 2,560 training images and evaluates 640 images from the official test split, ranking all 20 unseen candidates for every evaluation image. The class holdout applies to the ClassyImg adaptation stage. SigLIP 2 has its own pretraining data.

Once complete, the job stores its checkpoint and metrics in `classyimg-runs` at `runs/<run-id>/classyimg.json` and copies them into `weights/classyimg.json` beside the project. If the local download is interrupted after the checkpoint is committed, use `modal volume ls classyimg-runs runs` to find the run, then `modal volume get classyimg-runs runs/<run-id>/classyimg.json ./recovered.json`.

For a local training run, use `python -m classyimg.train --help`. The checkpoint records the exact fitted and evaluated classes, image counts, device, model revision, and baseline and adapted top-1/top-5 scores.

## Included checkpoint

The bundled checkpoint was trained locally on CPU with the same class split and sample counts as the default Modal job. The evaluation ranks the 20 held-out CIFAR-100 categories on 640 images.

| Model | Top-1 | Top-5 |
| --- | ---: | ---: |
| Pretrained SigLIP 2 | 89.22% | 99.38% |
| ClassyImg | 90.16% | 98.91% |

## Sources

- Visual and text encoders from [Google SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224).
- Page transcription from [IBM Granite Docling v2 2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b).
- Adaptation and evaluation images from [CIFAR-100](https://huggingface.co/datasets/uoft-cs/cifar100).
