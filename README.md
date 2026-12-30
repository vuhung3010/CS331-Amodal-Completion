# UIT CS331 · Open-world amodal completion

This project studies how to complete an object when part of it is hidden or
outside the image. It compares the original PD-MC pipeline, Surface-PMC and
[Shape-Aware](releases/shape-aware/README.md) on 2,565 targets.

| Method | How it completes the object |
| --- | --- |
| [PD-MC](#original-upstream-readme) | Progressively fills missing regions using the visible object and its surroundings. |
| [Surface-PMC](docs/SURFACE_ANNOTATED_FULL_RESULTS_20261114.md) | Ranks generated candidates by their appearance consistency with the visible object. |
| [Shape-Aware](releases/shape-aware/README.md) | Guides generation with a shape prediction, corrects visible RGB and selects among eight candidates by expected mask overlap. |

Shape-Aware produced **1,400 outputs**. Its largest appearance gain over
PD-MC was 2.65% on VGG feature similarity. The study required a 3% gain
on each of four metrics, so the result remains exploratory.

The general evaluator runs PD-MC and Surface-PMC. Shape-Aware includes
reference code, fitted parameters and recorded results. Its trained predictor
and dedicated GPU runtime are external.

[Method and source](releases/shape-aware/README.md) · [Benchmark results](results/README.md) · [Preference study](results/README.md#preference-study)

## Quick start

Use Python 3.12 on Linux or WSL. The CPU checks run without CUDA, benchmark
images or model weights. See the [setup guide](docs/GETTING_STARTED.md)
for environment requirements and GPU instructions.

```bash
git clone https://github.com/vuhung3010/CS331-Amodal-Completion.git
cd CS331-Amodal-Completion
python3.12 scripts/setup_cpu.py
source .venv-cpu/bin/activate
bash scripts/check.sh
```

The installer verifies exact dependency hashes and uses a dedicated `.venv-cpu`.
GitHub Actions runs the same offline suite and package build. Optional tests
requiring external artifacts or GPU packages skip in a CPU clone.

To work on a separate branch, run

```bash
git switch -c feature/my-change
```

| Next step | Guide |
| --- | --- |
| Contribute and open a PR | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Dataset, GPU provisioning and first experiment | [GETTING_STARTED.md](docs/GETTING_STARTED.md) |
| Experiment configuration and verification | [BENCHMARK_WORKFLOW.md](BENCHMARK_WORKFLOW.md) |
| GPU runtime details | [AMODAL_SLURM.md](AMODAL_SLURM.md) |
| Evaluation protocol and limits | [OPEN_WORLD_REPRODUCTION.md](OPEN_WORLD_REPRODUCTION.md) |
| Dependency locks | [requirements/README.md](requirements/README.md) |
| Research notes and code map | [docs/README.md](docs/README.md) |
| Published results, limitations and evidence checksums | [results/README.md](results/README.md) |

Datasets, checkpoints, caches and bulk native artifacts are external to Git.
Selected research reports and numerical evidence are tracked under `output/`,
indexed by `results/published-files.json`. Verify them with
`python scripts/verify_published_results.py`. The CPU environment is separate
from the pinned Python 3.10 / PyTorch 1.13.1 /
CUDA 11.7 GPU environment provisioned by `run_amodal_slurm.sh`. Keep the two
separate. Root `requirements.txt` and `install.sh` below belong to the original
release. The setup guide covers the maintained benchmark workflow.
The runner uses a pinned model checkout under its cache, so editing root
`main.py` alone does not change benchmark inference.

## Source and credits

This repository contains a publication snapshot of the UIT CS331 team project. The original PD-MC authors, project
team and maintainers of the bundled libraries retain credit for their work.
The upstream citation and bundled license files are preserved. A sandbox
credential in the bundled Diffusers tests has been removed. Those optional
staging tests read `HF_STAGING_TOKEN` from the environment.

## Original upstream README

The original authors' setup, usage and citation follow for reference.

## Amodal Completion via Progressive Mixed Context Diffusion (CVPR 2024)
### [Project Page](https://k8xu.github.io/amodal/) | [Paper](https://arxiv.org/pdf/2312.15540.pdf) | [arXiv](https://arxiv.org/abs/2312.15540) | [BibTeX](#citation)

[Katherine Xu](https://k8xu.github.io)$^{1}$, [Lingzhi Zhang](https://owenzlz.github.io)$^{2}$, [Jianbo Shi](https://www.cis.upenn.edu/~jshi)$^1$<br>
$^1$ University of Pennsylvania, $^2$ Adobe Inc.

![teaser](images/teaser.png)
Our method can recover the hidden pixels of objects in diverse images. Occluders may be co-occurring (a person on a surfboard), accidental (a cat in front of a microwave), the image boundary (giraffe), or a combination of these scenarios.
The pink outline indicates an occluder object.

We use pretrained diffusion inpainting models, and no additional training is required!


## 🚀 Updates
- Stay tuned for our code release!


## Table of Contents
* [Requirements](#requirements)
* [Setup](#setup)
* [Citation](#citation)


## Requirements
* Python 3.10
* Docker


## Setup

1. Clone this `amodal` repository, and run `cd Grounded-Segment-Anything`.

2. In the Dockerfile, change all instances of `/home/appuser` to your path for the `amodal` repository.

3. Run `make build-image`.

4. Start and attach to a docker container from the image `gsa:v0`. Then, navigate to the `amodal` repository.

5. Run `./install.sh` to finish setup and download model checkpoints.


## Dataset

1. Run `./download_dataset.sh` to download the COCO dataset.


## Usage

### Progressive Occlusion-aware Completion Pipeline

1. In `./main.sh`, modify `input_dir` to your folder path for the images.

2. Run `./main.sh`. You may need to use `chmod` to change the file permissions first.


## Citation

If you find our work useful, please cite our paper:
```
@inproceedings{xu2024amodal,
  title={Amodal completion via progressive mixed context diffusion},
  author={Xu, Katherine and Zhang, Lingzhi and Shi, Jianbo},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={9099--9109},
  year={2024}
}
```
