[![Documentation](https://img.shields.io/badge/Documentation-getferal.ai-lightgrey)](https://getferal.ai)
[![Colab](https://img.shields.io/badge/Run%20in-Colab-yellow.svg)](https://colab.research.google.com/drive/1wPe7MX3IiY3zsFkeTzLzHgynrtj-wXFP)
[![Website](https://img.shields.io/badge/Project%20Website-getferal.ai-blue)](https://getferal.ai)

# FERAL

FERAL is an open-source toolkit for supervised animal behavior segmentation that leverages state-of-the-art video-understanding models.

- No pose estimation
- Install and start training in 3 commands
- Scale a small set of manual labels to terabytes of video

## Quickest Start (Google Colab)

The easiest way to run FERAL is directly in your browser through Google Colab, but you'll need a Colab Pro subscription to access good GPUs. Good news: Colab Pro is free for academics with an institutional email.

[Open in Google Colab](https://colab.research.google.com/drive/1wPe7MX3IiY3zsFkeTzLzHgynrtj-wXFP)

> Use with an A100 or L4 GPU.

## Manual Installation

```
pip install feral
```

That's it. Now you should be able to run everything.

`pip install feral` accepts a range of dependency versions so it can share an environment with other tools. To get the exact versions we test with, install [`requirements.txt`](requirements.txt) first:

```
pip install -r requirements.txt
pip install feral
```

### System Requirements

- Preferably Linux. Windows should work too. We haven't tested on Mac.
- Python 3.10+
- PyTorch 2.6+ (with a compatible CUDA version)
- NVIDIA GPU with Ampere architecture or newer (compute capability 8.0+). 8 GB configurations are benchmarked below; 24+ GB gives more room for batch size. FERAL uses bfloat16 and flash attention, which require newer architectures.

> Historical V-JEPA experiments used PyTorch 2.4, but `pip install feral` requires PyTorch 2.6+ and may upgrade an older environment. Earlier releases can execute code from an untrusted checkpoint file.

> Older GPUs like V100 (Volta) and T4 (Turing) — including free Google Colab T4 instances — will **not** work. Supported GPUs include: A100, H100, A10, L4, L40, RTX 3000/4000/5000 series, and newer.

For 8 GB GPUs, start with:

```sh
feral train path/to/videos path/to/labels.json --mode lite --gradient-checkpointing --no-wandb
```

[Paper v2, Table 3](https://www.biorxiv.org/content/10.1101/2025.11.16.688666v2.full.pdf) benchmarks an RTX 3070 (8 GB): lite with gradient checkpointing trains at 1.82 chunks/s and runs inference at 7 chunks/s, with an estimated 24.2 hours for full CalMS21 training. These are measured recipe-specific rates, not guarantees for every dataset; Table 8 compares preset accuracy. Training stays on your own hardware with `--no-wandb` (initial model-weight downloads still require network access).

The Docker image uses PyTorch 2.11.0 / CUDA 12.8. The V-JEPA experiments used PyTorch 2.4 / CUDA 12.4. PyTorch is intentionally not pinned so existing GPU environments can keep a compatible build.

### Windows Notes

- `decord` and `triton-windows` are installed automatically. Windows GPU training has not been revalidated for this release.
- Triton must match your PyTorch minor version: 2.6 → 3.2, 2.7 → 3.3, 2.8 → 3.4, 2.9 → 3.5, 2.10 → 3.6. For example, with PyTorch 2.10 run `pip install "triton-windows>=3.6,<3.7"`. Unlike the other dependencies, it is not pinned because it follows the user-installed PyTorch build. See the [upstream compatibility table](https://github.com/triton-lang/triton-windows).
- **PyTorch 2.8-2.9 has a known bug on Windows** where `torch.compile` crashes with `OverflowError: Python int too large to convert to C long` ([pytorch#162430](https://github.com/pytorch/pytorch/issues/162430)). Use PyTorch 2.7 or 2.10+ to avoid this. See [issue #11](https://github.com/Skovorp/feral/issues/11) for details.

We've used RunPod extensively to run experiments. It's very easy to set up.

### Troubleshooting

- **AMD RDNA GPUs (ROCm): use PyTorch 2.13+** Older PyTorch ROCm builds have a LayerNorm backward bug on RDNA (wave32) GPUs, such as the RX 9070 XT, Radeon AI PRO R9700, and Radeon 8060S (Strix Halo), that can silently produce incorrect gradients even while training loss decreases. Upgrade to a compatible ROCm build of PyTorch 2.13+ for the upstream fix. See [PR #23](https://github.com/Skovorp/feral/pull/23) and the [upstream Strix Halo report](https://github.com/pytorch/pytorch/issues/183861) for details and hardware validation.

## Running FERAL

For every command, option, and public Python entry point, see the [full API documentation](https://www.getferal.ai/#api-docs). This README covers the core workflow.

The commands below are available in the published **1.0.6** release. Check your installation with `python -m pip show feral` and `feral --help`.

Check dependencies and GPU support before training:

```sh
feral doctor --json
```

This reports the environment and exits with code 0 when its checks pass, or 1 otherwise. It does not check whether a particular model fits in GPU memory. Dataset validation below does not require a GPU.

### 1. Re-encode Videos

FERAL needs videos in a format that supports random frame access, so we recommend re-encoding your videos with the provided tool. It will install FFmpeg if it doesn't find it on your system.

```
feral reencode path/to/videos path/for/reencoded/videos
```

### 2. Validate Your Dataset

```
feral validate path/to/videos path/to/labels.json
```

This checks the label JSON and that every video's frame count matches its labels, then prints a per-split summary of videos, labeled frames, and frames per class. Add `--json` to get a single JSON object for scripts; the exit code is 0 when the dataset is valid and 1 otherwise.

### 3. Start Training

```
feral train path/to/videos path/to/labels.json
```

For batch/HPC jobs, add `--no-wandb` to disable external logging and prompts, or `--public-wandb` to explicitly publish logs to the community project. Run `feral train --help` for preset, resolution, and gradient-checkpointing options. Training batch sizes are configured through `training.train_bs` and `training.val_bs` in the Python API or `train-config`; there is no training batch-size CLI flag.

Without either flag, this will prompt you about logging options — you can select what fits you. You'll be able to see per-epoch metrics either way. If you select W&B, you'll also get automatically generated ethograms, per-step loss, and system utilization info.

Training saves the best validation checkpoint to `checkpoints/{run_name}_best_checkpoint.pt`; without a validation split, it saves the last epoch. Predictions are written under `answers/` for the evaluation/inference splits present in `labels.json`.

Use `--output-dir path/to/new-run` to keep `checkpoints/`, `answers/`, and a `run.json` status/recipe record together. That directory must be new or empty; otherwise outputs use the current working directory.

**Checkpoint loading in published 1.0.6:** `--checkpoint PATH` is used for test/inference when no training split is present. A bug causes training runs to ignore it; it does not warm-start or resume training in that release.

**Unreleased fix in this checkout:** `--checkpoint PATH` now initializes training weights before compilation and EMA setup. Matching labels reuse the classifier; changed labels or class counts get a fresh classifier while retaining the shared model weights. The backbone and pooling architecture must match. Optimizer and schedule start fresh; this is not exact interrupted-run resume.

### 4. Training from a Config

If you don't want to run this in an interactive terminal, you can start training with:

```
feral train-config path/to/config.yaml
```

This requires a config in the same format as the packaged `feral/default_config.yaml`.

### 5. Inference

Run a saved model on a folder of videos:

```
feral infer path/to/checkpoint path/to/videos
```

Recent checkpoints contain their model configuration and class metadata. Old checkpoints without class metadata need the original label mapping:

```sh
feral infer old_checkpoint.pt path/to/videos --labels-json path/to/original_labels.json
```

For legacy checkpoints without an embedded configuration, inference uses historical defaults. Supply the original configuration through the Python API's `training_cfg` argument if it used different settings. Embedded checkpoint settings remain authoritative.

Use `--output predictions.json` to choose the output path (default: `inference_<folder>.json`), and `--save_embeddings path/to/embeddings` to also export per-frame attention-pooled embeddings as one `.npz` per video. `feral infer --help` lists batch size, worker count, compilation, resolution, and overlap presets.

### 6. Python API

```python
import feral

cfg = feral.apply_mode(feral.load_default_config(), "lite")
cfg["data"].update(prefix="path/to/videos", label_json="path/to/labels.json")
cfg["output_dir"] = "path/to/new-run"
cfg.pop("wandb", None)
feral.run_training(cfg)
```

## Example Datasets

FERAL has been validated on multiple datasets:

- **CalMS21** - mouse social interactions
- **MaBE** - multi-species benchmark (mice, beetles, ants, flies)
- **C. elegans** - locomotor states (forward/reverse/turn/pause)
- **Ooceraea biroi** - self vs. allogrooming and collective raids

Access details and converters are documented at [getferal.ai](https://getferal.ai).

## Citation

Please cite the [FERAL preprint](https://doi.org/10.1101/2025.11.16.688666); the [revised manuscript (v2)](https://www.biorxiv.org/content/10.1101/2025.11.16.688666v2) includes hardware and preset benchmarks.

## Authors

Peter Skovorodnikov<sup>&dagger;</sup> (Rockefeller University)
Jacopo Razzauti<sup>&dagger;</sup> (Vosshall Lab, Rockefeller University; Price Family Center for the Social Brain)

<sup>&dagger;</sup> Equal contribution
Contact: jacopo.razza@gmail.com | peter.skovorodnikov@gmail.com

---

*FERAL = Feature Extraction for Recognition of Animal Locomotion*
