# Reproducing the two training stages

[Project home](../README.md) · [Model graph](../configs/mm-pigl.yaml) · [Stage parameters](../configs/training.yaml) · [Training loop](../train.py)

## CUDA setup

Use Linux and two CUDA GPUs for the reference recipe. Install PyTorch 2.8.0 and torchvision 0.23.0 for your driver, then install the project requirements. The original run used a custom CUDA selective scan. The release also includes a portable reference implementation for small inference checks.

For training, install a compatible `selective_scan_cuda_core` extension from M4-SAR or the `selective_scan_cuda` extension from Mamba. For example, with the CUDA toolkit, compiler and PyTorch already installed in a clean Linux environment, run these commands from the project root.

```bash
python -m pip install -r requirements.txt
python -m pip install ninja packaging wheel
python -m pip install --no-build-isolation mamba-ssm==2.2.4
python -c "import torch; from pigl.cmim import selective_scan_cuda as scan; assert torch.cuda.is_available() and scan is not None; print(scan.__name__)"
```

The extension must match the CUDA and PyTorch versions in the active environment. If compiling from the [M4-SAR source](https://github.com/wchao0601/M4-SAR), use its `STTrack/mamba_install/selective_scan` directory. FlashAttention is optional. The attention block can use PyTorch scaled dot-product attention.

## Dataset

Use the [paired layout](../README.md#prepare-m4-sar) with `train` and `val` sibling directories in both image trees and the optical label tree. Training reads these splits only. The two stages take separate, new output directories.

## 1 · Main training

```bash
torchrun --standalone --nproc_per_node=2 train.py --stage main --data /path/to/M4-SAR --output runs/main
```

The shared layers and PMHA layers use separate seeded initializations. The global batch of 64 is split evenly across processes. Each rank keeps its own five-batch TFLM history. The GARR coefficient is zero for epochs 1–10, increases linearly to 0.25 by epoch 20 and stays there for the remainder of this stage.

The learning rate follows the first **271 epochs of a 300-epoch linear schedule**. The stage saves the EMA at this boundary as `runs/main/epoch271.safetensors`. This local intermediate state is needed only for training.

## 2 · Late-stage refinement

```bash
torchrun --standalone --nproc_per_node=2 train.py --stage refine --data /path/to/M4-SAR --init runs/main/epoch271.safetensors --output runs/refine
```

The model loads every parameter and buffer strictly. A new optimizer and scheduler run for 29 epochs. PMHA remains trainable. Box regression uses ProbIoU with TFLM and GARR disabled. Mosaic is off and geometric augmentation is reduced.

| Setting | Main | Refinement |
| --- | ---: | ---: |
| Epochs executed | 271 | 29 |
| SGD learning rate | 0.01 | 0.0007 |
| Final LR multiplier for the schedule | 0.01 | 0.2 |
| Momentum after warmup | 0.9 | 0.937 |
| Box / class / DFL gains | 7.5 / 0.5 / 1.5 | 8 / 0.5 / 1.7 |
| Translation / scale | 0.1 / 0.5 | 0.03 / 0.1 |

Validation selects the refinement EMA using the OBB validator's fitness function. The best state is saved in half precision. Evaluation restores it to FP32.

```bash
python evaluate.py --data /path/to/M4-SAR --weights runs/refine/best.safetensors --split test --device cuda:0
```

## Reproducibility notes

The code preserves the model graph, stage boundary and loss arithmetic. CUDA kernels, GPU count, library versions, data order and worker scheduling can change the training trajectory. This release was checked with CPU inference and small synthetic optimization steps. Full multi-GPU retraining has not been rerun with this packaged entry point.

To evaluate the released checkpoint directly, use the [quick start](../README.md#quick-start). No training files are needed.
