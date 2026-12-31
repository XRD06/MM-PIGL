<p align="center">
  <img src="assets/header.svg" width="100%" alt="MM-PIGL · Optical × SAR · Oriented object detection">
</p>

<h2 align="center">Multimodal Phase-Informed Geometric Learning for Oriented Object Detection in Weakly Aligned Optical–SAR Imagery</h2>

<p align="center">
  <a href="#architecture"><b>Architecture</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/cool6boy/MM-PIGL/releases/tag/v1.0.0"><b>Weights ↓</b></a> &nbsp;·&nbsp;
  <a href="docs/training.md"><b>Training</b></a> &nbsp;·&nbsp;
  <a href="docs/zh.md"><b>简体中文</b></a>
</p>

A bridge can occupy slightly different pixels in an optical image and its SAR counterpart. **MM-PIGL** keeps both feature maps on their own grids and asks which nearby SAR locations are plausible matches for each optical query. A small residual branch uses the distribution of those matches to guide fusion. The detector predicts oriented boxes in optical coordinates.

## Architecture

[![MM-PIGL from paired optical and SAR tiles through the dual backbone, PMHA, neck and oriented detection head](assets/architecture.png)](assets/architecture.png)

The two streams exchange information through cross-modal Mamba blocks. At P3, P4 and P5, **phase-informed multi-hypothesis aggregation (PMHA)** adds a correction to area-attention fusion. A shared neck combines the three scales before the oriented detection head.

| Follow the signal | Implementation | Role |
| --- | --- | --- |
| **01** · Optical and SAR | [Paired reader](pigl/data.py) · [Augmentation](pigl/augment.py) | Match tiles by stem and apply the same spatial transform to both. |
| **02** · Dual backbone | [Model graph](configs/mm-pigl.yaml) · [CMIM](pigl/cmim.py) | Encode each modality and exchange information across streams. |
| **03** · Local hypotheses | [Radon–FFT](pigl/matching.py) · [PMHA](pigl/pmha.py) | Score valid offsets, summarize uncertainty and gate the correction. |
| **04** · Detection | [Fusion](pigl/fusion.py) · [Model](pigl/model.py) | Pass the fused feature pyramid to the oriented box head. |
| **05** · Supervision | [TFLM](pigl/loss.py) · [GARR](pigl/geometry.py) | Modulate regression over time and penalize center and shape errors during main training. |

### How PMHA uses phase

[![PMHA detail with optical queries, SAR candidate neighborhoods, eight-direction Radon projections and a gated residual adapter](assets/pmha.png)](assets/pmha.png)

The phase comes from the first non-DC Fourier coefficient of local Radon projections of **learned features**. The input SAR tile needs no complex sensor phase. Each query produces a distribution over candidate offsets. PMHA summarizes its mean, spread, peak, entropy, center mass and top-two gap. The adapter combines **64 content channels, 8 spatial channels and 8 gated phase channels**. Only the hint maps are resized.

<details>
<summary><b>Explore the three feature levels</b></summary>

| Level | Backbone stride | Phase pooling | Local window | Offset radius | Graph node |
| --- | ---: | ---: | ---: | ---: | ---: |
| P3 | 8 | 2 | 5 × 5 | 2 | 32 |
| P4 | 16 | 1 | 5 × 5 | 2 | 33 |
| P5 | 32 | 1 | 3 × 3 | 1 | 34 |

The radius is measured on the descriptor grid. Pooling at P3 reduces the cost of matching while the content and spatial features keep their original resolution. See [the level specifications](pigl/pmha.py).

</details>

### Training supervision

[![Training-only branches showing truncated fractional-order modulation and geometry-aware regression](assets/supervision.png)](assets/supervision.png)

**TFLM** uses the current batch and five preceding batch summaries to modulate the regression loss. **GARR** describes each box as a Gaussian and measures center and covariance errors in a coordinate system normalized by the target box.

Both terms are active in the main training objective. The final 29 epochs keep PMHA and switch regression to plain ProbIoU. See the [two-stage recipe](docs/training.md) and [configuration](configs/training.yaml).

## Quick start

Use a clean Python 3.11–3.13 environment. Install a matching PyTorch build for your hardware first if needed. The portable PyTorch scan supports a CPU check. For a full GPU run, see [CUDA setup](docs/training.md#cuda-setup).

```bash
git clone https://github.com/cool6boy/MM-PIGL.git
cd MM-PIGL
python -m pip install -r requirements.txt
python download_weights.py
```

The [single checkpoint](https://github.com/cool6boy/MM-PIGL/releases/download/v1.0.0/mm-pigl.safetensors) is the validation-selected EMA from refinement initialized at epoch 271. The downloader checks its SHA-256 before placing it at `weights/mm-pigl.safetensors`. It contains model tensors only.

### Prepare M4-SAR

Obtain the paired dataset from the [M4-SAR project](https://github.com/wchao0601/M4-SAR). Point `--data` at the directory containing both modalities. Evaluation only needs the requested split.

```text
M4-SAR/
├── optical/
│   ├── images/test/0001.jpg
│   └── labels/test/0001.txt
└── sar/
    └── images/test/0001.jpg
```

Use matching 512 × 512 tiles and one optical annotation file per pair. Each line contains `class x1 y1 x2 y2 x3 y3 x4 y4` with normalized vertices in perimeter order. Use an empty file for a background tile. The class order is `bridge, harbor, oil_tank, playground, airport, wind_turbine`, indexed from zero.

### Re-evaluate the checkpoint

```bash
# Check a single pair on CPU
python evaluate.py --data /path/to/M4-SAR --device cpu --limit 1

# Evaluate the complete held-out split
python evaluate.py --data /path/to/M4-SAR --split test --device cuda:0 --batch 1
```

The reader pairs files within a single split and drops both images when an annotation is invalid. Native rectangular batching pads a square 512-pixel tile to **544 × 544**. The validator uses FP32 inference, confidence 0.001, rotated NMS at 0.7, up to 300 detections and ProbIoU matching. Metrics print locally.

<details>
<summary><b>Check the implementation without downloading data</b></summary>

```bash
python -m unittest discover -s tests -v
```

The tests create temporary tiles, check optical/SAR channel order and padding, exercise invalid-label filtering, and run a forward and backward pass for each stage with a strict checkpoint reload between them.

</details>

## Credits

The detector builds on [M4-SAR / E2E-OSDet](https://github.com/wchao0601/M4-SAR) and [Ultralytics](https://github.com/ultralytics/ultralytics). The illustrations are selected method panels from Figures 2–4 of the MM-PIGL manuscript. See [license](LICENSE) and [source acknowledgments](docs/credits.md).
