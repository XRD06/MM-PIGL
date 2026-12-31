# Source acknowledgments

[MM-PIGL](../README.md) uses the paired optical–SAR detector from [M4-SAR / E2E-OSDet](https://github.com/wchao0601/M4-SAR) as its starting point. The released graph retains the filter augmentation, cross-modal Mamba interaction, area-attention fusion and oriented head. The phase-informed branch, temporal modulation and geometry-aware loss are implemented in this repository.

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) provides the detection blocks, assignment, validation and data interfaces. The adapted code uses the [AGPL-3.0 license](../LICENSE) from the source tree.
- The selective scan follows the M4-SAR integration of [Mamba](https://github.com/state-spaces/mamba) and STTrack. See the upstream [Mamba license](LICENSE-Mamba) and [STTrack license](LICENSE-STTrack).
- The method panels are drawn from the MM-PIGL manuscript. Input imagery shown in the diagrams originates from M4-SAR. Please follow the dataset provider's terms when obtaining and using the data.
