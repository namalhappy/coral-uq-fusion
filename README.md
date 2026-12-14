# Coral UQ Fusion

Companion repository for **Uncertainty-Guided Fusion of a CNN and a Self-Supervised Vision Foundation Model for UAV Coral-Reef Benthic Segmentation** (Ecological Informatics, ECOINF-D-26-03651).

Palika Wannawilai, Takashi Nakamura, Namal Rathnayake.

**Status: private release preparation.** Original analysis scripts, fixed split and archived numerical results have been imported. Dataset and checkpoint archives passed integrity checks; frozen-checkpoint GPU inference and cached headline metrics have been reproduced. Redistribution permissions, remaining figure/analysis verification are pending. Full reproduction environment exports are recorded under environment/. Zenodo draft DOI reserved by the depositor: 10.5281/zenodo.25198412 (not published or verified as publicly resolvable).

## Study

UAV RGB benthic segmentation near the Todoroki River estuary, Ishigaki Island, Japan, using U-Net–ResNet34, DINOv3-S/16, equal-probability fusion and predictive-entropy-guided fusion.

| Sampling zone | Train | Validation | Test |
|---|---:|---:|---:|
| Brown algae | 48 | 6 | 6 |
| Coral | 46 | 6 | 6 |
| Mixed | 126 | 16 | 16 |
| Total | 220 | 28 | 28 |

Preserve original tile IDs and split membership; counts alone are insufficient. Semantic mask labels: 0 Coral, 1 Brown algae, 2 Sand, 255 Ignore.

## Manuscript reference results

| Method | Test mIoU |
|---|---:|
| U-Net–ResNet34 | 0.8029 |
| DINOv3 | 0.7898 |
| Equal fusion | 0.8116 |
| UQ fusion | 0.8120 |

All four headline mIoUs were reproduced to four decimal places with the original checkpoints. See [fresh inference audit](docs/fresh-inference-20261214.md) and [archive audit](docs/release-verification-20261214.md).

## Release

See [release checklist](docs/release-checklist.md) and [dataset documentation](data/README.md). See the fresh inference audit for tested commands and direct package versions. The reserved Zenodo draft DOI is 10.5281/zenodo.25198412; public access remains pending. Redistribution of imagery, annotations and third-party weights requires appropriate permissions. License selection is pending author approval.
