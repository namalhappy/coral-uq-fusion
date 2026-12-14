# Coral UQ Fusion

Companion repository for **Uncertainty-Guided Fusion of a CNN and a Self-Supervised Vision Foundation Model for UAV Coral-Reef Benthic Segmentation** (Ecological Informatics, ECOINF-D-26-03651).

Palika Wannawilai, Takashi Nakamura, Namal Rathnayake.

**Status: private release preparation.** Original analysis scripts, fixed split and archived numerical results have been imported. Dataset and checkpoint archives are staged locally; integrity checks, redistribution permissions, exact environment recovery and fresh inference remain pending. No DOI has been assigned.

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

These are manuscript targets, not independently reproduced release results.

## Release

See [release checklist](docs/release-checklist.md) and [dataset documentation](data/README.md). Exact execution commands and permanent archive links will be supplied after verification. Redistribution of imagery, annotations and third-party weights requires appropriate permissions. License selection is pending author approval.
