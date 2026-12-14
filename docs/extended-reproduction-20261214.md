# Extended reproduction audit — 2026-12-14

The fresh-inference run was compared with the original archived results across 12 numerical tables (209 rows). All five computational figure scripts (Figures 3–7) ran without errors. The audit was designed to report differences for review rather than use one threshold across all units.

| Quantity | Maximum absolute difference |
|---|---:|
| Overall mIoU | 0.0000528490 |
| Class IoU | 0.0000930697 |
| Class recall | 0.0003095786 |
| AUROC | 0.0000448422 |
| AUPRC | 0.0002308002 |
| Oracle recall | 0.0002425564 |
| Boundary/interior accuracy | 0.0000480373 |
| Uncertainty decile error rate | 0.0003289884 |
| Individual image mIoU | 0.0007053543 |
| Confusion matrix row percentage (percentage points) | 0.0317238227 |
| Entropy increase (percentage points) | 0.0752538879 |

Ground-truth class counts, per-image valid/ignored and boundary/interior pixel counts, and decile sample counts matched exactly. The comparison supports numerical agreement, not bitwise equivalence. The original headline tolerance was not extended retrospectively to individual image metrics.

Figure 7 initially selected CO_tile_0004 instead of the original CO_tile_0019 because its representative-case selection depended on numerical ranking. The original selection is BA_tile_0025, CO_tile_0019, MX_tile_0086. The plotting script now explicitly fixes those three original IDs, with per-run metrics retained for annotation. Rerun and verify the selection before release. Visual equivalence of rendered figures has not been inspected. Figures 1–2 source and redistribution review remain outstanding. Figure 8 and E11 are exploratory and not in the revised manuscript.

Do not publish archives containing personal paths, original private metadata, or third-party assets without review. The reserved DOI remains unpublished.
