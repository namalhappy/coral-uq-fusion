# Original archive audit

The collected code/results ZIP contains 16 Python scripts and 87 research text artifacts (103 original entries whose SHA-256 hashes matched the supplied collection manifest).

The full original 276-tile partition contains 220 training, 28 validation and 28 test tiles. The test identifiers match the original master manifest.

| Method | Archived test mIoU | Archived pixel accuracy |
|---|---:|---:|
| ResNet34 | 0.8028611103 | 0.9006188950 |
| DINOv3 | 0.7898469658 | 0.8911961304 |
| Equal fusion | 0.8116173927 | 0.9045723711 |
| UQ fusion | 0.8120087452 | 0.9048657188 |
| Class-aware gate | 0.8090380918 | 0.9033060415 |

Master evaluation: 7,295,099 evaluated pixels and 44,933 ignored pixels; checkpoint epochs 44 (ResNet34), 11 (DINOv3), 1 (gate).

Original SHA-256 targets:
- ResNet34: 54b50dfadf0a2302eef349fea739c361a0ff836ad98d1a952a6e1c4e82d58144
- DINOv3: b63bc3f20fc3272bd53ba2ef86dea2aa78e493d572ddd195376448a63b5aae69
- Gate: 3aa295e135f0e13de8c582c5508a87edbea1df88459c91cb499cd1c63f935f4f

These are archived outputs, not fresh inference results. Figures 03–06 regenerated from the archived numerical CSVs. Figure 08 cannot yet run because the ranked ablation summary is absent and E11 has only a partial training history. Figure 02 supporting script references a legacy layout; Figure 07 needs imagery and prediction arrays. The environment snapshot is incomplete. Original checkpoint bytes, imagery, permissions and fresh inference remain unverified.
