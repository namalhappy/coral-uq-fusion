# Fresh inference verification — 2026-12-14

PASS: all eight manifest consistency checks and all fifteen headline metric comparisons passed on an NVIDIA GeForce RTX 5090, Python 3.11.18, PyTorch 2.9.1+cu128, CUDA 12.8. Original checkpoints and held-out test IDs were preserved. The manifest comparison named prediction_cache_used means equality to the reference flag (false), not that cached predictions were used.

| Model | Fresh pixel accuracy | Fresh mIoU | Fresh mDice |
|---|---:|---:|---:|
| ResNet34 | 0.9006182095678208 | 0.8028594247300113 | 0.8889988335963558 |
| DINOv3 | 0.8911700855601823 | 0.7897941167742228 | 0.8808214999729937 |
| Equal fusion | 0.9045718228087103 | 0.8116130546015677 | 0.8946298353190265 |
| UQ fusion | 0.9048768220965884 | 0.8120269641395209 | 0.894883316373028 |
| Class-aware gate | 0.903295075227903 | 0.8090155153860539 | 0.8929885088831307 |

Maximum absolute mIoU error: 0.000052849045987013454; acceptance tolerance: 0.0005. Main manuscript mIoUs agree at four decimal places. This is frozen-checkpoint inference reproduction, not independent retraining, verification of all uncertainty metrics, or recovery of the original training environment.

## Reproduction environment

See requirements-reproduction.txt for the direct tested package versions (not a complete transitive lock). Install PyTorch and torchvision using the CUDA 12.8 wheel index. Capture the full pip freeze and conda environment export from the successful run for release.

From the repository root, with the exact verified dataset and checkpoint archives in the parent staging directory:

    python Codes/verify_fresh_inference.py --probe
    python Codes/verify_fresh_inference.py --staging ..

The runner writes an isolated workspace and audit report; archived results are not overwritten.
