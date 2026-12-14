# Release audit — 2026-12-14

Both local verification reports returned PASS.

- 1,530/1,530 research file SHA-256 checks against collection manifests; four ZIP CRC checks passed; no errors.
- Three main checkpoint hashes exactly match the original evaluation manifest.
- Original partition: 220 train, 28 validation, 28 test.
- Cached prediction audit: 7,295,099 valid and 44,933 ignored pixels. All 15 comparisons (five models, three metrics) passed absolute tolerance 0.0005.

| Model | Original mIoU | Recomputed from float16 probabilities |
|---|---:|---:|
| ResNet34 | 0.8028611102549453 | 0.8028625958467165 |
| DINOv3 | 0.7898469658202099 | 0.7898431685624634 |
| Equal fusion | 0.8116173926729081 | 0.811608817232861 |
| UQ fusion | 0.8120087452038557 | 0.8120092926185482 |
| Class-aware gate | 0.8090380917774641 | 0.8090338726353311 |

## Staged archive SHA-256

- 01_coral_code_and_results.zip: 5b992f09f7d6bb7b2cf4fd1c7b2267527e38c250859b850abd20111813e8af05
- 02_coral_selected_dataset.zip: d0a9019a4bbdd3796795c02d1d10c12174fbefc538521b7ea73eef06aa457873
- 03_coral_model_checkpoints.zip: 0416510488ddb8250ca9f63103d0a9478168fa3f75fa548da4efec304ceb6855
- 04_coral_test_predictions.zip: b0490b7e28e7101c58516d0802c1cb57dea0ad7f4d7a6e8a176c7557f9418f31

These findings demonstrate archived-result reproducibility and integrity, not fresh inference or retraining equivalence. Dataset rights, upstream checkpoint redistribution terms, exact original dependencies and fresh inference remain pending.
