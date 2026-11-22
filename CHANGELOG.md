# Changelog

## 2026-11-20

| Team suggestion | Decision | Evidence / change |
|---|---|---|
| Reduce N from 8192 to 4096 | **Rejected** | A 4096-degree context has fewer than the required 128-bit coefficient budget for this circuit. The project remains at N=8192, explicitly gated by `reduce_poly_modulus_degree`. |
| SIMD packing of all windows | **Accepted, corrected scope** | The 64 windows x 49 kernel entries = 3,136 of 4,096 slots fit in one ciphertext at N=8192. Four channels are packed; no separate four-ciphertext claim is retained. |
| Conv+BatchNorm folding | **Rejected / not applicable** | The model has no BatchNorm, so no BN folding was added. The existing AvgPool-to-FC1 folding remains and is unit-tested to 1e-6. |
| Halevi-Shoup diagonal matmul | **Modified** | TenSEAL's `mm` built-in is used; the server exposes `use_diagonal_linear_matmul` and reports that TenSEAL's implementation determines the exact internal rotation count. No false handwritten implementation or operation-count claim is made. |
| Four-model and three-seed comparison | **Partially added** | ReLU/maxpool and square/avgpool baselines remain; seed tuple 42,43,44 exists. Polynomial activation module and reproducible training hooks were added. Full multi-seed retraining requires compute. |
| Class-weighted loss / AdamW | **Added behind flags** | `class_weighted_loss` and `optimizer_name=adamw` are frozen-config options. |
| Client softmax | **Added** | `decrypt_logits_and_confidence` applies softmax only after decryption; the encrypted circuit is unchanged. |
| Cold/warm context reuse | **Added behind flags** | `cache_context_across_requests` is a context-reuse flag; benchmark artifacts separately support cold/warm reporting when executed. |
| 200+ encrypted evaluation | **Added** | Stratified evaluation remains configurable at 200 images (50 per class) and across the testing partition. |

## Core reproducibility fixes

- Added package initializer so `pytest` and `python -m` imports work.
- Added the benchmark implementation and benchmark result artifact.
- Added explicit parameter-validation artifact generation.
- Added server operation/depth metadata and slot-usage reporting.

## 2026-11-22

- Fixed context-cache invalidation in `FHEContextManager`: parameter validation now replaces
  stale public contexts whenever a new calibrated private context is created.
- Added `ReLUAvgPoolCNN` and `PolynomialFHECNN` for the complete four-model matrix.
- Added `train_fair_model_matrix` with seeds 42, 43, 44, mean/std accuracy, per-class recall,
  max activation, and checkpoint paths.
- Added `lr_scheduler` support for step/cosine schedules and configuration validation.
- Added cold/warm benchmark fields and approximate Galois-key/context payload separation.
- Added independent context-repeat reporting and logit-error distribution fields to encrypted
  evaluation.
- Improved PDF generation to preserve honest `NOT MEASURED` states instead of failing or
  inventing required artifacts.
