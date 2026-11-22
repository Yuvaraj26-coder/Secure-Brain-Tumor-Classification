# Professional Improvement Plan

## Objective

Upgrade the project into a reproducible, professional-grade encrypted MRI classification
demonstration while preserving existing public APIs and clearly separating measured results
from implementation limits.

## Evidence baseline

- Instructions: `instructions.txt` and `instructions.md` require the full six-task pipeline,
  ten optimization/evaluation steps, a traceable report, tests, and a clean reproduction path.
- Current implementation: 22 pytest tests pass.
- Pylance currently reports two type-scope errors:
  - `fhe_brain_tumor/server.py` metadata annotation references `Dict`/`Any` without imports.
  - `fhe_brain_tumor/train.py` uses `Optional` without importing it.
- The model suite exists for square+avgpool and ReLU+maxpool, but ReLU+avgpool and the
  learned polynomial activation are not yet complete fair-comparison variants.
- The benchmark covers one-image latency/payload, but not cold/warm reuse, 200-image
  stratified evaluation, key-repeat runs, or exact Galois/context payload separation.
- The summary PDF can reject missing artifacts, but the notebook and report path are not yet
  fully driven by generated result schemas.

## Implementation phases

### Phase 1: Core correctness and type quality

1. Remove unused imports and fix all Pylance undefined-variable/type-scope diagnostics.
2. Validate configuration combinations at construction time.
3. Make checkpoint loading and benchmark artifact production explicit and fail loudly.
4. Add a context-reuse/cold-warm API without changing existing class or method signatures.

### Phase 2: Fair model matrix

Add and test four explicit architectures:

1. ReLU + maxpool.
2. ReLU + avgpool.
3. Square + avgpool.
4. Learned quadratic polynomial + avgpool.

Each run uses:

- identical seed 42/43/44,
- identical training/validation split,
- identical Adam/AdamW and weight-decay settings when a comparison requests it,
- identical dataset transform,
- fixed initialization within each architectural family,
- checkpoint and metrics artifacts.

### Phase 3: Training and loss improvements

1. Keep unweighted CrossEntropy as the default.
2. Add inverse-frequency class weights behind a config flag.
3. Add AdamW behind a config flag.
4. Add optional step or cosine LR scheduling and keep a default-off setting.
5. Record validation and test recall and max activation magnitudes per seed.
6. Stop/reject a run if measured activation is outside the configured safe CKKS range.

### Phase 4: FHE and benchmark completion

1. Preserve N=8192 as the gate-approved baseline.
2. Document N=4096 rejection from the 128-bit coefficient budget.
3. Instrument exact slots, im2col entries, four-convolution operations, two square operations,
   and TenSEAL built-in FC matrix-multiplication behavior.
4. Do not claim a custom Halevi-Shoup implementation; if it is implemented later, add it behind
   a flag and compare exact rotations, multiplications, rescales, and context sizes.
5. Add cold/warm latency, Galois-key/context sizes, 200+ stratified evaluation, and repeat
   runs. Key-repeat runs may differ randomly only if TenSEAL exposes a real reproducible
   key-seed mechanism; otherwise report this as an implementation limitation.

### Phase 5: Professional reporting

1. Add a cached notebook mode that runs heavy FHE evaluation only when enabled.
2. Generate `summary.pdf` only from saved JSON/plots.
3. Update the Word complexity report with before/after per-layer tables.
4. Expand README with environment, reproducibility, benchmark, and expected-runtime sections.
5. Rewrite presentation speech and changelog from measured artifacts.

## Gates

- No phase proceeds if focused tests fail.
- No unmeasured number is presented as measured.
- N=4096 requires a successful 128-bit-fit test plus agreement tolerance.
- No custom diagonal matmul is claimed until it is implemented and measured.
- Full training or 200-image FHE evaluation stops with an explicit hardware/runtime caveat if
  the host cannot complete it.

## Verification

For each implementation phase:

1. Run focused pytest cases.
2. Run Pylance workspace diagnostics and correct undefined/scope/type issues.
3. Run a small real encrypted round-trip.
4. Run full suite only after focused gates pass.
