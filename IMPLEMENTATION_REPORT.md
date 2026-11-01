# Implementation report

Author: Claude Code (Opus 5.5, High), 2026-11-01. Scope: code, tests, documentation, and technical checks only.

**Status at the author's pre-freeze handoff:** no scientific run had been made. No scientific seed (17, 29, 43) was trained, and no scientific validation, pilot-evaluation, or official test accuracy was computed or inspected during implementation. The author's training used the 32-original technical set (seed 9001), replicated technical data for timing, and synthetic tensors in unit tests. The coordinator subsequently froze and completed the scientific pilot; see `results/scientific_v1/analysis/RAPOR_TR.md` and `docs/COORDINATOR_AUDIT.txt`. The sections below retain the implementation-time scope.

Specification sources, in order of precedence:

1. `PROTOCOL.txt`, including the FINAL PRE-IMPLEMENTATION AMENDMENT (2026-11-01T07:38Z);
2. `docs/final_pro_amendment.txt`, including the coordinator's early audit notes;
3. `docs/implementation_handoff.txt`;
4. `docs/protocol_candidate.txt`.

The legacy scripts in `evidence/` were read as research data only. They are not imported or executed.

## 1. What was built

The package `mts/` implements the pipeline technical → freeze → scientific → analyze. Exact commands are in `README.md`. The main design points are:

- **Data.** An audited IDX reader checks magic number, count, item shape, and payload length, and records SHA-256 hashes. Only the official *training* files are opened. The split is a stratified 300/100/200 per class with seed 20261101. The 32-original technical set is drawn from the unused IDs with seed 9001. The four exact `torch.rot90` views are created after splitting. The data provider keeps explicit *copies* of the train, validation, and technical images, so no reference to the full array (and therefore no pilot pixel) is retained. Pilot images are re-read from disk only through a `PilotAccessToken`. That token is issued after every run has a verified final checkpoint, and it can be issued only once. It is an API-discipline guard against accidental early access, not a security boundary.
- **Random streams.** Every stream is a fresh CPU `torch.Generator` seeded from sha256(seed | name). The streams are init/gate, init/expert0–3, init/cwide_mlp, init/b_mlp, init/b_rothead, order, and gumbel. Model construction runs under `fork_rng`, and every parameter is overwritten from a named stream, so the global RNG is neither used nor consumed. Order and Gumbel schedules are precomputed per seed for all 20 epochs and hashed. U, S, Cwide, and Csmall share the same order and noise; Baux and Bplain share the order.
- **Gumbel noise.** The uniforms and both logarithms are computed on CPU in FP32 with a clamp to [1e-7, 1 − 1e-7]. The schedule is checked for finiteness, then transferred to MPS once per run. `F.gumbel_softmax` is not used.
- **Initialisation pairing.** U and S are identical. The gate is shared by U, S, Cwide, and Csmall. Csmall's h equals S's expert 0. The conv trunks of Cwide, Baux, and Bplain also equal expert 0's conv layers (an implementation choice; see section 5). Baux and Bplain share their trunk, hidden layer, and class head. U's four experts are distinct. All of this is checked by hashes and tests.
- **Fail-fast numerics.** Each training step runs in four stages:
  1. The forward pass collects named intermediate features (`gate.hidden`, `experts.e.conv1`, `experts.e.conv2`, `h.conv1`, `h.conv2`, `h.fc1`, `trunk.conv1`, `trunk.conv2`, `hidden`). Input, noise, features, outputs, routing weights, mixed logits, and every loss component are validated *before* `backward()`.
  2. Gradients are validated before clipping and before the optimizer step.
  3. Clipping uses `error_if_nonfinite=True`.
  4. Parameters and Adam moments are validated after the update.

  On failure, `failure/first_nonfinite.pt` stores the model, the optimizer state, the gradients (`None` if the failure happened before backward), the CPU RNG state, the batch tensors, the noise, the original IDs and transforms, every loss component, and the name of the first detected tensor. A JSON copy is written next to it, and then `NonFiniteError` is raised. The name is the first non-finite tensor *in the checked order*; the report does not claim it is the first computational cause. The first checkpoint is never overwritten.
- **Evaluation.** Every evaluated batch checks its features and outputs for finiteness *before* any argmax. A non-finite batch raises `NonFiniteEvalError`, nothing is scored, and the caller records a categorical failure. A validation failure inside training also writes a failure checkpoint. The primary predictions are FP32 device predictions: `pred_soft07`, `pred_soft10`, and `pred_hard`. A float64 reconstruction from the stored FP32 logits is kept as an independent audit, with mismatch counts. If they ever differ, both are reported and the implemented predictor is unchanged.
- **Campaign.** Runs are seed-major. Each run is recorded as COMPLETE, FAILED_NONFINITE, FAILED_ERROR, INTERRUPTED, or NOT_STARTED_CAP_REACHED, and no run is dropped. A non-finite failure in one run does not stop the other runs, which are kept as diagnostics; the campaign is then INVALID. The wall-clock cap covers the full training path: training steps, per-epoch validation diagnostics, checkpoints, and latency. It is enforced before every run and before every step. A cap breach writes `interrupted.pt`, and a total over the cap marks the campaign incomplete. The pilot set is evaluated only if all 18 runs completed within the cap. The output directory must not exist, so a run cannot silently overwrite or resume another.
- **Analysis.** Seed values and means are reported for soft τ=0.7, soft τ=1, and hard accuracy. The report also includes:
  - paired contrasts with descriptive 95% intervals and Bonferroni one-sided 98.3333% upper bounds;
  - the per-seed maximum-control envelope;
  - Δ_h and Δ_s with the MISMATCH_CONSISTENT flag;
  - gate accuracy (U through a 24-permutation mapping fitted on validation only and applied unchanged to the pilot);
  - hard and soft usage overall and by transform;
  - expert-by-transform accuracy and CE matrices;
  - the true-label route diagnostic (labelled as not an upper bound);
  - all 9 derangements (hard and soft drops);
  - latency, memory, and the epoch history.

  The outputs are JSON, CSV, PNG, and a Turkish report generated from these numbers.
- **Freeze.** The manifest records SHA-256 hashes of every file in `mts/` and `tests/`, of `PROTOCOL.txt`, `docs/protocol*.txt`, `docs/final_pro_amendment.txt`, and `docs/implementation_handoff.txt`, of the config, the data files, and the split, and of the environment (Python, torch, NumPy, and Matplotlib versions and the interpreter path). Verification rejects mutated, missing, or extra files, a changed config or environment, an existing output directory, and an output directory different from the frozen one.

## 2. Required technical checks and where they are tested

The final code passes all 74 `unittest` tests in about 10 seconds. The real-MPS tests ran on this machine; none was skipped. The verbose log is `technical_outputs/technical_run2_final_smoke/unittest_verbose.log`.

| Required check | Test (file :: class) |
|---|---|
| Exact C4 inverse and composition; rot90 pixel convention; views created after splitting | `test_data :: TestRot90` |
| IDX magic, count, shape, and length validation | `test_data :: TestIdx` |
| Source counts, 300/100/200 per class, original-ID disjointness and coverage (6,032 unique IDs), determinism | `test_data :: TestRealSplit` (real training labels) |
| Model parameter counts; matched arms within 5%; Csmall explicitly unmatched | `test_rng_models :: TestModels.test_parameter_counts` |
| U/S initialisation, order, and noise pairing; shared gate; Csmall h = S expert 0; Baux/Bplain pairing; U experts distinct; seeds differ; construction order irrelevant; global RNG untouched | `test_rng_models :: TestStreams, TestModels` |
| Bounded Gumbel at u = 0, 1e-30, 1e-7, 0.5, 1 − 1e-7, 1; schedule built on CPU, FP32, finite | `test_rng_models :: TestStreams`, `test_training :: TestGumbelOnCpu` |
| Tied expert e = h(rot90(x, −e)); the true expert sees the canonical image | `test_rng_models :: TestModels.test_tied_expert_is_inverse_rotated_shared_classifier` |
| Joint channel and expert relabel invariance ≤ 1e-5 (soft τ = 0.7 and 1, hard) | `test_rng_models :: TestModels.test_joint_channel_expert_relabel_invariance` |
| Manual mixture and loss reference (float64 loops); analytic gradient with respect to expert logits | `test_training :: TestLossesAndGradients` |
| Gradient reaches every parameter; gate CE has no direct expert gradient; U's objective ignores t; Baux's auxiliary loss reaches the trunk | `test_training :: TestLossesAndGradients` |
| **U ≡ S with λ = 0:** identical loss, gradients, Adam moments, and post-update state (exact on CPU, same final-state hash on MPS) | `test_training :: TestCounterfactualControl` |
| Hand-computed sample-weighted accuracy and epoch loss with unequal last batches (3, 3, 2 and 5, 5, 2) | `test_training :: TestTrainLoop`, `TestEvalWeighting` |
| Injected non-finite input, parameter, gradient, and intermediate feature: failure checkpoint with model, optimizer, RNG, IDs, tensor name, and loss components, then a raise; forward failures happen before backward | `test_training :: TestNonFinite` |
| Evaluation NaN and finite-input overflow rejected before any prediction; validation-diagnostic failure writes a checkpoint | `test_training :: TestNonFinite` |
| Cluster bootstrap: vectorised equals naive reference; pairing cancels shared noise; the standard error matches an original-level (not view-level) analytic SE | `test_metrics :: TestBootstrap` |
| All 9 derangements; perfectly specialised fixture gives 100 pp drops; 24-permutation mapping equals brute force; lexicographic tie-break | `test_metrics :: TestMixtures, TestChannelMapping` |
| Decision rule: GO, envelope blocks GO, a negative seed blocks GO, S − U CI lower bound, INVALID precedence, NO_SUPPORT, and **Bonferroni versus unadjusted 95%** (adjusted bound used; a contrast lacking it is rejected) | `test_metrics :: TestDecision` |
| Freeze: mutated code, mutated `PROTOCOL.txt`, extra file, missing file, tampered config, existing manifest, existing output directory | `test_freeze_campaign :: TestFreeze` |
| Phase guard: blocked before training; pilot evaluated exactly once; checkpoint tampering blocks access; the cap leads to incomplete, no pilot, and INVALID | `test_freeze_campaign :: TestCampaignPhases` |
| CPU/MPS forward agreement, one-step loss and gradient agreement, exact rot90 on MPS | `test_mps :: TestMPS` |

## 3. Technical run results

Two technical runs were made. Neither used scientific split images for model training or performance evaluation. The IDX loader reads the official training image file to construct the split subsets and hash the source file; this is not a claim that scientific pixels were never read from disk. The model checks used only technical IDs or synthetic tensors.

- **`technical_outputs/technical_run1/`** contains the data audit, CPU/MPS agreement, the overfit, the benchmark, and a smoke. It ran on the code *before* the last three local edits; see section 4.
- **`technical_outputs/technical_run2_final_smoke/`** contains the data audit, CPU/MPS agreement at initialisation, the smoke, and the unit-test log, all on the final code.

### Data audit (real training labels only)

The audit passed. The split has 3,000 / 1,000 / 2,000 / 32 originals, with 300 / 100 / 200 per class, and all four sets are pairwise disjoint. The file hashes are:

- images: `ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db`
- labels: `65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5`

### Parameter counts

| U | S | Cwide | Baux | Bplain | Csmall |
|---|---|---|---|---|---|
| 182,956 | 182,956 | 183,177 (+0.12%) | 182,110 (−0.46%) | 181,658 (−0.71%) | 121,486 (−33.6%) |

### CPU/MPS forward agreement

The tolerance was declared before measuring: |MPS − CPU| ≤ 1e-4 + 1e-4·|CPU| elementwise. FP32 with differently ordered accumulations over up to 1,568 terms, followed by two conv layers, gives expected errors around 1e-6 relative. The tolerance leaves about two orders of magnitude of headroom while still catching a wrong kernel or layout.

- **At initialisation:** maximum absolute difference ≤ 6.3e-7 for every arm.
- **After the overfit:** logits up to |56|, maximum absolute difference ≤ 3.8e-5.
- Every arm passed, and the soft τ = 0.7 argmax agreement was 100%.

### Technical overfit

The overfit used 32 originals × 4 views (one batch of 128 per update), technical seed 9001, and the unchanged recipe. τ was annealed linearly over the 1,000 one-update "epochs". The deterministic metric is the eval-mode softmax(z/0.7) mixture on all 128 views, checked every 10 updates. The stochastic metric is the Gumbel training mixture on that update's batch.

| Arm | First update with det. soft ≥ 99% | First update with stochastic ≥ 99% | Final det. soft / hard / stochastic | Seconds (1,000 updates and 100 evaluations) |
|---|---|---|---|---|
| U | 50 | 36 | 1.000 / 1.000 / 1.000 | 31.6 |
| S | 30 | 26 | 1.000 / 1.000 / 1.000 | 29.9 |
| Cwide | 30 | 26 | 1.000 / 1.000 / 1.000 | 22.6 |
| Baux | 30 | 31 | 1.000 / 1.000 / 1.000 | 17.6 |
| Bplain | 30 | 26 | 1.000 / 1.000 / 1.000 | 15.2 |
| Csmall | 20 | 20 | 1.000 / 1.000 / 1.000 | 20.6 |

All six arms pass the ≥ 99% criterion well within 1,000 updates, so no recipe change was needed or made. U's 31.6 s includes MPS kernel warm-up. These are memorisation checks only and say nothing about generalisation.

### Runtime benchmark and estimate

The benchmark used the guarded training path (named-feature, gradient, and parameter/Adam finite checks, gradient clipping, Adam) at the exact scientific shape: 3,000 train and 1,000 validation originals, built by *replicating* the 32 technical originals. It ran two epochs per arm and included the per-epoch validation diagnostic, a checkpoint save, the final validation inference, and the latency measurement. The per-run estimate is epoch 1 + 19 × epoch 2 + post-run overhead.

| Arm | ms/step (epoch 2, incl. validation) | Estimated run (s) | Inference latency, batch 128, median (ms) |
|---|---|---|---|
| U | 27.5 | 53.2 | 1.67 |
| S | 27.2 | 51.4 | 1.69 |
| Cwide | 19.6 | 37.6 | 1.56 |
| Baux | 15.6 | 29.5 | 0.72 |
| Bplain | 13.0 | 24.5 | 0.86 |
| Csmall | 18.7 | 35.3 | 1.60 |

- **Estimate:** 231 s per seed and **694 s (about 11.6 min) for the 18-run campaign**, which is 19% of the 60-minute cap. Pilot evaluation and analysis come after the cap and take seconds.
- **Memory:** sampled MPS current allocation ≤ 93 MB, MPS driver allocation about 1.17 GB, and process maximum RSS about 1.19 GB. The allocator cap is about 4 GiB (fraction 0.160 of the 26.8 GB recommended working set).
- **Latency caveat:** latency is synchronised over 10 warm-up and 50 timed repeats. The MoE arms execute all experts densely, so this is not an efficiency claim.
- **Uncertainty:** real scientific data could change the timing slightly through different MPS caching, but not the shapes. The margin to the cap is large.

### End-to-end smoke (technical data, final code)

The smoke ran the real `create_freeze` → `verify_freeze` → `run_campaign` → `analyze` path in `technical_smoke` mode: 16 / 8 / 8 technical originals, seed 9001, 2 epochs, batch 24 so that the last batch is unequal (24, 24, 16), and 2,000 bootstrap resamples.

- The phase guard blocked pilot access before training.
- All 6 runs completed and the pilot role was evaluated once.
- A second evaluation was refused.
- The analysis produced JSON, CSV, PNG, and a Turkish report headed "TEKNİK DUMAN TESTİ — BİLİMSEL SONUÇ DEĞİLDİR". Its decision is `NOT_APPLICABLE_TECHNICAL_SMOKE`. With so few updates, accuracies are near chance; this is expected and carries no meaning.

## 4. Code version timed by the benchmark (disclosure)

The overfit, CPU/MPS-after-training, and benchmark results in `technical_run1` come from a code version that lacks three later local edits:

1. In `infer.py`, the routing probabilities for both τ and both mixed logits are now materialised and finite-checked before any argmax. This adds a few `isfinite` reductions per *evaluation* batch.
2. In `train.py`, the training-accuracy argmax now runs after the forward finite validation. The operations are the same; only their order changed.
3. The Turkish report gained a Bonferroni column, and an unused variable was removed from `campaign.py`. Neither affects training.

None of these changes the recipe or the training computation. Edit 1 adds a negligible amount of evaluation work. As the coordinator instructed, the overfit and benchmark were not repeated. The final code passed all tests and the updated smoke (`technical_run2_final_smoke`). Final SHA-256 hashes will be recorded by the coordinator's freeze.

## 5. Implementation choices where the specification left room

None of these changes a frozen criterion. They are listed so the coordinator can accept or amend them before freezing.

1. **Temperature schedule granularity.** τ is linear *per epoch* (1.5 at epoch 1, 0.7 at epoch 20), as in the legacy script. A per-step schedule would also fit the text.
2. **Initialisation beyond the mandated pairings.**
   - Cwide's, Baux's, and Bplain's conv trunks are initialised identically to expert 0's conv layers, so every arm starts from the same first-layer filters.
   - Cwide's 1568→49→10 layers and the B arms' 1568→112→10 layers come from their own streams.
   - The distribution is PyTorch's default U(±1/√fan_in) for weights and biases, reproduced explicitly from named generators.
3. **Gradient clipping is global.** One norm is taken over all parameters (standard `clip_grad_norm_`). A consequence surfaced by a test: in S, the gate CE never sends gradient to the experts, but because the shared clip coefficient includes the gate CE gradient, expert *updates* can differ slightly from U's when clipping is active. "No direct expert gradient" is true and tested; "no influence on expert updates" is not. Under λ = 0 the identity with U is exact.
4. **Entropy.** The entropy term uses exact `log_softmax`, not the legacy `log(p + 1e-9)`.
5. **Technical set.** The 32 IDs are a uniform draw without replacement (seed 9001) from unused training IDs, not stratified by class.
6. **Bootstrap.**
   - Seed 20261102, NumPy PCG64, percentile intervals with NumPy's default linear interpolation.
   - The descriptive interval is the 2.5th–97.5th percentiles; the NO_SUPPORT bound is the 98.3333rd percentile.
   - The bootstrap of the envelope takes the per-seed maximum within each resample (reported only).
   - Δ_h and its interval use device hard predictions.
7. **Ties.** Hard routing and the U channel mapping break ties by first index and lexicographic permutation order, respectively.
8. **Evaluation batch size** is 500 (training batch 128). MPS FP32 results can depend negligibly on batch composition; the float64 audit reports any prediction mismatches.
9. **Failure handling.**
   - After a non-finite failure in one run, the remaining runs still train (kept as diagnostics), and the campaign is INVALID.
   - The campaign stops at the cap.
   - If any run fails or the cap is exceeded, the pilot set is not evaluated at all, consistent with "evaluate only after all final checkpoints complete" and "INVALID dominates".
10. **Scope of the cap.** The cap covers the full training path: steps, per-epoch validation diagnostics, checkpoints, final validation inference, and latency. It does not cover pilot evaluation or analysis.
11. **Validation diagnostics** are computed every epoch (soft, hard, and gate accuracy; U uses its own best permutation per epoch). They are never used for selection. The final validation outputs are stored, and U's pilot mapping is fitted on them.
12. **Latency** is measured once per run on the same fixed batch of 128 technical views.

## 6. Material points for the coordinator

- **Global clipping coupling** (section 5, item 3). This is not a flaw in the counterfactual design, but it qualifies any wording such as "supervision cannot affect experts except through routing".
- **Non-finite naming.** The tensor recorded in a failure checkpoint is the first one detected in a fixed checked order. Activations are only observed at module boundaries, so the true first computational cause inside a layer is not claimed.
- **Phase-guard strength.** The pilot guard is procedural (an API token plus status and hash checks). It prevents accidental early access in this code base, but it does not stop deliberate circumvention.
- **Smoke decision label.** The smoke's rule output on technical data happened to read NO_SUPPORT_FOR_BANK because every arm tied. It is wrapped as `NOT_APPLICABLE_TECHNICAL_SMOKE` and must not be read as evidence.

## 7. Limitations

This is a fixed-recipe exploratory pilot: 3 seeds, one split, MNIST C4. It makes no claim of significance, equivalence, causality, sparse speed-up, sample efficiency, or group-representation structure. Equal total parameters are not equal compute; the MoE arms always run four experts, including for hard output. MPS training is not guaranteed to be bitwise reproducible across runs or releases. The bootstrap intervals are conditional on the three fitted runs and are not seed-population intervals.

## 8. Next steps (coordinator)

1. Audit the code and this report.
2. Run `python -m mts freeze --manifest … --output-dir …`.
3. Run `python -m mts scientific --manifest … --i-am-the-coordinator`.
4. Run `python -m mts analyze --run-dir …`.

The exact commands are in `README.md`. Scientific training has not been started.
