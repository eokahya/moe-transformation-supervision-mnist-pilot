# Transformation-supervised mixture of experts: a negative pilot on rotated MNIST

[Türkçe açıklama: README_TR.md](README_TR.md)

**[Try the interactive guide](https://eokahya.github.io/projects/rotation-experts/)** · Turn a digit, compare four specialists with a shared reader and predict the result.

The guide draws on [Jacobs et al. (1991) on local experts](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf), [Cohen & Welling (2016) on equivariance](https://proceedings.mlr.press/v48/cohenc16.html), [Shazeer et al. (2017) on sparse routing](https://arxiv.org/abs/1701.06538) and [Kaba et al. (2023) on canonicalization](https://proceedings.mlr.press/v202/kaba23a.html).

This repository holds the code, tests, frozen protocol and real results of a small, pre-registered experiment. It asked whether a "bank" of independent expert networks, each routed by a gate that is told which rotation was applied to the input, beats strong simpler alternatives on rotated MNIST digits.

## Bottom line

**The answer in this pilot was no.** The predeclared decision was **NO_SUPPORT_FOR_BANK**.

- Supervising the router with the rotation label clearly helped the same mixture of experts: +4.49 percentage points of accuracy (91.21% to 95.70%).
- But a parameter-matched control without an independent expert bank did better than the supervised bank in all three seeds: 96.11% against 95.70%, a difference of −0.41 percentage points. That control was a single shared network applied to each rotated copy of the input.
- A follow-up literature review found no sufficiently new and testable mechanism to justify another experiment. The research direction was therefore stopped (decision: NO-GO).

This is a bounded result: one dataset (MNIST), one group of transformations (90-degree rotations), one fixed training recipe and three seeds. It does not prove that expert banks or supervised routing can never help elsewhere. It shows that, in this controlled setting, the extra machinery did not beat a strong parameter-matched alternative.

## The problem in everyday terms

Imagine a mail room where letters arrive turned 0, 90, 180 or 270 degrees. You could organise it in two ways.

1. **A team of four specialists plus a dispatcher.** Each clerk is good at reading letters in one orientation, and the dispatcher looks at each letter and decides which clerk should read it. If you tell the dispatcher, during training, which way each letter was turned, it should learn to dispatch well.
2. **One clerk who turns the letter upright first.** A single reader handles every letter after rotating it back.

The draft idea behind this project was that option 1, a mixture of experts (MoE) whose gate is supervised with the known transformation, learns better specialised experts and therefore classifies better. The fair question is whether that beats option 2 and other single-network baselines with the same total number of parameters.

## Hypothesis tested

Transformation-supervised routing over independent experts improves accuracy beyond:

- the same MoE trained without the rotation label (does the supervision help?), and
- strong single-network models that use the same rotation information with a similar parameter budget (is a separate expert bank needed?).

## What the method does

Every input digit is shown in four exact rotations (0, 90, 180 and 270 degrees, using `rot90`). A small gate network (784 → 128 → 4) reads the raw pixels and produces four routing scores. Four independent convolutional experts each produce class scores, and the output is a weighted mixture of their logits.

During training the routing is made stochastic with Gumbel noise and a temperature that decreases from 1.5 to 0.7. Two small regularisers act on the gate. A balance term (0.1 × squared error between the batch-average routing distribution and uniform) pushes average expert usage within a batch towards equal shares. An entropy term (+0.01 × mean per-example routing entropy, which training minimises) encourages sharper, more decisive routing for each example. Neither guarantees that every expert is actually used: in the unsupervised arm U, seed 29 left one channel nearly unused. In the supervised version, the gate also gets a cross-entropy loss against the true rotation label (weight 1). At evaluation, the primary prediction uses the deterministic mixture with routing weights softmax(z / 0.7).

## What it was compared against

All six arms were trained with the same data, recipe and seeds. Five of them have about 182–183 thousand parameters.

| Arm | What it is | Parameters |
|---|---|---|
| U | MoE with four independent CNN experts, gate *not* told the rotation | 182,956 |
| S | Same as U, with identical initial weights, data order and noise, plus rotation supervision of the gate | 182,956 |
| Cwide | Same supervised gate, but one shared network applied to each input rotated back by each candidate angle (a learned canonicalisation control) | 183,177 |
| Baux | One CNN with a class head and an auxiliary rotation-prediction head | 182,110 |
| Bplain | The same CNN without the rotation head | 181,658 |
| Csmall | Like Cwide but smaller; a structural check, *not* parameter matched | 121,486 |

The decision rules were written down before any scientific training (see [PROTOCOL.txt](PROTOCOL.txt) and [docs/final_pro_amendment.txt](docs/final_pro_amendment.txt)).

- **GO** (the bank is worth pursuing) required all of the following:
  - S beats U by at least 0.5 points, with the lower 95% interval bound above zero;
  - S beats each of Cwide, Baux and Bplain by at least 1 point on average and in every seed;
  - S beats the best matched control by at least 1 point on average.
- **NO_SUPPORT_FOR_BANK** required some matched control to be at least as accurate as S in all three seeds, with a Bonferroni-adjusted one-sided upper bound on S − control below 1 point.
- Any failed or incomplete campaign would have been **INVALID**. Everything else would have been **INCONCLUSIVE**.

## Results

The data were drawn from the official MNIST training files only: 3,000 training, 1,000 validation and 2,000 pilot-evaluation originals, each in four rotations. The official MNIST test set was not used. All 18 runs completed in 733 seconds on an Apple M2 Max (MPS), with no failures or non-finite values.

Primary accuracy (%) on the 8,000 pilot views, from [results/scientific_v1/analysis/per_run.csv](results/scientific_v1/analysis/per_run.csv):

| Arm | Seed 17 | Seed 29 | Seed 43 | Mean |
|---|---|---|---|---|
| U | 91.450 | 90.775 | 91.400 | 91.21 |
| S | 95.713 | 95.613 | 95.775 | **95.70** |
| Cwide | 95.838 | 95.925 | 96.575 | **96.11** |
| Baux | 94.675 | 94.450 | 94.500 | 94.54 |
| Bplain | 94.400 | 93.888 | 94.138 | 94.14 |
| Csmall | 95.313 | 95.263 | 95.875 | 95.48 |

Paired differences in percentage points, from [results/scientific_v1/analysis/contrasts.csv](results/scientific_v1/analysis/contrasts.csv) and [RAPOR_TR.md](results/scientific_v1/analysis/RAPOR_TR.md). Intervals come from 10,000 paired cluster-bootstrap resamples of the 2,000 originals.

| Contrast | Mean | 95% interval (descriptive) | Adjusted one-sided upper bound (98.33%) |
|---|---|---|---|
| S − U | +4.49 | [3.78, 5.22] | 5.29 |
| S − Cwide | −0.41 | [−0.76, −0.07] | −0.04 |
| S − Baux | +1.16 | [0.61, 1.68] | 1.72 |
| S − Bplain | +1.56 | [0.95, 2.17] | 2.23 |
| S − Csmall | +0.22 | [−0.13, 0.57] | 0.59 |

Cwide was at least as accurate as S in every seed, and its adjusted upper bound (−0.04) is below +1 point. So the predeclared NO_SUPPORT rule was met, not merely the GO rule missed.

![Primary accuracy by arm](results/scientific_v1/analysis/plots/primary_accuracy.png)

![Paired contrasts](results/scientific_v1/analysis/plots/contrasts.png)

Full metrics, including routing diagnostics, per-transform accuracy and expert-relabelling ("derangement") tests, are in [results/scientific_v1/analysis/metrics.json](results/scientific_v1/analysis/metrics.json).

## Why the project was not continued

- The supervision effect (S − U) is real in this setup, but it does not need an independent expert bank: a tied, canonicalising network with the same budget did slightly better.
- After the pilot, a targeted (not systematic) literature review consulted 27 primary-source records, at the reading depths documented in the ledger (not all were read in full text), and examined four candidate follow-ups. None of them yielded a falsifiable prediction that would separate "supervised routing over independent experts" from known explanations: learned canonicalisation, auxiliary-label noise, capacity or optimisation effects.
- Without such a prediction, more seeds, more datasets or hyperparameter searches would only be a hunt for a reversal. The decision was NO-GO for new experiments in this branch; see [literature_review_2026_11_01/KARAR_TR.txt](literature_review_2026_11_01/KARAR_TR.txt) (Turkish).

## Three kinds of evidence, kept separate

1. **Scientific experiment.** This is the frozen 18-run pilot in `results/scientific_v1/`. Its code, tests, configuration, protocol, data and split were hashed in [freeze/FREEZE_MANIFEST.json](freeze/FREEZE_MANIFEST.json) before training. Nothing was changed or re-run after the results were seen.
2. **Engineering checks.** These show that the code does what the protocol says. They are not evidence for or against the hypothesis:
   - 74 unit tests, including real-MPS checks;
   - CPU/MPS agreement;
   - a 32-image overfit test for every arm;
   - a runtime benchmark;
   - an end-to-end smoke run on a separate technical data set.

   The outputs are in `technical_outputs/` and the details in [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md). The benchmark and overfit runs used code from just before three final local guard edits; the report discloses this.
3. **Commentary and judgement.** This covers the post-results reviews (`reviews/`, coordinator summaries of AI-model reviews, not transcripts), the literature review (`literature_review_2026_11_01/`) and the investment decision. These are reasoned opinions on top of the data, not additional experiments.

## Limitations

- **Small scale:** one dataset, one split, one transformation group, three seeds and one fixed recipe with no tuning. The intervals are conditional on the three trained models; they are not intervals over the population of possible seeds.
- **Unexplained mechanism:** the cause of the S − U gain was not isolated. Routing balance, global gradient clipping (which couples the gate loss to expert updates) and optimisation effects are all possible contributors. U's expert usage was imbalanced, with one channel nearly unused in seed 29.
- **Parameters are not compute:** the MoE arms run all four experts densely, so no efficiency or sparse-inference claim is made.
- **No equivalence claim:** the closeness of Csmall to S is not evidence that the two are equivalent.
- **Untested claims from the original draft:** broader claims about irreducible-representation sectors, expert-count laws and label efficiency were not tested here.

## Repository map

| Path | Contents |
|---|---|
| `mts/` | Implementation: data loading and split, random streams, models, training, inference, metrics and bootstrap, freeze, campaign runner, analysis. |
| `tests/` | `unittest` suite (74 tests). |
| `PROTOCOL.txt`, `docs/protocol_candidate.txt`, `docs/final_pro_amendment.txt`, `docs/implementation_handoff.txt` | The design, fixed before training; the final amendment wins on conflicts. |
| `freeze/FREEZE_MANIFEST.json` | Hashes of code, tests, config, protocol, data, split and environment at freeze time. |
| `results/scientific_v1/` | Run status, per-run epoch logs and manifests, pilot manifest, coordinator integrity audit, and `analysis/` (metrics, CSV tables, plots, Turkish report). |
| `technical_outputs/` | Engineering check outputs (overfit, benchmark, smoke). |
| `IMPLEMENTATION_REPORT.md` | Technical report from the implementation phase. |
| `SONUC_VE_KARAR_TR.txt` | Turkish summary of the pilot result and decision. |
| `docs/COORDINATOR_AUDIT.txt` | Independent integrity and recount checks, and interpretation limits. |
| `docs/NOVELTY_GATE_TR.txt`, `docs/research_backlog.txt`, `docs/literature_checked.txt` | Conditions for any follow-up, deferred ideas and the first literature checks. |
| `reviews/` | Coordinator summaries of the design debate and post-results reviews. |
| `literature_review_2026_11_01/` | Follow-up literature review: decision, candidate ideas, analytic checks and a ledger of 27 primary-source records with reading depth. |

## Reproducing

**Dependencies.** The project recorded Python 3.11.13, PyTorch 2.6.0, NumPy 2.4.6 and Matplotlib 3.11.1. The scientific run used an Apple Silicon Mac with the MPS backend. The runner refuses to fall back silently to CPU, so do not set `PYTORCH_ENABLE_MPS_FALLBACK`. There are no other dependencies: MNIST is read directly from the raw IDX files, and torchvision is not needed.

**Data.** Download the official MNIST training files `train-images-idx3-ubyte` and `train-labels-idx1-ubyte` yourself. The test files are never used. The original paths are hard-coded in `mts/config.py` (`images_path`, `labels_path`) as `/Users/emre/data/MNIST/raw/...`. Point them to your own copy.

**Paths in evidence files.** The frozen manifests and run records contain the original machine's absolute paths and interpreter. They are kept unmodified because they are evidence. Editing `mts/config.py` changes the configuration hash, so a re-run on your machine is a new study and needs a new freeze and new output paths. It cannot be verified against the original manifest.

Run from the repository root with your own Python:

```bash
python -m unittest discover -s tests -t tests -v
```

```bash
python -m mts technical --out technical_outputs/my_check
```

```bash
python -m mts freeze --manifest freeze/MY_MANIFEST.json --output-dir results/my_run
```

```bash
python -m mts scientific --manifest freeze/MY_MANIFEST.json --i-am-the-coordinator
```

```bash
python -m mts analyze --run-dir results/my_run
```

The data tests in `tests/test_data.py` read the real MNIST training files. The MPS tests are skipped, and say so, when MPS is unavailable.

**Recomputing the reported numbers without retraining.** The repository includes the saved model outputs of all 18 scientific runs:

- `results/scientific_v1/pilot/*.npz`: pilot predictions and logits, 12.2 MiB;
- `results/scientific_v1/runs/*/val_outputs.npz`: validation outputs, 6.1 MiB.

Each file holds original IDs, labels, gate/expert/class/rotation logits and the FP32 device predictions. They hold no images and no model weights. Together with `freeze_manifest.json`, `campaign_status.json` and the per-run `epochs.csv`, these are exactly the inputs that `mts/analysis.py` reads. You can therefore recompute the accuracies, the bootstrap intervals and the decision without MNIST and without training. The analyser refuses to overwrite an existing `analysis/` folder, so work on a copy:

```bash
rsync -a --exclude analysis results/scientific_v1/ /tmp/mts_recheck/ && python -m mts analyze --run-dir /tmp/mts_recheck
```

Then compare `/tmp/mts_recheck/analysis/` with `results/scientific_v1/analysis/`. This recomputation was not run while preparing this public copy.

**What is not included.** The trained model weights (`final.pt`, about 2 MB per run), the technical-run checkpoints and prediction arrays, and the MNIST data are not part of this repository. Retraining needs your own MNIST copy and a new freeze, as described above.

## References

These are the sources the project itself checked; see [literature_review_2026_11_01/SOURCE_LEDGER.txt](literature_review_2026_11_01/SOURCE_LEDGER.txt) for all 27 and the reading depth of each.

- Kaba et al., *Equivariance with Learned Canonicalization Functions*, ICML 2023. https://proceedings.mlr.press/v202/kaba23a.html
- Kim et al., *Learning Probabilistic Symmetrization for Architecture Agnostic Equivariance*, 2023. https://arxiv.org/abs/2306.02866
- Dym, Lawrence, Siegel, *Equivariant Frames and the Impossibility of Continuous Canonicalization*, ICML 2024. https://proceedings.mlr.press/v235/dym24a.html
- Kasela et al., *DESIRE-ME: Domain-Enhanced Supervised Information REtrieval using Mixture-of-Experts*, ECIR 2024. https://arxiv.org/abs/2403.13468
- Jeon et al., *Soft Task-Aware Routing of Experts for Equivariant Representation Learning (STAR)*, NeurIPS 2025. https://proceedings.nips.cc/paper_files/paper/2025/hash/1074541383db5ef12d6ac66d2f8e8d34-Abstract-Conference.html
- Feng, Xu, Tao, *Self-Supervised Representation Learning by Rotation Feature Decoupling*, CVPR 2019. https://openaccess.thecvf.com/content_CVPR_2019/html/Feng_Self-Supervised_Representation_Learning_by_Rotation_Feature_Decoupling_CVPR_2019_paper.html
- Patrini et al., *Making Deep Neural Networks Robust to Label Noise: a Loss Correction Approach*, CVPR 2017. https://arxiv.org/abs/1609.03683
- Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018. https://arxiv.org/abs/1709.07871

## Provenance and license

- **Who did what:** the repository owner coordinated the project. The code and tests were written with Claude Code (Opus 5.5 High). The design was debated before training, and the results reviewed afterwards, with three AI models; this is recorded in `reviews/` and `PROTOCOL.txt`.
- **Material not included:**
  - the unpublished draft manuscript the idea came from;
  - legacy experiment scripts;
  - raw AI conversation transcripts and coordination logs, including `literature_review_2026_11_01/DEBATE_RECORD.txt` (referenced by `KARAR_TR.txt` and hashed in `INTEGRITY.json`, but withheld because it contains private session links);
  - private session links (removed from two review summaries);
  - model weights and checkpoints, the technical runs' prediction arrays, and the MNIST data. The scientific runs' prediction arrays are included.
- **License:** no license file is included. All rights are reserved by the repository owner unless stated otherwise. Contact the owner before reuse.
