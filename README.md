# CAUSE: an intervention-based audit of a sparse-autoencoder hallucination detector

**A logistic-regression probe on Gemma Scope SAE features detects MedHallu hallucinations with AUROC 0.99, yet it cannot tell a grounded medical claim from its own negation (AUROC 0.50).** This repository contains CAUSE, the audit protocol that shows this, plus all code, outputs and figures needed to reproduce every number in the accompanying paper.

> Status: v2 (resubmission). v1 attributed the probe's score mainly to hedging. v2 tested that claim directly and largely rejected it. See [What changed from v1](#what-changed-from-v1).

---

## Headline results

Model `google/gemma-2-2b-it`, Gemma Scope residual SAE (layer 12, 16k latents, canonical `average_l0_82`), MedHallu. 900 training pairs (`pqa_artificial`), 1,000 external pairs (`pqa_labeled`). All confidence intervals are 95% intervals from a bootstrap that resamples whole questions.

| What we measured | Result |
|---|---|
| Probe AUROC, grouped (question-level) 5-fold CV | **0.993** [0.991, 0.995] |
| Probe AUROC, external set never used for training or selection | **0.994** [0.991, 0.996] |
| Grounded vs the same answer **negated** (wording otherwise identical) | **0.499** [0.484, 0.516], 283 pairs |
| Grounded vs the same answer with **one entity or number swapped** (NLI-verified contradiction) | **0.593** [0.565, 0.629], 87 pairs |
| Score shift caused by an entity swap, as a share of the normal grounded→hallucinated gap | 8% |
| Share of the pair logit gap carried by hedge tokens | 1.9% [1.7, 2.0] |
| AUROC drop from erasing hedging / all 8 surface features from the probe's input | 0.030 / 0.095 (random-direction null, 95th percentile: 0.000) |
| **Voice inversion:** a TF-IDF word classifier falls from 0.943 to **0.031**; the SAE probe falls from 0.988 to **0.850** | removes only 28% of the probe's above-chance AUROC |
| Information in the SAE features beyond 8 surface features, I_V(SAE → Y \| surface) | 0.592 bits [0.547, 0.638] |

**Decision rule, calibrated on controls:**

| Classifier | Verdict |
|---|---|
| Hedge detector (positive control: it really uses its concept) | CONCEPT-SUPPORTED |
| Planted-marker probe (negative control: it has a shortcut we planted) | CONFOUNDED |
| MedHallu SAE hallucination probe | **CONFOUNDED** |

**In plain words:** the probe is truth-blind. Its signal is not hedging, and is only partly surface wording. It survives a voice inversion that destroys a word-level classifier, so it tracks a deeper, representation-level signature of how MedHallu's two answer types were generated. A text-only audit would wrongly conclude "it's just wording." Only interventions on the classifier's own representation reveal this.

Full numbers: [`results/REPORT.md`](results/REPORT.md) (human-readable) and [`results/summary.json`](results/summary.json) (machine-readable).

---

## The CAUSE protocol

Each stage tests the classifier `C` built on SAE features. Every comparison is made against a null, and every interval comes from the question-clustered bootstrap.

1. **Surface baselines and conditional V-information.** How well do length, hedging, negation, evidence words, TF-IDF and similar features do on their own? How much information do the SAE features add beyond them (Hewitt et al., 2021)?
2. **Which latents the classifier actually uses.** Rank latents by exact logit-gap attribution, which is exact for a linear probe. Compare with independent Neuronpedia labels and with token-level activation density.
3. **Counterfactual twins.** Pair each answer with a *concept edit* that changes the truth and keeps the style (negation; entity/number swap), and with a *nuisance edit* that changes the style and keeps the facts (hedging or confident frames; LLM style rewrites; voice swap). Every LLM edit is verified with bidirectional NLI plus checks on numbers, negation and length.
4. **Interventions on the classifier itself.** Mean-ablate the top latents, compared against density-matched random latent sets. Apply closed-form linear concept erasure (LEACE-style, Woodbury-accelerated), compared against random-direction erasures. Both are scored on fixed inputs.
5. **Pre-registered verdict:** CONFOUNDED, CONCEPT-SUPPORTED or INCONCLUSIVE. The rule is calibrated on a positive control and a planted-shortcut negative control.

---

## Repository layout

```
cause_pipeline.py        one script: every experiment, figure and the report
tests/                   end-to-end tests with a mock model (no GPU needed)
results/                 outputs of the full run (REPORT.md, summary.json, CSVs, probe)
figures/                 all paper figures, vector PDF + 300-dpi PNG
legacy_v1/               the original (v1) pipeline and outputs, kept for transparency
```

Key output files:

| File | Contents |
|---|---|
| `results/REPORT.md` | Every result, grouped by protocol stage |
| `results/summary.json` | Same, machine-readable |
| `results/probe_main.pkl` | Trained probe (scikit-learn LogisticRegression, C=1, balanced) |
| `results/counterfactual_rule.csv` | Negation, hedging-frame, confident-frame and marker edits |
| `results/llm_rewrites_verified.csv` | Hedged and confident LLM rewrites + every verification check |
| `results/fact_swap_verified.csv` | Entity/number-swap edits + NLI contradiction scores |
| `results/voice_swap_verified.csv` | Voice-swap rewrites + verification |
| `results/token_attributions.csv.gz` | Exact per-token logit contributions (external set) |
| `results/steering_outputs.csv` | Secondary steering experiment |

---

## Reproduce on Kaggle

1. Create a notebook. In Settings choose Accelerator **GPU T4** (x1 or x2; one GPU is used) and Internet **On**.
2. Accept the Gemma-2 license on Hugging Face. In **Add-ons → Secrets**, add `HF_TOKEN` and enable it for the notebook.
3. Paste `cause_pipeline.py` into one cell.
4. Keep `SMOKE_TEST = True` and run it interactively (about 15 min) to check the environment.
5. Set `SMOKE_TEST = False` and choose **Save Version → Save & Run All (Commit)**. On one T4 the full run took roughly 3–4 h, including the add-on tests (about 35 min of that).
6. Download `cause_outputs/cause_results.zip`.

Every stage is checkpointed. If a run is interrupted, create a new version with the previous version's output attached as input. Finished stages are restored and skipped.

No TransformerLens or sae-lens is needed: the model runs through Hugging Face `transformers`, and the Gemma Scope weights load directly from `google/gemma-scope-2b-pt-res`. The log prints an **SAE identity check**: in our run, 10 of 10 of v1's top features were recovered, confirming the same SAE.

Run the tests locally (CPU only):

```bash
pip install -r requirements.txt
python tests/test_extra.py && python tests/test_addon.py && python tests/test_harness.py
```

---

## What changed from v1

| v1 | v2 |
|---|---|
| Random answer-level split (both answers of a question could straddle train/test) | Question-grouped CV + an external set with zero question overlap. The 0.99 survives (0.993 / 0.994) |
| "Hedging is the leading explanation" | Tested directly: hedging differs strongly between classes, but carries only 1.9% of the logit gap. Erasing it costs 0.030 AUROC. **Claim withdrawn** |
| Causal test = steering generation, judged by the same yes-biased model | Interventions on the **classifier's** inputs (ablation, erasure) vs random nulls. Steering kept as a secondary question, judged by external NLI |
| Token-level Welch t-test on SHAP values | Exact linear attribution, answer- and question-level aggregation, sign-flip permutation, cluster-robust OLS |
| Top features from mean differences, labelled "the features the probe relies on" | Ranked by exact attribution to the probe's logit |
| One classifier, one dataset | Positive and negative controls, layers 6/12/18, HaluEval-QA as a second benchmark |

`legacy_v1/` holds the original code and outputs unchanged (the screenshot previously misnamed `14096` is renamed to `14906`, the feature it actually shows).

---

## Data and licenses

- Code: MIT (see `LICENSE`).
- `results/*.csv` contain answer text derived from **MedHallu** (UTAustin-AIHealth/MedHallu) and **HaluEval**. Check those datasets' licenses before redistributing.
- LLM-edited text was generated with **Gemma-2-2B-it** and is subject to the Gemma Terms of Use.
- Feature labels come from **Neuronpedia** (snapshot fetched by the pipeline at run time).

## Citation

```bibtex
@article{cause2026,
  title   = {CAUSE: An Intervention-Based Audit of Sparse-Autoencoder Safety Classifiers},
  author  = {Jagannatha, Chetan},
  journal = {IEEE Computational Intelligence Magazine},
  note    = {Under review},
  year    = {2026}
}
```
