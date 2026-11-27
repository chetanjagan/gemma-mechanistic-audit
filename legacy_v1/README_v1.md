> **Superseded.** This is the v1 README, kept for transparency. Its central claim (hedging as the leading explanation) was tested in v2 and largely rejected; see the main README.

# SAE-Based Medical Hallucination Detection: An Audit

**A mechanistic interpretability investigation into whether a sparse-autoencoder probe on Gemma-2-2B actually detects medical hallucination — or something else.**

---

## TL;DR

We trained a sparse-autoencoder-based probe on Gemma-2-2B's internal activations to detect hallucinations in medical Q&A, achieving **AUROC = 0.99** on the MedHallu benchmark. Instead of stopping there, we audited *why* the probe was scoring so well — and found strong evidence it is substantially detecting **lexical hedging register** (cautious vs. confident phrasing), not hallucination content itself. The audit is the actual contribution of this project, not the headline number.

---

## 1. Motivation

Medical LLMs that hallucinate — stating incorrect facts with confidence — are a patient-safety risk. Prior work (MedCF, MedEditBench, HalluSAE, SAFE) has explored using **sparse autoencoders (SAEs)** to find interpretable internal features that correlate with hallucination, then suppress them at generation time. This project replicates that pipeline end-to-end on a smaller, accessible model (Gemma-2-2B) and — critically — **stress-tests the resulting classifier** rather than taking a good score at face value.

This directly extends an earlier project ([`llm-sae-interpretability`](../llm-sae-interpretability)) that trained a from-scratch SAE on GPT-2 Small. Here we use **Gemma Scope**, Google DeepMind's production-quality pretrained SAE suite, to work at a more realistic scale.

---

## 2. System Overview

| Component | Choice | Why |
|---|---|---|
| Base model | Gemma-2-2B-it | Instruction-tuned, small enough for Kaggle T4×2, has full Gemma Scope SAE coverage |
| SAE | Gemma Scope, layer 12, 16k-width residual-stream SAE | Pretrained, production-quality, avoids re-deriving SAE training infrastructure |
| Benchmark | MedHallu (`UTAustin-AIHealth/MedHallu`) | 10,000 PubMedQA-derived Q&A pairs with systematically generated hallucinations, tiered by difficulty |
| Compute | Kaggle Notebook, T4×2, 30 GPU-hr/week quota | Free tier sufficient with careful checkpointing |

**Pipeline:**

```
MedHallu (Question, Knowledge, Ground Truth, Hallucinated Answer)
        │
        ▼
Zero-shot Gemma-2-2B judge  ──────────────►  Baseline (F1, confusion matrix)
        │
        ▼
Gemma Scope SAE (layer 12) feature extraction
        │
        ▼
Logistic regression probe on SAE features  ─►  AUROC
        │
        ▼
Mechanistic audit (Neuronpedia + hypothesis testing)  ─►  What is the probe really detecting?
        │
        ▼
Activation-steering mitigation attempt  ─►  Does suppressing the features change generation?
```

---

## 3. Zero-Shot Baseline

Gemma-2-2B was prompted directly (with proper chat-template formatting) to judge whether a given answer was hallucinated, given the question and background knowledge — the same protocol the MedHallu paper itself uses to benchmark models.

**Results (n=2000 binary examples, 1000 questions × 2 answer types):**

| Metric | Value |
|---|---|
| Precision | 0.492 |
| Recall | 0.872 |
| F1 | 0.629 |
| Predicted "hallucinated" rate | 86–90% |
| True hallucinated rate | 50% |

**Confusion matrix:**

```
              Predicted: No    Predicted: Yes
Actual: No         101              899
Actual: Yes        128              872
```

**Interpretation.** F1=0.629 looks respectable and lines up with the MedHallu paper's own reported ceiling for GPT-4o on hard-tier examples (F1=0.625). But the confusion matrix tells a different story: the judge says "hallucinated" 86–90% of the time almost regardless of the input. Specificity — the rate of correctly identifying *non*-hallucinated answers — is only **10.1%**.

**Balanced accuracy** = (Recall + Specificity) / 2 = (0.872 + 0.101) / 2 ≈ **48.7%** — chance level.

**Takeaway:** raw F1 substantially overstates the zero-shot judge's real discriminative ability once its strong "yes" bias is accounted for. This is a known failure mode of LLM-as-judge protocols and worth reporting explicitly rather than leading with F1 alone.

---

## 4. SAE Feature Discovery

For 1,800 stratified examples (600 per difficulty tier) from `pqa_artificial`, we extracted mean-pooled SAE feature activations over each answer's token span at layer 12, then computed the mean activation difference between hallucinated and grounded examples to rank features.

**Top hallucination-linked features** (by mean-activation-difference): `#2291, #7541, #14906, #1041, #12342, #16251, #9337, #12439, #1550, #14590, ...`

These same features were then used to train a **logistic regression probe** directly on the 16,384-dimensional SAE feature vectors.

**Probe performance:**

| Metric | Value |
|---|---|
| AUROC (in-distribution, `pqa_artificial` held-out split) | 0.991 |
| Cross-check AUROC (`pqa_labeled`, human-annotated, unseen during training) | 0.993 |
| Trivial length-only baseline AUROC | 0.666 |

A near-perfect AUROC on a task where even GPT-4o struggles (F1=0.625 on hard cases) is not something to publish uncritically. **Section 5 is the actual investigation of what's going on.**

---

## 5. The Mechanistic Audit

This is the core contribution of the project: a systematic, falsifiable investigation into whether the probe's high score reflects genuine hallucination detection.

### 5.1 Step 1 — Trivial length baseline

A logistic regression trained on nothing but answer character count scored AUROC = 0.666. This rules out length as the *sole* driver (it would need to be much closer to 0.99 for that), but doesn't clear the SAE probe of relying on some other structural artifact.

### 5.2 Step 2 — Independent interpretability cross-check (Neuronpedia)

We looked up the actual, independently-generated interpretability labels for the top implicated SAE features on [Neuronpedia](https://www.neuronpedia.org) (Google DeepMind's Gemma Scope explorer). If the probe were genuinely detecting hallucination, we would expect these features to correspond to medical/factual concepts.

| Feature | Neuronpedia's independent label | Activation density |
|---|---|---|
| #13189 | "positive and descriptive sentiments about visual aesthetics and personal style" | 0.79% |
| #14906 | "objects/tools related to eating or handling food" / "scientific or technical descriptions... specialized jargon" | 32.7% |
| #1041 | "technical terms and concepts related to programming or data structures" | 42.7% |
| #7541 | "phrases related to technical descriptions and comparisons in software development contexts" | 42.1% |

**None of these are about medical facts, truthfulness, or hallucination.** Two of them fire on 30–40% of *all* tokens the model processes — an extremely generic, non-specific signal, not a targeted "hallucination detector." Feature #13189 also appeared independently in the top-20 features ranked by the probe's logistic regression coefficients, meaning two different feature-selection methods converged on the same topically-unrelated feature. That convergence is a real signal — just not the signal we were hoping for.

### 5.3 Step 3 — Verbatim-source-text hypothesis (tested and refuted)

**Hypothesis:** *Ground Truth* answers might be lifted near-verbatim from the paper's Knowledge context, while *Hallucinated* answers are freshly LLM-paraphrased — meaning the probe could be detecting "quoted vs. generated text" rather than "true vs. false."

**Test:** for 200 examples, check whether each answer type appears as a substring inside its Knowledge field.

| | Verbatim match rate |
|---|---|
| Ground Truth | 1 / 200 |
| Hallucinated Answer | 2 / 200 |

Both rates are statistically indistinguishable and near zero. **This hypothesis is refuted** — both answer types are paraphrased/generated, not one authentic and one synthetic. Discarded cleanly by direct test rather than by argument.

### 5.4 Step 4 — Lexical hedging frequency (the leading explanation)

**Hypothesis:** real scientific writing (Ground Truth, derived from PubMedQA conclusions) tends to hedge — "may," "suggests," "appears," "possibly" — while LLM-generated hallucinations tend to state claims confidently and declaratively.

**Test:** count hedge-word and negation-word frequency per answer, averaged over 500 examples.

| Metric | Ground Truth | Hallucinated | Ratio |
|---|---|---|---|
| Hedge words / answer | 0.434 | 0.076 | **5.7×** |
| Negation words / answer | 0.276 | 0.262 | ~1.0× (no meaningful difference) |

**This is the leading explanation.** The 5.7× gap in hedging frequency is large, directly measurable, and mechanistically consistent with everything found in Steps 1–3:

- It explains why the implicated SAE features look like generic "register" or "prose style" features rather than fact-specific features — hedging is a stylistic/syntactic property, and SAEs trained on general text would be expected to encode it as a broad linguistic feature, not a narrow medical one.
- It explains why the probe's AUROC held up (even improved slightly) on the human-annotated cross-check — because `pqa_labeled` was constructed with the same underlying hedged-vs-confident asymmetry as `pqa_artificial`.
- It explains why activation steering produced no reliable mitigation effect (Section 6) — suppressing "confident-sounding phrasing" features doesn't change whether the underlying claim is true or false.
- Negation frequency was tested and ruled out as a contributing factor, despite MedHallu's construction method involving claim-flipping — a plausible-sounding alternative hypothesis that the data did not support.

### 5.5 Summary of the audit

| Test | Result | Conclusion |
|---|---|---|
| Length-only baseline | AUROC 0.666 | Rules out length as sole cause |
| Neuronpedia feature cross-check | Features are generic register/sentiment, not medical | Probe likely not using factual content |
| Verbatim-source hypothesis | 1/200 vs 2/200 — no difference | Refuted |
| Hedge-word frequency | 0.434 vs 0.076 (5.7×) | **Leading, well-supported explanation** |
| Negation frequency | 0.276 vs 0.262 — no difference | Ruled out |

---

## 6. Mitigation via Activation Steering

We attempted to suppress the top hallucination-linked SAE features directly on the residual stream during generation, using **direct decoder-direction steering**:

```
h_steered = h + coeff · Σ(decoder_direction_i)   for i in top-K implicated features
```

This is more numerically stable than an encode→modify→decode round-trip, which was found (in the companion GPT-2 project) to distort unrelated features at higher coefficients.

**Coefficient sweep (n=20 questions per coefficient):**

| Coefficient | Hallucination rate (self-judged) |
|---|---|
| 0.0 (baseline) | 90.0% |
| −4.0 | 85.0% |
| −8.0 | 90.0% |
| −16.0 | 90.0% |

**No monotonic dose-response relationship.** With n=20 per condition, the standard error on a ~90% rate is roughly ±6–7 percentage points — the dip at coefficient=−4.0 is not distinguishable from noise. This null result is **consistent with, and expected given**, Section 5's finding: if the suppressed features encode writing register rather than factual content, there is no reason suppressing them should reduce actual hallucination rate.

---

## 7. Honest Limitations

- **Self-judging confound.** The same model (Gemma-2-2B) both generates answers and judges whether they're hallucinated in the mitigation experiment. This is a known confound in LLM-as-judge evaluation and was not fully eliminated here.
- **Layer 12 was not exhaustively swept.** It was a reasonable a priori choice (slightly past the midpoint of 26 layers) but other layers might show a cleaner hallucination-specific signal.
- **Hedging-frequency explanation is well-supported but not proven exhaustive.** Other unexamined stylistic factors (e.g. sentence complexity, passive voice frequency, specific medical terminology density) could also contribute and were not tested.
- **Small-scale compute.** All experiments ran on a free-tier Kaggle T4×2 quota (30 GPU-hr/week); sample sizes (particularly for the steering sweep, n=20) are small enough that some reported effects may not replicate at larger scale.

---

## 8. What This Project Actually Demonstrates

Not: *"a 99%-accurate medical hallucination detector."*

Instead: **a worked example of catching a plausible false positive before it becomes a false claim.** The methodology — cross-referencing implicated features against independent interpretability labels, systematically testing and discarding hypotheses about the underlying signal, and confirming a null result in mitigation is consistent with the audit's conclusion — is the transferable skill. A black-box evaluation would have reported AUROC=0.99 as an unqualified win; the mechanistic audit found the real story underneath it.

---

## 9. Evidence

Screenshots backing the two claims this project's conclusion rests on are in `screenshots/`:

| File | What it shows |
|---|---|
| `neuronpedia_feature_2291.png` | Independent interpretability label for the #1 implicated hallucination feature |
| `neuronpedia_feature_7541.png` | Independent label for a second implicated feature — generic software-dev register |
| `neuronpedia_feature_1041.png` | Independent label for a third implicated feature — programming/data-structure jargon |
| `neuronpedia_feature_13189.png` | The feature that showed up in *both* independent selection methods (mean-diff and probe coefficients) — unrelated sentiment content |
| `confusion_matrix_output.png` | Raw Kaggle output showing the zero-shot judge's TN/FP/FN/TP breakdown (Section 3) |
| `hedge_word_test_output.png` | Raw output of the hedge-word frequency test — the 5.7× gap that is this project's leading finding (Section 5.4) |
| `probe_roc_curve.png` | ROC curve for the SAE probe (AUC=0.999) — included as visual confirmation of just how suspiciously clean the separation is, motivating the audit in Section 5 |
| `probe_decision_space.png` | KDE plot of predicted probabilities for grounded vs. hallucinated answers — near-total separation into two tight clusters at 0.0 and 1.0, the kind of separation a real hallucination-content classifier would not be expected to achieve, and a visual prompt for "what is actually being detected here?" |

These are the primary evidence for Section 5's audit — if you're skimming this repo, the four Neuronpedia screenshots plus the hedge-word output are the fastest way to verify the central claim without re-running anything.

---

## 10. How to Reproduce

```bash
pip install transformer_lens sae-lens datasets scikit-learn accelerate gradio
```

Requires a HuggingFace token (Gemma-2 is gated — accept the license at
`huggingface.co/google/gemma-2-2b-it` first) and, on Kaggle, an `HF_TOKEN` secret.

Run `hallu_full_pipeline_sessions_01_04.py` top to bottom (checkpointed after every expensive step — safe to resume across sessions). This is the **actually-executed, fixed version** — running it end-to-end reproduces every number in this README.

**Fixes applied during the real run** (beyond what's documented inline in the script's header comments):
- Forced single-GPU execution (`CUDA_VISIBLE_DEVICES=0`) — the original dual-T4 `device_map="auto"` setup caused intermittent multi-GPU deadlocks on Kaggle.
- `join_knowledge()` needed to additionally handle `numpy.ndarray` (not just Python `list`) — `datasets.to_pandas()` returns the Knowledge field as a NumPy array in some load paths, and the original list-only check silently passed it through unjoined.
- Added a `sanitize_value()` pass before every `json.dump()` — pandas/`datasets` records return NumPy scalar types (`int64`, `float64`) for several fields, which raise `TypeError: Object of type int64 is not JSON serializable` unless cast to native Python types first.
- Added `center_unembed=False, fold_ln=False, center_writing_weights=False` to `HookedTransformer.from_pretrained()` — Gemma-2's logit softcapping conflicts with TransformerLens's default weight-processing/folding, and disabling it was necessary for correct half-precision loading.
- Made `build_chat_tokens()` defensive against both plain-tensor and `BatchEncoding`-style returns from `apply_chat_template()`, and against 1D vs. 2D tensor shape — behavior differs across `transformers` versions.
- Loosened the "yes"/"no" parser: increased `max_new_tokens` to 15 and strip `*`/`"` before matching, since Gemma sometimes wraps its one-word answer in markdown emphasis or quotes (e.g. `**Yes**`).
- Aligned the feature-extraction prompt format in `extract_sae_features()` with the actual generation-time instruction format (rather than the separate detection-prompt template), so extracted features reflect the same context the model sees during real generation.
- Added `gc.collect()` / `torch.cuda.empty_cache()` between coefficients in the steering sweep to avoid CUDA OOM on repeated hook-based generation.

Key outputs land in `checkpoints/`:

```
baseline_metrics.json          — zero-shot judge F1, confusion matrix
feature_diff_results.json      — top hallucination/grounded features by mean-activation-difference
sae_probe.pkl                  — trained logistic regression probe
probe_results.json             — AUROC (in-distribution + cross-check), length-baseline AUROC
mitigation_summary.json        — steering results
coefficient_sweep.json         — dose-response sweep
```

---

## 11. References

- Bricken et al. (2023). *Towards Monosemanticity: Decomposing Language Models with Dictionary Learning.* Anthropic.
- Lieberum et al. (2024). *Gemma Scope: Open Sparse Autoencoders Everywhere All at Once on Gemma 2.* Google DeepMind.
- Pal et al. (2025). *MedHallu: A Comprehensive Benchmark for Detecting Medical Hallucinations in Large Language Models.*
- Various (2024–2026). *MedCF, MedEditBench, MultiMedEdit, MedMKEB* — medical knowledge-editing and hallucination-detection literature.
- Neuronpedia (Google DeepMind / EleutherAI). Independent SAE feature interpretability explorer: https://www.neuronpedia.org
