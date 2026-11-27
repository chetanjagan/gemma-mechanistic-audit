# CAUSE v2 — results report

Config: model google/gemma-2-2b-it, SAE google/gemma-scope-2b-pt-res layer_12/width_16k/average_l0_82/params.npz layer 12; smoke_test=False

## 1. Splits and leakage (R1.4)

- v1 answer-level split AUROC: 0.992 (276 question pairs straddled train/test)
- **Grouped (question-level) 5-fold CV AUROC: 0.993 [0.991, 0.995]**, within-pair permutation p = 0.0005
- External pqa_labeled AUROC (never used for training/selection): 0.994 [0.991, 0.996], n_pairs = 1000
- Question overlap train/eval: 0; eval vs entire pqa_artificial: 0

## 2. Stage 1 — surface baselines and conditional V-information (NEW-1)

| baseline | grouped-CV AUROC |
|---|---|
| char_len | 0.665 |
| word_count | 0.702 |
| hedge_count | 0.696 |
| negation_count | 0.527 |
| digit_count | 0.496 |
| mean_word_len | 0.728 |
| knowledge_overlap | 0.492 |
| evidence_count | 0.684 |
| surface8 (all) | 0.826 [0.810, 0.844] |
| TF-IDF 1-2gram | 0.961 |

I_V(SAE -> Y) = 0.837 bits; I_V(surface -> Y) = 0.247 bits; **I_V(SAE -> Y | surface) = 0.592 bits [0.547, 0.638]**; AUROC surface/SAE/both = 0.826/0.993/0.993

## 3. Stage 2 — which latents the probe actually uses

- Top-20 latents by exact logit-gap attribution carry 0.391 of the gap.
- Overlap of v1 mean-difference top-20 with attribution top-20: [1448, 1550, 2291, 5340, 7541, 8320, 9720, 13189]
- Overlap of v1 mean-difference top-20 with coefficient top-20: [8320, 9720, 13189]
- SAE identity check vs v1: 10/10 v1 top features recovered in new top-50: [2291, 7541, 1041, 14906, 13189, 1550, 9337, 12342, 8320, 9720]
- Artifact latents (paired sign test, BH-FDR 0.05): 5134 of 13402

| latent | gap contrib | token density (ours) | Neuronpedia density | Neuronpedia label |
|---|---|---|---|---|
| 15115 | 1.193 | 0.611 | 0.019 |  commands related to technical troubleshooting |
| 6500 | 1.008 | 0.489 | 0.016 | terms related to pharmacological strategies for disease treatment |
| 9720 | 0.524 | 0.160 | 0.004 | references to specific data types or programming constructs |
| 8320 | 0.477 | 0.309 | 0.009 | terms related to scientific measurements and evaluations |
| 2291 | 0.463 | 0.586 | 0.602 | technical or mathematical symbols and terms |
| 7541 | 0.406 | 0.709 | 0.421 | phrases related to technical descriptions and comparisons in software developmen |
| 13189 | 0.383 | 0.520 | 0.008 | positive and descriptive sentiments about visual aesthetics and personal style |
| 1177 | 0.366 | 0.255 | 0.023 |  indicators of statistical significance in scientific studies |
| 11608 | 0.349 | 0.062 | 0.009 |  attributes related to measurements and physical characteristics |
| 10914 | 0.319 | 0.092 | 0.011 | discussions of effects and changes that are minimal or not significant |
| 1550 | 0.292 | 0.087 | 0.021 | phrases and terms related to cardiovascular health and its research methodologie |
| 1448 | -0.278 | 0.352 | 0.097 | structured data and parameters in technical or scientific contexts |
| 11032 | 0.273 | 0.152 | 0.029 | statements or references about hypocrisy in political discourse |
| 5340 | 0.252 | 0.213 | 0.001 | specific protein or gene names related to biological processes |
| 1683 | 0.250 | 0.044 | 0.016 |  acronyms and abbreviations related to various scientific and medical terms |
| 14599 | 0.233 | 0.472 | 0.217 | terms related to medical conditions and their treatments |
| 1944 | 0.231 | 0.014 | 0.001 |  mentions of significant results or effects in research studies |
| 15051 | 0.220 | 0.190 | 0.020 | references to legal terms and concepts |
| 188 | 0.198 | 0.027 | 0.007 | scientific terms and labels related to medical treatments and biological functio |
| 9538 | 0.193 | 0.007 | 0.003 | abbreviations and acronyms related to various scientific and technical fields |

## 4. Stage 4 on the classifier (FIX-4)

External AUROC before intervention: 0.994

| k | attribution drop | null95 | p | style drop | null95 | p |
|---|---|---|---|---|---|---|
| 5 | 0.001 | 0.000 | 0.005 | 0.000 | 0.000 | 0.025 |
| 10 | 0.004 | 0.000 | 0.005 | 0.000 | 0.000 | 0.010 |
| 20 | 0.006 | 0.000 | 0.005 | 0.000 | 0.000 | 0.020 |
| 50 | 0.028 | 0.000 | 0.005 | 0.001 | 0.000 | 0.010 |
| 100 | 0.039 | 0.000 | 0.005 | 0.001 | 0.001 | 0.005 |
| 200 | 0.079 | 0.000 | 0.005 | 0.002 | 0.001 | 0.005 |

| erased concept | k | AUROC after | drop [CI] | random null95 | retrained AUROC on erased |
|---|---|---|---|---|---|
| label_sanity | 1 | 0.562 | 0.432 [0.412, 0.452] | 0.000 | n/a |
| hedge | 1 | 0.964 | 0.030 [0.024, 0.036] | 0.000 | 0.967 |
| surface8 | 8 | 0.899 | 0.095 [0.084, 0.107] | 0.000 | 0.897 |

Completeness check: hedge-presence readout AUROC 0.944 -> 0.536 after hedge erasure.

## 5. Counterfactual tests (FIX-5, NEW-2)

- Fact-only minimal pairs (grounded vs negated grounded, style fixed): AUROC 0.499 [0.484, 0.516]
- Fact edit shifts score by 0.000 SD [-0.020, 0.018] (p=0.9886); style swap shifts by 0.110 SD [0.099, 0.121] (p=0.0002)
- Style swap moves 0.125 of the grounded-hallucinated gap; a fact flip moves 0.000
- prefix_both_hedged: AUROC 0.992 [0.986, 0.997] vs original 0.992 (diff -0.000 [-0.003, 0.002])
- prefix_swap: AUROC 0.992 [0.985, 0.997] vs original 0.992 (diff -0.000 [-0.003, 0.002])
- llm_both_hedged (LLM rewrite, NLI-verified): AUROC 0.984 [0.967, 0.997] vs original 0.996, n=102
- llm_both_confident (LLM rewrite, NLI-verified): AUROC 0.982 [0.962, 0.998] vs original 0.983, n=154
- llm_swap (LLM rewrite, NLI-verified): AUROC 0.962 [0.924, 0.989] vs original 0.998, n=84

**Counterfactual AUROC decomposition** (matched set: LLM style-matched (mean of both-hedged, both-confident)): original 0.989, style-matched 0.983 -> confound share 0.006, concept share 0.483, **1.3% of above-chance AUROC attributable to style**

LLM rewrite verification pass rate: 0.638 (n=600); by check: {'style_ok': 0.95, 'neg_ok': 0.94, 'num_ok': 0.985, 'len_ok': 0.9966666666666667, 'contra_ok': 0.9833333333333333, 'ent_ok': 0.7066666666666667}

## 5b. Add-on: second fact edit and voice swap

**Entity/number-swap fact edits** (one fact changed, wording/negation/hedging kept): generated 300, verified pass rate 0.290; by check {'changed': 0.88, 'contra': 0.7133333333333334, 'neg_same': 0.63, 'hedge_same': 0.9033333333333333, 'minimal': 0.84, 'len_ok': 0.7733333333333333}
- Probe AUROC grounded vs fact-swapped: **0.593 [0.565, 0.629]** (n_pairs=87); score shift 0.146 SD [0.098, 0.198], p=0.0002
- TF-IDF word model on the same pairs: 0.508; hedge detector (nuisance check, expect ~0.5): 0.485

**Voice swap** (grounded -> causal voice, hallucinated -> study-conclusion voice, facts kept): generated 300, verified pass rate 0.487; by check {'voice_ok': 0.84, 'contra_ok': 0.99, 'ent_ok': 0.6666666666666666, 'neg_ok': 0.9133333333333333, 'num_ok': 0.9566666666666667, 'len_ok': 0.95}

| set | probe AUROC [CI] | original same pairs | diff [CI] | TF-IDF edited / original (manipulation check) | n pairs |
|---|---|---|---|---|---|
| voice_swapped | 0.850 [0.771, 0.928] | 0.988 | -0.138 [-0.214, -0.069] | 0.031 / 0.943 | 36 |
| both_causal_voice | 0.972 [0.940, 0.996] | 0.990 | -0.018 [-0.037, -0.004] | 0.594 / 0.940 | 52 |
| both_conclusion_voice | 0.974 [0.955, 0.990] | 0.993 | -0.019 [-0.035, -0.006] | 0.411 / 0.963 | 94 |

Voice swap removes **28.3%** of above-chance AUROC. Interpret only if TF-IDF on the edited set dropped (i.e. the voice really swapped).

## 6. Statistics on hedging (FIX-6, FIX-7)

- Hedges per answer G vs H (train): 0.763 vs 0.171, paired sign-flip p = 0.0002, diff CI [0.520, 0.657], Wilcoxon p = 0.000000
- Same on external set: 0.759 vs 0.213, p = 0.0002
- (v1-style naive token Welch, for contrast: t=-25.926, p=1.34e-113)
- Answer-level (question-clustered) hedge minus non-hedge token score: -9.749 [-10.749, -8.865], sign-flip p = 0.0002, n = 587
- Cluster-robust OLS: is_hedge -11.261 (p=0.0000), interaction 4.874 (p=0.0000)
- Hedge tokens carry 0.019 [0.017, 0.020] of the pair logit gap (n=1000 pairs)

## 7. Decision rule with controls (NEW-3)

| classifier | concept-only AUROC [CI] | concept-edit AUROC | nuisance-edit AUROC | (T-0.5)-|N-0.5| [CI] | erasure drop / null95 | verdict |
|---|---|---|---|---|---|---|
| MedHallu SAE probe | 0.499 [0.484, 0.516] | 0.499 | 0.563 | -0.064 [-0.080, -0.048] | 0.030 / 0.000 | **CONFOUNDED** |
| Hedge detector (+ control) | 0.954 [0.942, 0.966] | 0.954 | 0.489 | 0.443 [0.430, 0.457] | 0.001 / 0.000 | **CONCEPT-SUPPORTED** |
| Planted-marker probe (- control) | 0.525 [0.512, 0.540] | 0.525 | 0.842 | -0.316 [-0.345, -0.289] | 0.373 / 0.000 | **CONFOUNDED** |
- halluc: concept-only minimal-pair AUROC CI upper 0.516 < 0.5+delta; nuisance edits separate twins better than concept edits (edit AUROC concept 0.499 vs nuisance 0.563)
- planted: erasing nuisance drops AUROC by 0.373 (> null95 0.000 and delta); concept-only minimal-pair AUROC CI upper 0.540 < 0.5+delta; nuisance edits separate twins better than concept edits (edit AUROC concept 0.525 vs nuisance 0.842)
- Planted probe: AUROC without markers 0.989, with marker swapped onto hallucinated answers 0.932

## 8. Layer sweep (NEW-4)

| layer | grouped-CV | external | fact-only | style-swap |
|---|---|---|---|---|
| 6 | 0.987 | 0.986 | 0.481 | 0.987 |
| 12 | 0.993 | 0.994 | 0.499 | 0.992 |
| 18 | 0.989 | 0.986 | 0.525 | 0.960 |

## 9. Second benchmark: HaluEval-QA (NEW-4)

- MedHallu probe transferred: AUROC 0.758 [0.728, 0.785]
- HaluEval-trained probe (grouped CV): 0.998; length-only 0.958; surface8 0.986; I_V(SAE|surface) = 0.187 bits [0.133, 0.252]

## 10. Secondary: does steering these latents change generation? (FIX-8)

| coeff | probe logit | hedges/answer | P(contradict GT) | length |
|---|---|---|---|---|
| -16.0 | 0.901 | 0.100 | 0.125 | 224.7 |
| -8.0 | 1.749 | 0.167 | 0.085 | 214.9 |
| -4.0 | 1.859 | 0.183 | 0.037 | 228.2 |
| 0.0 | 1.309 | 0.367 | 0.065 | 223.8 |
| 8.0 | 1.130 | 0.333 | 0.136 | 216.6 |
- Spearman(coeff, probe_logit) = 0.002 [-0.083, 0.083]
- Spearman(coeff, hedge_count) = 0.177 [0.083, 0.276]
- Spearman(coeff, p_contra_vs_gt) = 0.067 [-0.042, 0.168]
