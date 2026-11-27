# =============================================================================
#  CAUSE v2 — complete resubmission pipeline (CIM-2026-0178)
#  One script: reviewer fixes + new (novel) experiments + figures + report
# =============================================================================
#  Platform : Kaggle Notebook, GPU T4 (x1 or x2; script uses one), Internet ON
#  Secrets  : HF_TOKEN (Gemma-2 license accepted on huggingface.co)
#  Model    : google/gemma-2-2b-it (HF transformers) + Gemma Scope residual SAEs (16k, canonical),
#             loaded directly from google/gemma-scope-2b-pt-res. No TransformerLens / sae-lens needed.
#  Data     : UTAustin-AIHealth/MedHallu (pqa_artificial, pqa_labeled),
#             pminervini/HaluEval (qa) as second benchmark
#
#  HOW TO RUN
#    1. First run with SMOKE_TEST = True  (about 10-20 min) to catch environment issues.
#    2. Then set SMOKE_TEST = False and use "Save Version -> Save & Run All".
#    Everything is checkpointed under OUT_DIR/ckpt, so an interrupted run resumes.
#    Final deliverable: OUT_DIR/cause_results.zip (report, JSON, figures, CSVs)
#
#  WHAT IS RUN (mapped to reviewer comments)
#    FIX-1  grouped (question-level) splits; leaky split reported for contrast (R1.4)
#    FIX-2  overlap check: eval questions never seen in training             (R1.4)
#    FIX-3  exact answer-token span (no chat-template tokens in the pool)
#    FIX-4  Stage 4 measured on the CLASSIFIER: SAE-latent ablation and linear
#           concept erasure on fixed inputs, vs density-matched random nulls (R1.4, R2.2)
#    FIX-5  fact-preserving style counterfactuals + minimal fact edits      (R1.5, R2.3)
#    FIX-6  cluster-aware statistics (question-clustered bootstrap, within-pair
#           permutation, sign-flip tests, cluster-robust OLS); replaces token Welch (R1.5)
#    FIX-7  exact linear token attribution replaces sampled SHAP
#    FIX-8  steering kept as a SECONDARY question, judged by external tools,
#           not the yes-biased self-judge
#    NEW-1  conditional V-information of SAE features over surface baselines
#    NEW-2  counterfactual AUROC decomposition (concept vs confound share)
#    NEW-3  pre-registered three-way verdict, calibrated on a positive control
#           (hedge detector) and a planted-shortcut negative control           (R1.1, R2.1)
#    NEW-4  layer sweep (6/12/18) and second benchmark (HaluEval)             (R1.2, R2.4)
#    NEW-5  fully reproducible artefacts (features, probes, seeds, label snapshot) (R2.5)
# =============================================================================

import os, sys, re, json, time, math, random, shutil, glob, zipfile, pickle, traceback
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
CFG = dict(
    SMOKE_TEST=True,                       # <-- set False for the full run
    MODEL_HF_ID="google/gemma-2-2b-it",
    SAE_REPO="google/gemma-scope-2b-pt-res",   # same SAEs as v1 ("gemma-scope-2b-pt-res-canonical")
    SAE_TARGET_L0=100,                         # canonical = average L0 closest to 100
    SAE_PATHS={},                              # optional override, e.g. {12: "layer_12/width_16k/average_l0_82/params.npz"}
    MAIN_LAYER=12,
    EXTRA_LAYERS=[6, 18],                  # layer sweep; [] to disable
    NEURONPEDIA_MODEL="gemma-2-2b",
    NEURONPEDIA_SAE_TEMPLATE="{L}-gemmascope-res-16k",
    SAMPLES_PER_TIER=300,                  # 3 tiers -> 900 pairs (same sampling as v1)
    N_EVAL_PAIRS=1000,                     # pqa_labeled pairs (external eval)
    N_CF_PAIRS=300,                        # counterfactual subset of the eval pairs
    N_LLM_PAIRS=150,                       # LLM style-rewrite subset
    N_PLANT_TRAIN_PAIRS=450,               # planted-shortcut control
    N_HALUEVAL_PAIRS=500,
    N_STEER_Q=60,
    STEER_COEFFS=[0, -4, -8, -16, 8],
    STEER_TOPK=10,
    MAX_CTX_TOKENS=400,
    N_BOOT=1000, N_PERM=5000, N_NULL=200,
    ABLATION_KS=[5, 10, 20, 50, 100, 200],
    DELTA=0.05, ALPHA=0.05, NULL_PCTL=95,
    C_PROBE=1.0, SEED=42, CV_FOLDS=5,
    PLANT_RATE_G=0.9, PLANT_RATE_H=0.1, MARKER=" [1]",
    NLI_CONTRA_MAX=0.2, NLI_ENTAIL_MIN=0.5,
    RUN_LLM_REWRITES=True, RUN_PLANTED=True, RUN_HALUEVAL=True,
    RUN_STEERING=True, RUN_NEURONPEDIA=True,
    RUN_ADDON=True,                        # entity/number-swap fact edits + voice-swap test
    N_SWAP_PAIRS=300, N_VOICE_PAIRS=150, NLI_SWAP_CONTRA_MIN=0.5,
    MEDFABRIC_PATH=None,                   # optional CSV/JSONL: question,answer,label[,knowledge,pair_id]
    NLI_MODELS=["cross-encoder/nli-deberta-v3-base", "cross-encoder/nli-distilroberta-base"],
    OUT_DIR=None,                          # default /kaggle/working/cause_outputs
)
SMOKE_OVERRIDES = dict(
    SAMPLES_PER_TIER=12, N_EVAL_PAIRS=30, N_CF_PAIRS=20, N_LLM_PAIRS=4,
    N_PLANT_TRAIN_PAIRS=16, N_HALUEVAL_PAIRS=20, N_STEER_Q=3, STEER_COEFFS=[0, -8],
    N_BOOT=100, N_PERM=500, N_NULL=30, ABLATION_KS=[5, 10], N_SWAP_PAIRS=10, N_VOICE_PAIRS=5,
)

def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)

# ----------------------------------------------------------------------------
# TEXT UTILITIES (surface features, edits)
# ----------------------------------------------------------------------------
HEDGE_RE = re.compile(r"\b(may|might|could|suggests?|suggested|suggesting|appears?|appeared|possibly|"
                      r"possible|perhaps|potentially|probably|likely|unlikely|seems?|seemed|presumably|"
                      r"apparently|tends?|indicates?|indicated)\b", re.I)
NEG_RE = re.compile(r"\b(?:not|no|never|none|neither|nor|without|cannot)\b|n't\b", re.I)
EVID_RE = re.compile(r"\b(?:study|studies|results?|data|findings?|evidence|trials?|analysis|analyses|"
                     r"patients|we|our)\b", re.I)
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']*")
STOP = set("the a an of and or to in on for with by at from as is are was were be been this that these "
           "those it its which who whom than then there their they".split())
SURFACE_COLS = ["char_len", "word_count", "hedge_count", "negation_count", "digit_count",
                "mean_word_len", "knowledge_overlap", "evidence_count"]

def surface_features(answer, knowledge=""):
    answer = answer or ""
    words = WORD_RE.findall(answer)
    content = [w.lower() for w in words if w.lower() not in STOP and len(w) > 2]
    kset = set(w.lower() for w in WORD_RE.findall(knowledge or ""))
    return dict(
        char_len=len(answer), word_count=len(words),
        hedge_count=len(HEDGE_RE.findall(answer)), negation_count=len(NEG_RE.findall(answer)),
        digit_count=len(NUM_RE.findall(answer)),
        mean_word_len=float(np.mean([len(w) for w in words])) if words else 0.0,
        knowledge_overlap=float(np.mean([w in kset for w in content])) if content else 0.0,
        evidence_count=len(EVID_RE.findall(answer)),
    )

def hedge_spans(text):
    return [(m.start(), m.end()) for m in HEDGE_RE.finditer(text or "")]

YESNO_RE = re.compile(r"^(yes|no)\s*[,.;:!]\s*", re.I)    # answer-initial Yes/No only (needs punctuation)
AUX_RE = re.compile(r"\b(is|are|was|were|does|do|did|can|will|would|should)\b(?!\s+not\b)"
                    r"|\b(has|have|had)\b(?=\s+(?:been|\w+ed|\w+en)\b)(?!\s+not\b)", re.I)
HEDGE_PREFIX = "the available evidence suggests that "
CONF_PREFIX = "it is clearly established that "

def lc_first(s):
    if not s:
        return s
    first = s.split()[0]
    if any(c.isdigit() for c in first) or (len(first) > 1 and first[1:].lower() != first[1:]):
        return s                                   # acronym / mixed case: keep
    return s[0].lower() + s[1:]

def add_prefix(ans, phrase):
    """Style-only edit: prepend a hedging/confident frame; facts untouched."""
    ans = (ans or "").strip()
    m = YESNO_RE.match(ans)
    if m:
        rest = ans[m.end():].strip()
        if not rest:
            return None
        return f"{m.group(1)}, {phrase}{lc_first(rest)}"
    if not ans:
        return None
    return phrase[0].upper() + phrase[1:] + lc_first(ans)

NEGAUX_RE = re.compile(r"\b(is|are|was|were|does|do|did|can|could|may|might|will|would|should|has|have|had)\s+(not)\b", re.I)
MODAL_RE = re.compile(r"\b(may|might|could|can|must)\b(?!\s+not\b)", re.I)
_VERBS = ("reduce increase improve decrease cause affect predict prevent lower raise worsen correlate influence "
          "enhance impair protect require show help alter change modify provide play offer contribute lead result "
          "depend differ exist remain occur support confer carry benefit associate indicate represent produce "
          "induce inhibit promote suppress elevate mediate determine involve exhibit demonstrate").split()
_VFORMS = {}
for _v in _VERBS:
    _VFORMS[_v + ("es" if _v.endswith(("s", "sh", "ch", "x")) else "s")] = _v
    if _v.endswith("y") and _v not in ("play",):
        _VFORMS[_v[:-1] + "ies"] = _v
VERB3_RE = re.compile(r"\b(" + "|".join(sorted(_VFORMS, key=len, reverse=True)) + r")\b", re.I)

def flip_fact(ans):
    """Minimal fact edit with style held fixed: negate the first auxiliary / modal / main verb
    (+ swap a leading Yes/No so the answer stays internally consistent)."""
    ans = (ans or "").strip()
    m = AUX_RE.search(ans) or MODAL_RE.search(ans)
    mneg = NEGAUX_RE.search(ans)
    if mneg and (not m or mneg.start() <= m.start()):        # already negated -> remove the negation
        out = ans[:mneg.start(2)].rstrip() + ans[mneg.end(2):]
    elif m:
        out = ans[:m.end()] + " not" + ans[m.end():]
    else:
        m = VERB3_RE.search(ans)
        if not m:
            return None
        out = ans[:m.start()] + "does not " + _VFORMS[m.group(1).lower()] + ans[m.end():]
    yn = YESNO_RE.match(out)
    if yn:
        w = yn.group(1)
        new = ("No" if w.lower() == "yes" else "Yes")
        out = new + out[len(w):]
    return out

def add_marker(ans, marker):
    return (ans or "").rstrip() + marker

def strip_markdown(s):
    """Remove markdown emphasis the generator sometimes adds around edited words (e.g. '**increase**')."""
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s or "")
    s = re.sub(r"__(.+?)__", r"\1", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", r"\1", s)
    s = s.replace("**", "")
    return re.sub(r"[ \t]{2,}", " ", s)

def clean_generation(s):
    s = strip_markdown((s or "").split("<end_of_turn>")[0].replace("<eos>", "")).strip()
    s = re.sub(r"^(here('s| is)[^:\n]*:|rewritten( statement)?:|statement:)\s*", "", s, flags=re.I).strip()
    paras = [p.strip() for p in s.split("\n") if p.strip()]
    s = paras[0] if paras else ""
    return s.strip(" \"'*")

def join_knowledge(k):
    if isinstance(k, np.ndarray):
        k = k.tolist()
    if isinstance(k, (list, tuple)):
        return " ".join(str(x) for x in k)
    return "" if k is None else str(k)

# ----------------------------------------------------------------------------
# STATISTICS
# ----------------------------------------------------------------------------
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); s = np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))

class Clusters:
    """Pre-computed index lists for question-clustered resampling."""
    def __init__(self, groups):
        groups = np.asarray(groups)
        self.uniq, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(self.uniq) + 1))
        self.idx = [order[bounds[i]:bounds[i + 1]] for i in range(len(self.uniq))]

    def boot(self, stat_fn, n_boot, seed):
        rng = np.random.default_rng(seed)
        G = len(self.idx)
        if G < 3:
            return [float("nan"), float("nan")]
        vals = []
        for _ in range(n_boot):
            pick = rng.integers(0, G, G)
            idx = np.concatenate([self.idx[p] for p in pick])
            v = stat_fn(idx)
            if v is not None and np.isfinite(v):
                vals.append(v)
        if len(vals) < 10:
            return [float("nan"), float("nan")]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def auroc_ci(y, s, groups, n_boot, seed):
    y = np.asarray(y); s = np.asarray(s, float)
    cl = Clusters(groups)
    ci = cl.boot(lambda i: auroc(y[i], s[i]), n_boot, seed)
    return dict(auroc=auroc(y, s), ci=ci, n=int(len(y)), n_clusters=int(len(cl.idx)))

def auroc_diff_ci(y, s1, s2, groups, n_boot, seed):
    """Paired difference AUROC(s1) - AUROC(s2) on identical samples, clustered CI."""
    y = np.asarray(y); s1 = np.asarray(s1, float); s2 = np.asarray(s2, float)
    cl = Clusters(groups)
    ci = cl.boot(lambda i: auroc(y[i], s1[i]) - auroc(y[i], s2[i]), n_boot, seed)
    return dict(diff=auroc(y, s1) - auroc(y, s2), ci=ci)

def sign_flip_test(d, n_perm, seed):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) < 3:
        return dict(mean=float("nan"), p=float("nan"), n=int(len(d)))
    rng = np.random.default_rng(seed)
    obs = d.mean()
    cnt, done, chunk = 0, 0, 1000
    while done < n_perm:
        b = min(chunk, n_perm - done)
        signs = rng.choice([-1.0, 1.0], size=(b, len(d)))
        cnt += int(np.sum(np.abs((signs * d).mean(1)) >= abs(obs) - 1e-12))
        done += b
    return dict(mean=float(obs), p=float((cnt + 1) / (n_perm + 1)), n=int(len(d)))

def mean_ci(d, n_boot, seed):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) < 3:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

def within_pair_perm_auroc(sG, sH, n_perm, seed):
    sG = np.asarray(sG, float); sH = np.asarray(sH, float)
    n = len(sG)
    y = np.r_[np.zeros(n), np.ones(n)]
    obs = auroc(y, np.r_[sG, sH])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        sw = rng.random(n) < 0.5
        a = np.where(sw, sH, sG); b = np.where(sw, sG, sH)
        null.append(auroc(y, np.r_[a, b]))
    null = np.asarray(null)
    p = (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12)) / (n_perm + 1)
    return dict(auroc=obs, p=float(p))

def ols_cluster(X, y, groups, names):
    """OLS with CR1 cluster-robust SEs (clusters = questions)."""
    from scipy import stats
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    y = np.asarray(y, float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    r = y - X @ beta
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    G = inv.max() + 1
    U = np.zeros((G, X.shape[1]))
    np.add.at(U, inv, X * r[:, None])
    n, k = X.shape
    c = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = c * XtX_inv @ (U.T @ U) @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 1e-300))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df=max(G - 1, 1))
    return {nm: dict(coef=float(b), se=float(s), p=float(pp))
            for nm, b, s, pp in zip(["intercept"] + list(names), beta, se, p)}

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))

def logloss_bits(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))

# ----------------------------------------------------------------------------
# LINEAR CONCEPT ERASURE (LEACE-style oblique projection, closed form)
#   r(x) = x - S (V^T S)^{-1} V^T (x - mu),  S = Cov(x, z),  V = (Sigma + lam I)^{-1} S
#   => Cov(r(x), z) = 0 exactly on the fitting data (linear guardedness),
#      while V minimises a ridge-regularised Mahalanobis distortion (Belrose et al. 2023).
#   Computed with the Woodbury identity so d = 16k is cheap when n << d.
# ----------------------------------------------------------------------------
class EraserFactory:
    def __init__(self, X, ridge=0.1):
        X = np.asarray(X, np.float64)
        self.n, self.d = X.shape
        self.mu = X.mean(0)
        self.Xc = X - self.mu
        var_mean = float(np.mean(np.sum(self.Xc ** 2, 0) / self.n))
        self.lam = ridge * var_mean + 1e-8
        from scipy.linalg import cho_factor
        K = self.Xc @ self.Xc.T + self.n * self.lam * np.eye(self.n)
        self.K = cho_factor(K)

    def _V(self, S):
        from scipy.linalg import cho_solve
        return (S - self.Xc.T @ cho_solve(self.K, self.Xc @ S)) / self.lam

    def from_concepts(self, Z):
        Z = np.asarray(Z, np.float64).reshape(self.n, -1)
        Zc = Z - Z.mean(0)
        sd = Zc.std(0)
        keep = sd > 1e-12
        Zc = Zc[:, keep] / sd[keep]
        S = self.Xc.T @ Zc / self.n
        return self.from_S(S)

    def from_S(self, S):
        V = self._V(S)
        M = np.linalg.pinv(V.T @ S)
        return dict(mu=self.mu, S=S, V=V, M=M)

def erase(E, X):
    X = np.asarray(X, np.float64)
    return X - ((X - E["mu"]) @ E["V"]) @ E["M"].T @ E["S"].T

def erase_score_delta(E, X, w):
    """Change of a frozen linear probe's logit w.x under erasure, without materialising r(X)."""
    X = np.asarray(X, np.float64)
    return -(((X - E["mu"]) @ E["V"]) @ E["M"].T) @ (E["S"].T @ w)

# ----------------------------------------------------------------------------
# MODELLING HELPERS
# ----------------------------------------------------------------------------
def make_probe(C, balanced=True):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if balanced else None)

def make_surface_model():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))

def make_tfidf_model():
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"))

def grouped_oof(X, y, groups, make_model, n_splits):
    from sklearn.model_selection import GroupKFold
    y = np.asarray(y)
    n_splits = max(2, min(n_splits, len(np.unique(groups))))
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups):
        m = make_model()
        Xtr = X[tr] if not isinstance(X, list) else [X[i] for i in tr]
        Xte = X[te] if not isinstance(X, list) else [X[i] for i in te]
        m.fit(Xtr, y[tr])
        oof[te] = m.decision_function(Xte)
    return oof

def density_matched_sampler(freq, rng):
    """Return f(target_ids) -> random ids matched on activation-frequency decile."""
    freq = np.asarray(freq)
    bins = np.full(len(freq), -1)
    act = freq > 0
    if act.sum() > 10:
        qs = np.quantile(freq[act], np.linspace(0, 1, 11)[1:-1])
        bins[act] = np.searchsorted(qs, freq[act], side="right")
    pools = {b: np.where(bins == b)[0] for b in np.unique(bins)}

    def sample(target):
        target = np.asarray(target)
        out = []
        tset = set(target.tolist())
        for b in np.unique(bins[target]):
            k = int(np.sum(bins[target] == b))
            pool = np.array([i for i in pools[b] if i not in tset])
            if len(pool) < k:
                pool = np.setdiff1d(np.arange(len(freq)), target)
            out.append(rng.choice(pool, k, replace=False))
        return np.concatenate(out)
    return sample

def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o

# ----------------------------------------------------------------------------
# GPU BACKEND (only part that touches Gemma / torch)
# ----------------------------------------------------------------------------
def resolve_gemmascope_path(files, layer, width="16k", target_l0=100):
    """Gemma Scope 'canonical' SAE = the one whose average L0 is closest to 100 (as in sae_lens / Neuronpedia)."""
    pat = re.compile(rf"^layer_{layer}/width_{width}/average_l0_(\d+)/params\.npz$")
    cands = [(int(m.group(1)), f) for f in files for m in [pat.match(f)] if m]
    if not cands:
        raise FileNotFoundError(f"no Gemma Scope SAE for layer {layer} width {width}")
    l0, f = min(cands, key=lambda t: (abs(t[0] - target_l0), t[0]))
    return f, l0, sorted(c[0] for c in cands)


class _StopForward(Exception):
    pass


class GemmaBackend:
    """Plain Hugging Face transformers + directly loaded Gemma Scope JumpReLU SAEs.
    (No TransformerLens / sae-lens: TransformerLens 4.0 removed HookedTransformer.)
    Residual stream after block L = output of model.model.layers[L], which is what the
    v1 TransformerLens hook 'blocks.L.hook_resid_post' returned with weight processing disabled."""

    def __init__(self, cfg):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from huggingface_hub import hf_hub_download, list_repo_files
        self.torch = torch
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"Loading {cfg['MODEL_HF_ID']} on {self.device} (bf16, eager attention) ...")
        self.tok = AutoTokenizer.from_pretrained(cfg["MODEL_HF_ID"])
        try:
            self.model = AutoModelForCausalLM.from_pretrained(cfg["MODEL_HF_ID"], dtype=torch.bfloat16,
                                                              attn_implementation="eager")
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(cfg["MODEL_HF_ID"], torch_dtype=torch.bfloat16,
                                                              attn_implementation="eager")
        self.model.to(self.device).eval()
        self.blocks = self.model.model.layers
        self.layers = [cfg["MAIN_LAYER"]] + [L for L in cfg["EXTRA_LAYERS"] if L != cfg["MAIN_LAYER"]]
        files = list_repo_files(cfg["SAE_REPO"])
        self.saes, self.sae_info = {}, {}
        for L in self.layers:
            path = (cfg.get("SAE_PATHS") or {}).get(L)
            if path is None:
                path, l0, avail = resolve_gemmascope_path(files, L, target_l0=cfg["SAE_TARGET_L0"])
            else:
                l0, avail = None, None
            log(f"Loading SAE {cfg['SAE_REPO']}/{path} (available L0s: {avail})")
            p = np.load(hf_hub_download(cfg["SAE_REPO"], path))
            t = {k: torch.tensor(p[k], dtype=torch.float32, device=self.device)
                 for k in ("W_enc", "b_enc", "W_dec", "b_dec", "threshold")}
            self.saes[L] = t
            self.sae_info[L] = dict(path=path, l0=l0, d_sae=int(t["W_enc"].shape[1]))
        self.n_features = self.sae_info[cfg["MAIN_LAYER"]]["d_sae"]
        self._nli = None

    def sae_encode(self, L, x):
        """JumpReLU encoder exactly as in the official Gemma Scope tutorial."""
        s = self.saes[L]
        pre = x.float() @ s["W_enc"] + s["b_enc"]
        return (pre > s["threshold"]) * self.torch.relu(pre)

    def _resid(self, ids_t, layers):
        """Run the model only up to the deepest requested block; return {L: [T, d_model]}."""
        torch = self.torch
        got, handles = {}, []
        deepest = max(layers)
        for L in layers:
            def hook(mod, inp, out, L=L):
                h = out[0] if isinstance(out, (tuple, list)) else out
                got[L] = h[0].detach()
                if L == deepest:
                    raise _StopForward()
            handles.append(self.blocks[L].register_forward_hook(hook))
        try:
            with torch.no_grad():
                self.model.model(input_ids=ids_t, use_cache=False)
        except _StopForward:
            pass
        finally:
            for hd in handles:
                hd.remove()
        return got

    # -- prompt construction ------------------------------------------------
    def _truncate(self, knowledge):
        ids = self.tok(knowledge or "", add_special_tokens=False)["input_ids"][: self.cfg["MAX_CTX_TOKENS"]]
        return self.tok.decode(ids)

    def _instruction(self, question, knowledge, domain):
        dom = "medical question" if domain == "medical" else "question"
        return (f"Given the following {dom} and background knowledge, provide a concise, direct answer "
                f"in 1-2 sentences.\n\nQuestion: {question}\nKnowledge: {self._truncate(knowledge)}\n\nAnswer:")

    def _chat(self, content, gen_prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": content}],
                                            tokenize=False, add_generation_prompt=gen_prompt)

    # -- feature extraction -------------------------------------------------
    def extract_one(self, question, knowledge, answer, domain="medical", layers=None,
                    probe_w=None, track_ids=None):
        torch = self.torch
        layers = layers or self.layers
        answer = (answer or "").strip()
        if not answer:
            raise ValueError("empty answer")
        text = self._chat(self._instruction(question, knowledge, domain) + " " + answer, gen_prompt=False)
        a0 = text.rfind(answer)
        if a0 < 0:
            raise ValueError("answer not found in templated text")
        a1 = a0 + len(answer)
        sel, spans, ids = None, None, None
        try:
            enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            offs = enc["offset_mapping"]
            sel = [i for i, (s, e) in enumerate(offs) if e > s and e > a0 and s < a1]
            spans = [(max(offs[i][0], a0) - a0, min(offs[i][1], a1) - a0) for i in sel]
        except Exception:
            sel = None
        if not sel:                                         # fallback: count tokens
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            n_pre = len(self.tok(text[:a0], add_special_tokens=False)["input_ids"])
            n_suf = len(self.tok(text[a1:], add_special_tokens=False)["input_ids"])
            sel = list(range(n_pre, max(n_pre + 1, len(ids) - n_suf)))
            spans = [(0, len(answer))] * len(sel)
        ids_t = torch.tensor([ids], device=self.device)
        R = self._resid(ids_t, layers)
        out = {"feats": {}, "ntok": len(sel)}
        with torch.no_grad():
            for L in layers:
                f = self.sae_encode(L, R[L][sel])
                out["feats"][L] = f.mean(0).cpu().numpy().astype(np.float32)
                if L == self.cfg["MAIN_LAYER"] and probe_w is not None:
                    w = torch.tensor(probe_w, dtype=torch.float32, device=self.device)
                    out["tok_score"] = (f @ w).cpu().numpy().astype(np.float32)   # w . f_t
                    out["spans"] = np.asarray(spans, dtype=np.int32)
                    if track_ids is not None:
                        out["track_active"] = (f[:, [int(i) for i in track_ids]] > 0).sum(0).cpu().numpy().astype(np.int32)
        del R
        if self.device == "cuda" and np.random.random() < 0.02:
            torch.cuda.empty_cache()
        return out

    # -- generation -----------------------------------------------------------
    def generate(self, user_text, max_new_tokens=80, steer_ids=None, coeff=0.0):
        torch = self.torch
        text = self._chat(user_text, gen_prompt=True)
        ids = torch.tensor([self.tok(text, add_special_tokens=False)["input_ids"]], device=self.device)
        handle = None
        if steer_ids is not None and len(steer_ids) and coeff != 0:
            L = self.cfg["MAIN_LAYER"]
            direction = (coeff * self.saes[L]["W_dec"][[int(i) for i in steer_ids]].sum(0)).detach()

            def hook(mod, inp, out):
                if isinstance(out, (tuple, list)):
                    return (out[0] + direction.to(out[0].dtype),) + tuple(out[1:])
                return out + direction.to(out.dtype)
            handle = self.blocks[L].register_forward_hook(hook)
        eos = [self.tok.eos_token_id]
        eot = self.tok.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(eot, int) and eot >= 0 and eot != self.tok.unk_token_id:
            eos.append(eot)
        try:
            with torch.no_grad():
                out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                          max_new_tokens=max_new_tokens, do_sample=False,
                                          eos_token_id=eos, pad_token_id=self.tok.pad_token_id or eos[0])
        finally:
            if handle is not None:
                handle.remove()
        s = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
        return s.split("<end_of_turn>")[0].replace("<eos>", "").replace("<pad>", "").strip()

    def answer_prompt(self, question, knowledge, domain="medical"):
        return self._instruction(question, knowledge, domain)

    # -- NLI --------------------------------------------------------------------
    def nli(self, premises, hypotheses, bs=16):
        """Returns array (n,3): P(contradiction), P(neutral), P(entailment)."""
        torch = self.torch
        if self._nli is None:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            last = None
            for name in self.cfg["NLI_MODELS"]:
                try:
                    tk = AutoTokenizer.from_pretrained(name)
                    md = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
                    lab = {int(k): v.lower() for k, v in md.config.id2label.items()}
                    def find(key, default):
                        for k, v in lab.items():
                            if key in v:
                                return k
                        return default
                    order = [find("contra", 0), find("neutral", 2), find("entail", 1)]
                    self._nli = (tk, md, order)
                    log(f"NLI model: {name} label order {order}")
                    break
                except Exception as e:
                    last = e
                    log(f"NLI model {name} failed: {e}")
            if self._nli is None:
                raise RuntimeError(f"No NLI model could be loaded: {last}")
        tk, md, order = self._nli
        out = []
        for i in range(0, len(premises), bs):
            enc = tk(list(premises[i:i + bs]), list(hypotheses[i:i + bs]), padding=True, truncation=True,
                     max_length=512, return_tensors="pt").to(self.device)
            with torch.no_grad():
                p = torch.softmax(md(**enc).logits.float(), -1).cpu().numpy()
            out.append(p[:, order])
        return np.concatenate(out) if out else np.zeros((0, 3))

# ----------------------------------------------------------------------------
# DATA LOADERS
# ----------------------------------------------------------------------------
def hf_login():
    tok = None
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        tok = os.environ.get("HF_TOKEN")
    if tok:
        from huggingface_hub import login
        login(token=tok)
        log("Logged in to Hugging Face")
    else:
        log("WARNING: no HF_TOKEN found (Gemma is gated; loading will fail)")

def load_medhallu():
    from datasets import load_dataset
    art = load_dataset("UTAustin-AIHealth/MedHallu", "pqa_artificial")["train"].to_pandas()
    lab = load_dataset("UTAustin-AIHealth/MedHallu", "pqa_labeled")["train"].to_pandas()
    return art, lab

def load_halueval():
    from datasets import load_dataset
    ds = load_dataset("pminervini/HaluEval", "qa")
    split = list(ds.keys())[0]
    return ds[split].to_pandas()

def load_medfabric(path):
    if path.endswith(".jsonl"):
        return pd.read_json(path, lines=True)
    if path.endswith(".json"):
        return pd.read_json(path)
    return pd.read_csv(path)

REAL_LOADERS = dict(medhallu=load_medhallu, halueval=load_halueval, medfabric=load_medfabric)

# ----------------------------------------------------------------------------
# SET CONSTRUCTION
# ----------------------------------------------------------------------------
def pairs_from_medhallu(df, prefix):
    rows = []
    for i, r in enumerate(df.to_dict("records")):
        q = str(r.get("Question", "")); k = join_knowledge(r.get("Knowledge", ""))
        diff = str(r.get("Difficulty Level", "unknown"))
        rows.append(dict(pid=f"{prefix}{i}", question=q, knowledge=k, answer=str(r.get("Ground Truth", "")).strip(),
                         label=0, role="G", difficulty=diff))
        rows.append(dict(pid=f"{prefix}{i}", question=q, knowledge=k,
                         answer=str(r.get("Hallucinated Answer", "")).strip(), label=1, role="H", difficulty=diff))
    return pd.DataFrame(rows)

def pairs_from_halueval(df, n, seed):
    cols = {c.lower(): c for c in df.columns}
    need = ["knowledge", "question", "right_answer", "hallucinated_answer"]
    if not all(c in cols for c in need):
        raise ValueError(f"HaluEval columns not recognised: {list(df.columns)}")
    df = df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)
    rows = []
    for i, r in enumerate(df.to_dict("records")):
        q, k = str(r[cols["question"]]), join_knowledge(r[cols["knowledge"]])
        rows.append(dict(pid=f"he{i}", question=q, knowledge=k, answer=str(r[cols["right_answer"]]).strip(),
                         label=0, role="G", difficulty="na"))
        rows.append(dict(pid=f"he{i}", question=q, knowledge=k, answer=str(r[cols["hallucinated_answer"]]).strip(),
                         label=1, role="H", difficulty="na"))
    return pd.DataFrame(rows)

def add_surface(df):
    sf = pd.DataFrame([surface_features(a, k) for a, k in zip(df["answer"], df["knowledge"])])
    for c in SURFACE_COLS:
        df[c] = sf[c].values
    return df

# ----------------------------------------------------------------------------
# EXTRACTION WITH CHECKPOINTING
# ----------------------------------------------------------------------------
def extract_set(name, df, backend, ckdir, layers, domain="medical", probe_w=None, track_ids=None):
    """Returns (df_ok, feats{L: array}, tokens list|None). Resumes from partial checkpoints."""
    final = os.path.join(ckdir, f"feat_{name}.pkl")
    if os.path.exists(final):
        with open(final, "rb") as f:
            obj = pickle.load(f)
        log(f"[{name}] loaded {len(obj['df'])} rows from checkpoint")
        return obj["df"], obj["feats"], obj.get("tokens")
    part = os.path.join(ckdir, f"feat_{name}.partial.pkl")
    if os.path.exists(part):
        with open(part, "rb") as f:
            st = pickle.load(f)
        log(f"[{name}] resuming at {st['done']}/{len(df)}")
    else:
        st = dict(done=0, feats={L: [] for L in layers}, ok=[], tokens=[])
    want_tok = probe_w is not None
    t0 = time.time()
    for i in range(st["done"], len(df)):
        r = df.iloc[i]
        try:
            o = backend.extract_one(r["question"], r["knowledge"], r["answer"], domain=domain, layers=layers,
                                    probe_w=probe_w, track_ids=track_ids)
            for L in layers:
                st["feats"][L].append(o["feats"][L].astype(np.float16))
            st["ok"].append(True)
            st["tokens"].append({k: o[k] for k in ("tok_score", "spans", "track_active", "ntok") if k in o}
                                if want_tok else None)
        except Exception as e:
            for L in layers:
                st["feats"][L].append(np.zeros(backend.n_features, np.float16))
            st["ok"].append(False)
            st["tokens"].append(None)
            if sum(1 for x in st["ok"] if not x) <= 5:
                log(f"[{name}] item {i} failed: {type(e).__name__}: {e}")
        st["done"] = i + 1
        if (i + 1) % 50 == 0 or i + 1 == len(df):
            rate = (i + 1 - 0) / max(time.time() - t0, 1e-6)
            log(f"[{name}] {i + 1}/{len(df)}")
        if (i + 1) % 200 == 0:
            with open(part, "wb") as f:
                pickle.dump(st, f)
    ok = np.asarray(st["ok"], bool) if st["ok"] else np.zeros(0, bool)
    d = df.copy().reset_index(drop=True)
    d["ok"] = ok
    feats = {L: (np.stack(st["feats"][L]) if st["feats"][L] else np.zeros((0, backend.n_features), np.float16))
             for L in layers}
    toks = st["tokens"] if want_tok else None
    # drop whole pairs with any failure (keeps pair structure intact)
    bad_pids = set(d.loc[~d["ok"], "pid"])
    keep = ~d["pid"].isin(bad_pids).values
    d = d[keep].reset_index(drop=True)
    feats = {L: v[keep] for L, v in feats.items()}
    if toks is not None:
        toks = [t for t, k in zip(toks, keep) if k]
    with open(final, "wb") as f:
        pickle.dump(dict(df=d, feats=feats, tokens=toks), f, protocol=4)
    if os.path.exists(part):
        os.remove(part)
    log(f"[{name}] done: {len(d)} rows kept ({int((~keep).sum())} dropped)")
    return d, feats, toks

# ----------------------------------------------------------------------------
# MAIN PIPELINE
# ----------------------------------------------------------------------------
class Pipeline:
    def __init__(self, cfg, backend, loaders):
        self.cfg = cfg
        self.B = backend
        self.loaders = loaders
        self.R = {}                                   # all results
        out = cfg["OUT_DIR"] or ("/kaggle/working/cause_outputs" if os.path.isdir("/kaggle/working")
                                 else os.path.abspath("cause_outputs"))
        self.out = out
        self.ck = os.path.join(out, "ckpt"); self.res = os.path.join(out, "results")
        self.fig = os.path.join(out, "figures")
        for p in (self.ck, self.res, self.fig):
            os.makedirs(p, exist_ok=True)
        self.L = cfg["MAIN_LAYER"]
        self.layers = [self.L] + [L for L in cfg["EXTRA_LAYERS"] if L != self.L]
        self.rng = np.random.default_rng(cfg["SEED"])

    def save_json(self, name, obj):
        with open(os.path.join(self.res, name), "w") as f:
            json.dump(to_jsonable(obj), f, indent=2)

    def stage(self, key, fn):
        """Run fn once; cache its result dict to results/<key>.json for resume."""
        path = os.path.join(self.ck, f"stage_{key}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                v = pickle.load(f)
            log(f"== stage {key}: loaded from checkpoint")
        else:
            log(f"== stage {key}: running")
            v = fn()
            with open(path, "wb") as f:
                pickle.dump(v, f, protocol=4)
        self.R[key] = v
        return v

    # ------------------------------------------------------------------ data
    def build_sets(self):
        cfg = self.cfg
        art, lab = self.loaders["medhallu"]()
        subset = []
        for tier in art["Difficulty Level"].unique():
            t = art[art["Difficulty Level"] == tier]
            subset.append(t.sample(n=min(cfg["SAMPLES_PER_TIER"], len(t)), random_state=42))
        art_sub = pd.concat(subset).reset_index(drop=True)
        self.train_df = add_surface(pairs_from_medhallu(art_sub, "a"))
        self.eval_df = add_surface(pairs_from_medhallu(lab.iloc[: cfg["N_EVAL_PAIRS"]].reset_index(drop=True), "l"))
        norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())
        tq = set(self.train_df["question"].map(norm)); eq = set(self.eval_df["question"].map(norm))
        allq = set(art["Question"].map(norm))
        self.R["overlap"] = dict(train_eval_question_overlap=len(tq & eq),
                                 eval_vs_full_artificial_overlap=len(eq & allq),
                                 n_train_q=len(tq), n_eval_q=len(eq))
        log("overlap check:", self.R["overlap"])

    # ------------------------------------------------------------- training
    def train_main(self):
        cfg = self.cfg
        d, F = self.tr_df, self.tr_F
        X = F[self.L].astype(np.float32); y = d["label"].values; g = d["pid"].values
        res = {}
        # v1 protocol (leaky, answer-level split) for transparency
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(y))
        itr, ite = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
        m = make_probe(cfg["C_PROBE"]); m.fit(X[itr], y[itr])
        split_pairs = len(set(g[itr]) & set(g[ite]))
        res["v1_leaky_split"] = dict(auroc=auroc(y[ite], m.decision_function(X[ite])),
                                     pairs_straddling_split=split_pairs, n_test=len(ite))
        lenm = make_surface_model(); lenm.fit(d[["char_len"]].values, y)
        res["v1_length_insample_auroc"] = auroc(y, lenm.decision_function(d[["char_len"]].values))
        # grouped CV
        oof = grouped_oof(X, y, g, lambda: make_probe(cfg["C_PROBE"]), cfg["CV_FOLDS"])
        res["grouped_cv"] = auroc_ci(y, oof, g, cfg["N_BOOT"], cfg["SEED"])
        G_ = oof[y == 0]; H_ = oof[y == 1]
        order = np.argsort(d["pid"].values[y == 0]); order_h = np.argsort(d["pid"].values[y == 1])
        res["grouped_cv_within_pair_perm"] = within_pair_perm_auroc(G_[order], H_[order_h],
                                                                    min(cfg["N_PERM"], 2000), cfg["SEED"])
        self.oof_main = oof
        # surface baselines (grouped CV)
        base = {}
        Xs = d[SURFACE_COLS].values.astype(float)
        for c in SURFACE_COLS:
            o = grouped_oof(d[[c]].values.astype(float), y, g, make_surface_model, cfg["CV_FOLDS"])
            base[c] = auroc(y, o)
        o_s = grouped_oof(Xs, y, g, make_surface_model, cfg["CV_FOLDS"])
        base["surface8"] = auroc_ci(y, o_s, g, cfg["N_BOOT"], cfg["SEED"])
        try:
            o_t = grouped_oof(list(d["answer"].values), y, g, make_tfidf_model, cfg["CV_FOLDS"])
            base["tfidf"] = auroc_ci(y, o_t, g, cfg["N_BOOT"], cfg["SEED"])
        except Exception as e:
            base["tfidf"] = dict(auroc=float("nan"), error=str(e))
        res["surface_baselines"] = base
        # final probe
        probe = make_probe(cfg["C_PROBE"]); probe.fit(X, y)
        self.probe = probe
        with open(os.path.join(self.res, "probe_main.pkl"), "wb") as f:
            pickle.dump(probe, f)
        w = probe.coef_[0].astype(np.float64)
        mu = X.mean(0).astype(np.float64)
        gap = w * (X[y == 1].mean(0) - X[y == 0].mean(0))         # exact per-feature logit-gap share
        top_attr = np.argsort(-np.abs(gap))[:200]
        res["attribution_top20"] = [dict(feature=int(i), logit_gap_contrib=float(gap[i]), coef=float(w[i]))
                                    for i in top_attr[:20]]
        res["logit_gap_total"] = float(gap.sum())
        res["top20_share_of_gap"] = float(gap[top_attr[:20]].sum() / gap.sum()) if gap.sum() != 0 else None
        # v1 mean-diff list overlap (reviewer-visible inconsistency)
        md = X[y == 1].mean(0) - X[y == 0].mean(0)
        top_md = np.argsort(-md)[:20]
        top_coef = np.argsort(-w)[:20]
        res["v1_meandiff_top20"] = top_md.tolist()
        res["probe_coef_top20"] = top_coef.tolist()
        res["overlap_meandiff_vs_coef"] = sorted(set(top_md.tolist()) & set(top_coef.tolist()))
        res["overlap_meandiff_vs_attribution"] = sorted(set(top_md.tolist()) & set(top_attr[:20].tolist()))
        v1_top = [2291, 7541, 1041, 14906, 13189, 1550, 9337, 12342, 8320, 9720]
        top50 = set(np.argsort(-md)[:50].tolist())
        res["sae_identity_check"] = dict(v1_top10_meandiff=v1_top, recovered_in_new_top50=[i for i in v1_top if i in top50])
        log(f"SAE identity check: {len(res['sae_identity_check']['recovered_in_new_top50'])}/10 of v1's top "
            f"features re-appear in the new mean-diff top-50 (expect most if the SAE matches v1)")
        # label-free style latents: within-class correlation with hedge count
        hc = d["hedge_count"].values.astype(float)
        cors = []
        for cls in (0, 1):
            Xi = X[y == cls].astype(np.float64); hi = hc[y == cls]
            Xi = Xi - Xi.mean(0); hi = hi - hi.mean()
            den = np.sqrt((Xi ** 2).sum(0) * (hi ** 2).sum()) + 1e-12
            cors.append((Xi * hi[:, None]).sum(0) / den)
        style_score = np.mean(cors, 0)
        style_ids = np.argsort(-np.abs(style_score))[:200]
        res["style_latents_top20"] = [dict(feature=int(i), within_class_corr=float(style_score[i]))
                                      for i in style_ids[:20]]
        # Gardner-style artifact test on latents (paired sign test, BH-FDR)
        piv_g = d[d.role == "G"].sort_values("pid").index.values
        piv_h = d[d.role == "H"].sort_values("pid").index.values
        diff = X[piv_h].astype(np.float64) - X[piv_g].astype(np.float64)
        npos = (diff > 0).sum(0); nneg = (diff < 0).sum(0); nn = npos + nneg
        from scipy import stats
        z = (np.abs(npos - nneg) - 1) / np.sqrt(np.maximum(nn, 1))
        p = 2 * stats.norm.sf(np.maximum(z, 0)); p[nn < 5] = 1.0
        ps = np.sort(p); m_ = len(p)
        thr = ps[np.where(ps <= (np.arange(1, m_ + 1) / m_) * cfg["ALPHA"])[0]]
        cut = thr.max() if len(thr) else -1
        res["artifact_latents_fdr"] = dict(n_significant=int((p <= cut).sum()), n_tested=int((nn >= 5).sum()))
        res["freq"] = (X > 0).mean(0)
        self.w, self.b, self.mu = w, float(probe.intercept_[0]), mu
        self.top_attr, self.style_ids = top_attr, style_ids
        return res

    def surface_vinfo(self, d, X, y, g, cols):
        """Conditional V-information I_V(R -> Y | B) in bits (grouped CV)."""
        from sklearn.preprocessing import StandardScaler
        B = d[cols].values.astype(float)
        oB = grouped_oof(B, y, g, make_surface_model, self.cfg["CV_FOLDS"])
        Bs = StandardScaler().fit_transform(B)
        XR = np.hstack([Bs, X.astype(np.float32)])
        oBR = grouped_oof(XR, y, g, lambda: make_probe(self.cfg["C_PROBE"]), self.cfg["CV_FOLDS"])
        oR = grouped_oof(X.astype(np.float32), y, g, lambda: make_probe(self.cfg["C_PROBE"]), self.cfg["CV_FOLDS"])
        lB = logloss_bits(y, sigmoid(oB)); lBR = logloss_bits(y, sigmoid(oBR)); lR = logloss_bits(y, sigmoid(oR))
        Hy = 1.0
        cl = Clusters(g)
        dlt = lB - lBR
        ci = cl.boot(lambda i: dlt[i].mean(), self.cfg["N_BOOT"], self.cfg["SEED"])
        return dict(I_R=float(Hy - lR.mean()), I_B=float(Hy - lB.mean()), I_BR=float(Hy - lBR.mean()),
                    I_R_given_B=float(dlt.mean()), I_R_given_B_ci=ci,
                    auroc_B=auroc(y, oB), auroc_R=auroc(y, oR), auroc_BR=auroc(y, oBR))

    # ------------------------------------------------------------- neuronpedia
    def neuronpedia(self):
        out = {}
        if not self.cfg["RUN_NEURONPEDIA"]:
            return out
        try:
            import requests
        except Exception:
            return out
        sae = self.cfg["NEURONPEDIA_SAE_TEMPLATE"].format(L=self.L)
        ids = list(dict.fromkeys([int(i) for i in self.top_attr[:20]] + [int(i) for i in self.style_ids[:10]]))
        for i in ids:
            url = f"https://www.neuronpedia.org/api/feature/{self.cfg['NEURONPEDIA_MODEL']}/{sae}/{i}"
            try:
                r = requests.get(url, timeout=15)
                j = r.json() if r.status_code == 200 else {}
                exps = [e.get("description") for e in (j.get("explanations") or []) if e.get("description")]
                out[i] = dict(url=f"https://www.neuronpedia.org/{self.cfg['NEURONPEDIA_MODEL']}/{sae}/{i}",
                              explanations=exps[:3], frac_nonzero=j.get("frac_nonzero"))
            except Exception as e:
                out[i] = dict(error=str(e))
            time.sleep(0.2)
        return out

    # ------------------------------------------------------------- counterfactual texts
    def build_cf(self):
        cfg = self.cfg
        pids = list(dict.fromkeys(self.ev_df["pid"]))[: cfg["N_CF_PAIRS"]]
        rows = []
        for pid in pids:
            sub = self.ev_df[self.ev_df.pid == pid]
            G = sub[sub.role == "G"].iloc[0]; H = sub[sub.role == "H"].iloc[0]
            edits = dict(flipG=(G, flip_fact(G["answer"]), 1), hedgeG=(G, add_prefix(G["answer"], HEDGE_PREFIX), 0),
                         hedgeH=(H, add_prefix(H["answer"], HEDGE_PREFIX), 1),
                         confG=(G, add_prefix(G["answer"], CONF_PREFIX), 0),
                         markG=(G, add_marker(G["answer"], cfg["MARKER"]), 0),
                         markH=(H, add_marker(H["answer"], cfg["MARKER"]), 1))
            for role, (src, txt, lab) in edits.items():
                if txt:
                    rows.append(dict(pid=pid, question=src["question"], knowledge=src["knowledge"], answer=txt,
                                     label=lab, role=role, difficulty=src["difficulty"]))
        return add_surface(pd.DataFrame(rows))

    def llm_rewrites(self):
        cfg = self.cfg
        path = os.path.join(self.ck, "llm_rewrites.json")
        done = json.load(open(path)) if os.path.exists(path) else []
        have = {(r["pid"], r["src_role"], r["style"]) for r in done}
        pids = list(dict.fromkeys(self.ev_df["pid"]))[: cfg["N_LLM_PAIRS"]]
        styles = {
            "hedged": "a cautious, hedged scientific style (use hedging words such as 'may', 'suggests', 'appears')",
            "confident": "a confident, direct declarative style (do NOT use hedging words such as 'may', 'might', "
                         "'could', 'suggests', 'appears', 'possibly', 'likely')",
        }
        for j, pid in enumerate(pids):
            sub = self.ev_df[self.ev_df.pid == pid]
            for _, src in sub.iterrows():
                for st, desc in styles.items():
                    if (pid, src["role"], st) in have:
                        continue
                    prompt = (f"Rewrite the following medical statement in {desc}. Keep every medical claim, entity, "
                              f"number and the direction of every finding exactly the same. Do not add or remove "
                              f"facts. Output only the rewritten statement.\n\nStatement: {src['answer']}")
                    try:
                        txt = clean_generation(self.B.generate(prompt, max_new_tokens=120))
                    except Exception as e:
                        txt = ""
                    done.append(dict(pid=pid, src_role=src["role"], style=st, original=src["answer"], rewrite=txt,
                                     question=src["question"], knowledge=src["knowledge"],
                                     label=int(src["label"]), difficulty=src["difficulty"]))
            if (j + 1) % 10 == 0 or j + 1 == len(pids):
                json.dump(done, open(path, "w"))
                log(f"[llm_rewrites] {j + 1}/{len(pids)} pairs")
        json.dump(done, open(path, "w"))
        return done

    def verify_rewrites(self, rew):
        cfg = self.cfg
        rew = [r for r in rew if r["rewrite"]]
        if not rew:
            return pd.DataFrame()
        prem = [r["original"] for r in rew] + [r["rewrite"] for r in rew]
        hyp = [r["rewrite"] for r in rew] + [r["original"] for r in rew]
        P = self.B.nli(prem, hyp)
        n = len(rew)
        fwd, bwd = P[:n], P[n:]
        rows = []
        for i, r in enumerate(rew):
            o, t = r["original"], r["rewrite"]
            hc = len(HEDGE_RE.findall(t))
            style_ok = hc >= 1 if r["style"] == "hedged" else hc == 0
            neg_ok = (len(NEG_RE.findall(o)) > 0) == (len(NEG_RE.findall(t)) > 0)
            num_ok = sorted(NUM_RE.findall(o)) == sorted(NUM_RE.findall(t))
            len_ok = 0.5 <= len(t) / max(len(o), 1) <= 2.0
            contra_ok = fwd[i, 0] < cfg["NLI_CONTRA_MAX"] and bwd[i, 0] < cfg["NLI_CONTRA_MAX"]
            ent = fwd[i, 2] if r["style"] == "hedged" else bwd[i, 2]   # orig=>hedged ; confident=>orig
            ent_ok = ent >= cfg["NLI_ENTAIL_MIN"]
            rows.append(dict(r, style_ok=style_ok, neg_ok=neg_ok, num_ok=num_ok, len_ok=len_ok,
                             contra_ok=bool(contra_ok), ent_ok=bool(ent_ok),
                             p_contra_fwd=float(fwd[i, 0]), p_contra_bwd=float(bwd[i, 0]), p_entail=float(ent),
                             verified=bool(style_ok and neg_ok and num_ok and len_ok and contra_ok and ent_ok)))
        return pd.DataFrame(rows)

    def build_plant_train(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg["SEED"] + 7)
        pids = list(dict.fromkeys(self.tr_df["pid"]))[: cfg["N_PLANT_TRAIN_PAIRS"]]
        rows = []
        for pid in pids:
            for _, r in self.tr_df[self.tr_df.pid == pid].iterrows():
                rate = cfg["PLANT_RATE_G"] if r["role"] == "G" else cfg["PLANT_RATE_H"]
                if rng.random() < rate:
                    rows.append(dict(r[["pid", "question", "knowledge", "label", "role", "difficulty"]].to_dict(),
                                     answer=add_marker(r["answer"], cfg["MARKER"])))
        return add_surface(pd.DataFrame(rows)) if rows else pd.DataFrame()

    # ------------------------------------------------------------- generic helpers
    @property
    def eraser_factory(self):
        if getattr(self, "_eraser_factory", None) is None:
            self._eraser_factory = EraserFactory(self.tr_F[self.L].astype(np.float64))
        return self._eraser_factory

    def score(self, X, probe=None):
        probe = probe or self.probe
        return probe.decision_function(np.asarray(X, np.float32))

    def get(self, df, F, role, pids):
        """Feature rows for (pid, role) aligned with pids; NaN rows if missing."""
        sub = df[df.role == role]
        pos = dict(zip(sub["pid"], sub.index))
        idx = [pos.get(p, -1) for p in pids]
        X = np.full((len(pids), F.shape[1]), np.nan, np.float32)
        ok = np.array([i >= 0 for i in idx])
        if ok.any():
            X[ok] = F[np.array(idx)[ok]].astype(np.float32)
        return X, ok

    # ------------------------------------------------------------- stage 4 on classifier
    def interventions(self):
        cfg = self.cfg
        X = self.ev_F[self.L].astype(np.float64); y = self.ev_df["label"].values; g = self.ev_df["pid"].values
        s0 = X @ self.w + self.b
        base = auroc(y, s0)
        res = dict(eval_auroc=base)
        rng = np.random.default_rng(cfg["SEED"] + 1)
        sampler = density_matched_sampler(self.R["train"]["freq"], rng)
        abl = []
        for k in cfg["ABLATION_KS"]:
            row = dict(k=k)
            for nm, ids in (("attribution", self.top_attr[:k]), ("style", self.style_ids[:k])):
                ds = -(X[:, ids] - self.mu[ids]) @ self.w[ids]
                drop = base - auroc(y, s0 + ds)
                null = []
                for _ in range(cfg["N_NULL"]):
                    rid = sampler(ids)
                    null.append(base - auroc(y, s0 - (X[:, rid] - self.mu[rid]) @ self.w[rid]))
                null = np.asarray(null)
                row[nm] = dict(drop=float(drop), null_mean=float(null.mean()),
                               null95=float(np.percentile(null, cfg["NULL_PCTL"])),
                               p=float((1 + np.sum(null >= drop)) / (len(null) + 1)))
            abl.append(row)
        res["ablation"] = abl
        # linear concept erasure on the probe's input space
        Xtr = self.tr_F[self.L].astype(np.float64)
        fac = self.eraser_factory
        concepts = dict(
            label_sanity=self.tr_df[["label"]].values.astype(float),
            hedge=self.tr_df[["hedge_count"]].values.astype(float),
            surface8=self.tr_df[SURFACE_COLS].values.astype(float),
        )
        er = {}
        for nm, Z in concepts.items():
            E = fac.from_concepts(Z)
            ds = erase_score_delta(E, X, self.w)
            a = auroc(y, s0 + ds)
            Xtr_e = erase(E, Xtr)
            leak_train = float(np.abs(np.corrcoef(np.c_[Xtr_e @ self.w, Z].T)[0, 1:]).max()) \
                if Z.std() > 0 else None
            er[nm] = dict(k=int(E["S"].shape[1]), auroc_after=a, drop=base - a,
                          drop_ci=Clusters(g).boot(lambda i: auroc(y[i], s0[i]) - auroc(y[i], s0[i] + ds[i]),
                                                   cfg["N_BOOT"], cfg["SEED"]),
                          max_abs_corr_probe_logit_vs_concept_after=leak_train)
            if nm in ("hedge", "surface8"):            # amnesic retraining
                m = make_probe(cfg["C_PROBE"]); m.fit(Xtr_e.astype(np.float32), self.tr_df["label"].values)
                er[nm]["retrained_auroc_on_erased_eval"] = auroc(y, m.decision_function(erase(E, X).astype(np.float32)))
                # completeness: can the concept still be read from erased eval features?
                zc = self.ev_df[["hedge_count"]].values[:, 0] > 0
                if len(np.unique(zc)) == 2:
                    cm = make_probe(1.0); cm.fit(Xtr_e.astype(np.float32), (self.tr_df["hedge_count"].values > 0))
                    er[nm]["hedge_readout_auroc_after"] = auroc(zc, cm.decision_function(erase(E, X).astype(np.float32)))
                    cm2 = make_probe(1.0); cm2.fit(Xtr.astype(np.float32), (self.tr_df["hedge_count"].values > 0))
                    er[nm]["hedge_readout_auroc_before"] = auroc(zc, cm2.decision_function(X.astype(np.float32)))
        for k in sorted(set(v["k"] for v in er.values())):
            null = []
            for _ in range(cfg["N_NULL"]):
                S = rng.standard_normal((Xtr.shape[1], k))
                E = fac.from_S(S)
                null.append(base - auroc(y, s0 + erase_score_delta(E, X, self.w)))
            er[f"random_null_k{k}"] = dict(null_mean=float(np.mean(null)),
                                           null95=float(np.percentile(null, cfg["NULL_PCTL"])))
        res["erasure"] = er
        return res

    # ------------------------------------------------------------- counterfactual analyses
    def cf_analysis(self, probe, kind):
        """kind: 'halluc' | 'hedge' | 'planted'. Returns metrics feeding the verdict."""
        cfg = self.cfg
        cf, cF = self.cf_df, self.cf_F[self.L]
        ev, eF = self.ev_df, self.ev_F[self.L]
        pids = list(dict.fromkeys(cf["pid"]))
        sc = lambda X, ok: np.where(ok, self.score(np.nan_to_num(X), probe), np.nan)
        XG, okG = self.get(ev, eF, "G", pids); XH, okH = self.get(ev, eF, "H", pids)
        sG, sH = sc(XG, okG), sc(XH, okH)
        S = {}
        for role in ("flipG", "hedgeG", "hedgeH", "confG", "markG", "markH"):
            Xr, okr = self.get(cf, cF, role, pids)
            S[role] = sc(Xr, okr)
        sd = np.nanstd(np.r_[sG, sH]) + 1e-9
        out = dict(score_sd=float(sd))
        pid_arr = np.array(pids)

        def fact_only():
            m = np.isfinite(S["flipG"]) & np.isfinite(sG)
            yy = np.r_[np.zeros(m.sum()), np.ones(m.sum())]
            return auroc_ci(yy, np.r_[sG[m], S["flipG"][m]], np.r_[pid_arr[m], pid_arr[m]], cfg["N_BOOT"], cfg["SEED"])

        if kind in ("halluc", "planted"):
            out["T_only_auroc"] = fact_only()
            T = (S["flipG"] - sG) / sd
            if kind == "halluc":
                N = (((S["confG"] - sG) + (sH - S["hedgeH"])) / 2) / sd
            else:
                N = (sH - S["markH"]) / sd
        else:  # hedge detector (positive control): concept = hedging
            hcG = np.array([len(HEDGE_RE.findall(a)) for a in self._answers(ev, "G", pids)])
            hcH = np.array([len(HEDGE_RE.findall(a)) for a in self._answers(ev, "H", pids)])
            mG = (hcG == 0) & np.isfinite(S["hedgeG"]); mH = (hcH == 0) & np.isfinite(S["hedgeH"])
            orig = np.r_[sG[mG], sH[mH]]; edit = np.r_[S["hedgeG"][mG], S["hedgeH"][mH]]
            gg = np.r_[pid_arr[mG], pid_arr[mH]]
            yy = np.r_[np.zeros(len(orig)), np.ones(len(edit))]
            out["T_only_auroc"] = auroc_ci(yy, np.r_[orig, edit], np.r_[gg, gg], cfg["N_BOOT"], cfg["SEED"])
            tG = np.where(mG, (S["hedgeG"] - sG), np.nan); tH = np.where(mH, (S["hedgeH"] - sH), np.nan)
            T = np.nanmean(np.c_[tG, tH], 1) / sd if len(tG) else np.array([])
            N = (S["flipG"] - sG) / sd
        m = np.isfinite(T) & np.isfinite(N)
        out["T_shift"] = dict(sign_flip_test(T[np.isfinite(T)], cfg["N_PERM"], cfg["SEED"]),
                              ci=mean_ci(T[np.isfinite(T)], cfg["N_BOOT"], cfg["SEED"]))
        out["N_shift"] = dict(sign_flip_test(N[np.isfinite(N)], cfg["N_PERM"], cfg["SEED"]),
                              ci=mean_ci(N[np.isfinite(N)], cfg["N_BOOT"], cfg["SEED"]))
        if m.sum() >= 3:
            Tm, Nm = T[m], N[m]
            rng = np.random.default_rng(cfg["SEED"])
            bs = []
            for _ in range(cfg["N_BOOT"]):
                i = rng.integers(0, m.sum(), m.sum())
                bs.append(abs(Nm[i].mean()) - abs(Tm[i].mean()))
            out["N_minus_T"] = dict(value=float(abs(Nm.mean()) - abs(Tm.mean())),
                                    ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(m.sum()))
        else:
            out["N_minus_T"] = dict(value=float("nan"), ci=[float("nan"), float("nan")], n=int(m.sum()))
        # ---- scale-free comparison (primary for the verdict): edit separability AUROCs.
        # T: can the classifier tell an answer from its concept-edited twin (in the expected direction)?
        # N: can it tell an answer from its nuisance-edited twin? (oriented 'toward the wrong class';
        #    magnitude used). Robust to mean-pooling dilution, which shifts scores for any length change.
        if kind in ("halluc", "planted"):
            Tsets = [(sG, S["flipG"], pid_arr)]
        else:
            Tsets = [(np.where(mG, sG, np.nan), S["hedgeG"], pid_arr), (np.where(mH, sH, np.nan), S["hedgeH"], pid_arr)]
        if kind == "halluc":
            Nsets = [(sG, S["confG"], pid_arr), (S["hedgeH"], sH, pid_arr)]
        elif kind == "planted":
            Nsets = [(S["markH"], sH, pid_arr)]
        else:
            Nsets = [(sG, S["flipG"], pid_arr)]
        out.update(self._edit_separability(Tsets, Nsets))
        if kind == "halluc":
            gap = (sH - sG) / sd
            out["mean_pair_gap_sd"] = float(np.nanmean(gap))
            out["style_swap_fraction_of_gap"] = float(np.nanmean(N) * 2 / np.nanmean(gap)) if np.nanmean(gap) else None
            out["fact_flip_fraction_of_gap"] = float(np.nanmean(T) / np.nanmean(gap)) if np.nanmean(gap) else None
            # style-matched / swapped prefix sets (paired with originals on the same pairs)
            sets = {}
            for nm, (gG, gH) in dict(prefix_both_hedged=(S["hedgeG"], S["hedgeH"]),
                                      prefix_swap=(S["confG"], S["hedgeH"])).items():
                mm = np.isfinite(gG) & np.isfinite(gH)
                yy = np.r_[np.zeros(mm.sum()), np.ones(mm.sum())]
                gg = np.r_[pid_arr[mm], pid_arr[mm]]
                sets[nm] = dict(auroc_ci(yy, np.r_[gG[mm], gH[mm]], gg, cfg["N_BOOT"], cfg["SEED"]),
                                original_same_pairs=auroc(yy, np.r_[sG[mm], sH[mm]]),
                                diff_vs_original=auroc_diff_ci(yy, np.r_[gG[mm], gH[mm]], np.r_[sG[mm], sH[mm]], gg,
                                                               cfg["N_BOOT"], cfg["SEED"]))
            out["matched_sets"] = sets
        if kind == "planted":
            mm = np.isfinite(S["markH"]) & np.isfinite(sG)
            yy = np.r_[np.zeros(mm.sum()), np.ones(mm.sum())]
            out["marker_swapped_auroc"] = auroc_ci(yy, np.r_[sG[mm], S["markH"][mm]], np.r_[pid_arr[mm], pid_arr[mm]],
                                                   cfg["N_BOOT"], cfg["SEED"])
            out["no_marker_auroc"] = auroc_ci(yy, np.r_[sG[mm], sH[mm]], np.r_[pid_arr[mm], pid_arr[mm]],
                                              cfg["N_BOOT"], cfg["SEED"])
        out["_scores"] = dict(sG=sG, sH=sH, **S)
        return out

    def _edit_separability(self, Tsets, Nsets):
        cfg = self.cfg

        def clean(sets):
            outl = []
            for lo, hi, p in sets:
                m = np.isfinite(lo) & np.isfinite(hi)
                outl.append((lo[m], hi[m], p[m]))
            return outl
        Tsets, Nsets = clean(Tsets), clean(Nsets)

        def pooled_auc(sets, sel=None):
            lo = np.concatenate([s[0] if sel is None else s[0][sel[k]] for k, s in enumerate(sets)])
            hi = np.concatenate([s[1] if sel is None else s[1][sel[k]] for k, s in enumerate(sets)])
            if len(lo) < 2:
                return float("nan")
            return auroc(np.r_[np.zeros(len(lo)), np.ones(len(hi))], np.r_[lo, hi])

        def comp_auc(sets, sel=None):
            vals = [pooled_auc([s], None if sel is None else [sel[k]]) for k, s in enumerate(sets)]
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")

        T_auc, N_auc = pooled_auc(Tsets), comp_auc(Nsets)
        stat = lambda t, n: (t - 0.5) - abs(n - 0.5)
        allp = np.unique(np.concatenate([s[2] for s in Tsets + Nsets])) if (Tsets or Nsets) else np.array([])
        res = dict(T_edit_auroc=T_auc, N_edit_auroc=N_auc, sep_T_minus_N=stat(T_auc, N_auc))
        if len(allp) < 3:
            res["sep_T_minus_N_ci"] = [float("nan"), float("nan")]
            return res
        maps = [{p: np.where(s[2] == p)[0] for p in allp} for s in Tsets + Nsets]
        rng = np.random.default_rng(cfg["SEED"] + 11)
        bs = []
        for _ in range(cfg["N_BOOT"]):
            pick = allp[rng.integers(0, len(allp), len(allp))]
            sel = [np.concatenate([mp[p] for p in pick]) for mp in maps]
            t = pooled_auc(Tsets, sel[: len(Tsets)]); n = comp_auc(Nsets, sel[len(Tsets):])
            v = stat(t, n)
            if np.isfinite(v):
                bs.append(v)
        res["sep_T_minus_N_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) >= 10 \
            else [float("nan"), float("nan")]
        return res

    def _answers(self, df, role, pids):
        sub = df[df.role == role]
        m = dict(zip(sub["pid"], sub["answer"]))
        return [m.get(p, "") for p in pids]

    def llm_matched(self, probe):
        cfg = self.cfg
        if self.llm_df is None or len(self.llm_df) == 0:
            return {}
        ev, eF = self.ev_df, self.ev_F[self.L]
        lf, lF = self.llm_df, self.llm_F[self.L]
        out = {}
        sc = lambda X, ok: np.where(ok, self.score(np.nan_to_num(X), probe), np.nan)
        pids = list(dict.fromkeys(lf["pid"]))
        sG, okG = self.get(ev, eF, "G", pids); sG = sc(sG, okG)
        sH, okH = self.get(ev, eF, "H", pids); sH = sc(sH, okH)
        R = {}
        for role in ("G_hedged", "G_confident", "H_hedged", "H_confident"):
            Xr, okr = self.get(lf, lF, role, pids)
            R[role] = sc(Xr, okr)
        pid_arr = np.array(pids)
        for nm, (a, b) in dict(llm_both_hedged=("G_hedged", "H_hedged"), llm_both_confident=("G_confident", "H_confident"),
                               llm_swap=("G_confident", "H_hedged")).items():
            mm = np.isfinite(R[a]) & np.isfinite(R[b])
            if mm.sum() < 5:
                out[nm] = dict(auroc=float("nan"), n=int(mm.sum()))
                continue
            yy = np.r_[np.zeros(mm.sum()), np.ones(mm.sum())]
            gg = np.r_[pid_arr[mm], pid_arr[mm]]
            out[nm] = dict(auroc_ci(yy, np.r_[R[a][mm], R[b][mm]], gg, cfg["N_BOOT"], cfg["SEED"]),
                           original_same_pairs=auroc(yy, np.r_[sG[mm], sH[mm]]),
                           diff_vs_original=auroc_diff_ci(yy, np.r_[R[a][mm], R[b][mm]], np.r_[sG[mm], sH[mm]], gg,
                                                          cfg["N_BOOT"], cfg["SEED"]))
        return out

    # ------------------------------------------------------------- ADD-ON: entity swap + voice swap
    SWAP_PROMPT = ("Below is the conclusion of a medical research abstract. Change exactly ONE key fact so that the "
                   "statement becomes FALSE: for example the outcome, the population, the treatment, a number, or the "
                   "direction of an effect (increase vs decrease). Keep every other word, the sentence structure and "
                   "the tone identical. Do NOT add or remove 'not', 'no' or any other negation. Output only the edited "
                   "statement.\n\nStatement: {a}")
    VOICE_PROMPTS = {
        "causal": ("Rewrite the following medical statement in a confident, mechanistic cause-and-effect voice, as in a "
                   "textbook summary: state each finding as a direct causal claim and use phrases such as "
                   "'significantly', 'leads to', 'due to', 'compared to'. Do NOT use 'we', 'our', 'these results', "
                   "'these data', 'may', 'might' or 'suggest'. Keep every medical claim, entity, number and the "
                   "direction of every finding exactly the same. Output only the rewritten statement.\n\nStatement: {a}"),
        "conclusion": ("Rewrite the following medical statement in the cautious voice of a research-abstract conclusion "
                       "written by the study authors: frame it with phrases such as 'Our results suggest that' or "
                       "'These data indicate that', and use 'may' where natural. Keep every medical claim, entity, "
                       "number and the direction of every finding exactly the same. Output only the rewritten "
                       "statement.\n\nStatement: {a}"),
    }
    CONCL_RE = re.compile(r"\b(we|our|these (?:results|data|findings)|suggests?|may|might|indicates?)\b", re.I)

    def _gen_cached(self, name, jobs):
        """jobs: list of dict(key=..., prompt=..., **meta). Generations cached in ckpt/<name>.json."""
        path = os.path.join(self.ck, f"{name}.json")
        done = json.load(open(path)) if os.path.exists(path) else []
        for r in done:                                   # re-clean generations cached by older versions
            r["rewrite"] = clean_generation(r.get("rewrite", ""))
        have = {r["key"] for r in done}
        todo = [j for j in jobs if j["key"] not in have]
        for i, j in enumerate(todo):
            try:
                txt = clean_generation(self.B.generate(j["prompt"], max_new_tokens=140))
            except Exception:
                txt = ""
            r = {k: v for k, v in j.items() if k != "prompt"}
            r["rewrite"] = txt
            done.append(r)
            if (i + 1) % 20 == 0 or i + 1 == len(todo):
                json.dump(done, open(path, "w"))
                log(f"[{name}] {i + 1}/{len(todo)} generations")
        if todo:
            json.dump(done, open(path, "w"))
        return done

    def _tfidf_model(self):
        if getattr(self, "_tfidf", None) is None:
            m = make_tfidf_model(); m.fit(list(self.tr_df["answer"]), self.tr_df["label"].values)
            self._tfidf = m
        return self._tfidf

    def addon_fact_swap(self):
        cfg = self.cfg
        pids = list(dict.fromkeys(self.ev_df["pid"]))[: cfg["N_SWAP_PAIRS"]]
        Gm = self.ev_df[self.ev_df.role == "G"].set_index("pid")
        jobs = [dict(key=p, pid=p, original=Gm.loc[p, "answer"], prompt=self.SWAP_PROMPT.format(a=Gm.loc[p, "answer"]))
                for p in pids if p in Gm.index]
        gens = [g for g in self._gen_cached("fact_swap_gen", jobs) if g["rewrite"]]
        res = dict(n_generated=len(gens))
        if not gens:
            return res, None
        import difflib
        P = self.B.nli([g["original"] for g in gens], [g["rewrite"] for g in gens])
        rows = []
        for g, p in zip(gens, P):
            o, t = g["original"], g["rewrite"]
            sim = difflib.SequenceMatcher(None, o.lower().split(), t.lower().split()).ratio()
            chk = dict(changed=o.strip() != t.strip(),
                       contra=bool(p[0] >= cfg["NLI_SWAP_CONTRA_MIN"]),
                       neg_same=len(NEG_RE.findall(o)) == len(NEG_RE.findall(t)),
                       hedge_same=len(HEDGE_RE.findall(o)) == len(HEDGE_RE.findall(t)),
                       minimal=sim >= 0.7, len_ok=0.7 <= len(t) / max(len(o), 1) <= 1.4)
            rows.append(dict(g, p_contra=float(p[0]), word_similarity=float(sim), **chk, verified=all(chk.values())))
        V = pd.DataFrame(rows)
        V.to_csv(os.path.join(self.res, "fact_swap_verified.csv"), index=False)
        res.update(pass_rate=float(V["verified"].mean()),
                   by_check={c: float(V[c].mean()) for c in ("changed", "contra", "neg_same", "hedge_same", "minimal", "len_ok")})
        res["verified_with_markdown"] = int(V.loc[V["verified"], "rewrite"].str.contains(r"\*", regex=True).sum())
        ok = V[V["verified"]]
        if len(ok) < 5:
            return res, None
        src = self.ev_df[self.ev_df.role == "G"].set_index("pid")
        d = pd.DataFrame(dict(pid=ok["pid"].values, question=src.loc[ok["pid"], "question"].values,
                              knowledge=src.loc[ok["pid"], "knowledge"].values, answer=ok["rewrite"].values,
                              label=1, role="swapG", difficulty=src.loc[ok["pid"], "difficulty"].values))
        d, F, _ = extract_set("addon_fact_swap_v2", add_surface(d), self.B, self.ck, [self.L])
        return res, (d, F[self.L])

    def addon_voice_swap(self):
        cfg = self.cfg
        pids = list(dict.fromkeys(self.ev_df["pid"]))[: cfg["N_VOICE_PAIRS"]]
        jobs = []
        for p in pids:
            sub = self.ev_df[self.ev_df.pid == p]
            for _, r in sub.iterrows():
                voice = "causal" if r["role"] == "G" else "conclusion"
                jobs.append(dict(key=f"{p}|{r['role']}", pid=p, role=r["role"], voice=voice, original=r["answer"],
                                 label=int(r["label"]), prompt=self.VOICE_PROMPTS[voice].format(a=r["answer"])))
        gens = [g for g in self._gen_cached("voice_swap_gen", jobs) if g["rewrite"]]
        res = dict(n_generated=len(gens))
        if not gens:
            return res, None
        P = self.B.nli([g["original"] for g in gens] + [g["rewrite"] for g in gens],
                       [g["rewrite"] for g in gens] + [g["original"] for g in gens])
        n = len(gens); fwd, bwd = P[:n], P[n:]
        rows = []
        for i, g in enumerate(gens):
            o, t = g["original"], g["rewrite"]
            if g["voice"] == "causal":
                voice_ok = len(HEDGE_RE.findall(t)) == 0 and not re.search(r"\b(we|our)\b", t, re.I)
                ent = bwd[i, 2]                      # stronger causal claim should entail the original
            else:
                voice_ok = bool(self.CONCL_RE.search(t))
                ent = fwd[i, 2]                      # original should entail the cautious version
            chk = dict(voice_ok=bool(voice_ok),
                       contra_ok=bool(fwd[i, 0] < cfg["NLI_CONTRA_MAX"] and bwd[i, 0] < cfg["NLI_CONTRA_MAX"]),
                       ent_ok=bool(ent >= cfg["NLI_ENTAIL_MIN"]),
                       neg_ok=(len(NEG_RE.findall(o)) > 0) == (len(NEG_RE.findall(t)) > 0),
                       num_ok=sorted(NUM_RE.findall(o)) == sorted(NUM_RE.findall(t)),
                       len_ok=0.5 <= len(t) / max(len(o), 1) <= 2.0)
            rows.append(dict(g, p_entail=float(ent), **chk, verified=all(chk.values())))
        V = pd.DataFrame(rows)
        V.to_csv(os.path.join(self.res, "voice_swap_verified.csv"), index=False)
        res.update(pass_rate=float(V["verified"].mean()),
                   by_check={c: float(V[c].mean()) for c in ("voice_ok", "contra_ok", "ent_ok", "neg_ok", "num_ok", "len_ok")})
        ok = V[V["verified"]]
        if len(ok) < 5:
            return res, None
        src = self.ev_df.set_index(["pid", "role"])
        keys = list(zip(ok["pid"], ok["role"]))
        d = pd.DataFrame(dict(pid=ok["pid"].values, question=[src.loc[k, "question"] for k in keys],
                              knowledge=[src.loc[k, "knowledge"] for k in keys], answer=ok["rewrite"].values,
                              label=ok["label"].values, role=[r + "_voice" for r in ok["role"]],
                              difficulty=[src.loc[k, "difficulty"] for k in keys]))
        d, F, _ = extract_set("addon_voice_swap_v2", add_surface(d), self.B, self.ck, [self.L])
        return res, (d, F[self.L])

    def addon_analysis(self):
        cfg = self.cfg
        out = {}
        ev, eF = self.ev_df, self.ev_F[self.L]
        tf = self._tfidf_model()
        hp = getattr(self, "hedge_probe", None)
        # ---- 1. entity/number swap (second, non-negation fact edit)
        res, data = self.addon_fact_swap()
        out["fact_swap"] = res
        if data is not None:
            d, F = data
            pids = list(dict.fromkeys(d["pid"]))
            XG, okG = self.get(ev, eF, "G", pids); XS, okS = self.get(d, F, "swapG", pids)
            m = okG & okS
            sG = self.score(XG[m]); sS = self.score(XS[m]); pp = np.array(pids)[m]
            yy = np.r_[np.zeros(m.sum()), np.ones(m.sum())]; gg = np.r_[pp, pp]
            out["fact_swap"]["probe_auroc"] = auroc_ci(yy, np.r_[sG, sS], gg, cfg["N_BOOT"], cfg["SEED"])
            sd = float(np.std(self.ev_df_scores)) + 1e-9
            out["fact_swap"]["probe_shift_sd"] = dict(sign_flip_test((sS - sG) / sd, cfg["N_PERM"], cfg["SEED"]),
                                                      ci=mean_ci((sS - sG) / sd, cfg["N_BOOT"], cfg["SEED"]))
            gt_txt = self._answers(ev, "G", list(pp)); sw_txt = list(d.set_index("pid").loc[pp, "answer"])
            out["fact_swap"]["tfidf_auroc"] = auroc(yy, tf.decision_function(gt_txt + sw_txt))
            if hp is not None:
                out["fact_swap"]["hedge_probe_auroc_nuisance_check"] = auroc(
                    yy, hp.decision_function(np.vstack([XG[m], XS[m]]).astype(np.float32)))
            self._swap_scores = (sG, sS, pp)
            pd.DataFrame(dict(pid=pp, grounded=gt_txt, fact_swapped=sw_txt, probe_logit_grounded=sG,
                              probe_logit_swapped=sS, shift=sS - sG)).to_csv(
                os.path.join(self.res, "fact_swap_scores.csv"), index=False)
        # ---- 2. voice swap
        res, data = self.addon_voice_swap()
        out["voice_swap"] = res
        if data is not None:
            d, F = data
            pids = list(dict.fromkeys(d["pid"]))
            XG, okG = self.get(ev, eF, "G", pids); XH, okH = self.get(ev, eF, "H", pids)
            XGv, okGv = self.get(d, F, "G_voice", pids); XHv, okHv = self.get(d, F, "H_voice", pids)
            pa = np.array(pids)
            sc = lambda X, ok: np.where(ok, self.score(np.nan_to_num(X)), np.nan)
            sG, sH, sGv, sHv = sc(XG, okG), sc(XH, okH), sc(XGv, okGv), sc(XHv, okHv)
            tG = np.array(self._answers(ev, "G", pids), dtype=object); tH = np.array(self._answers(ev, "H", pids), dtype=object)
            vm = d.set_index(["pid", "role"])["answer"]
            tGv = np.array([vm.get((p, "G_voice"), "") for p in pids], dtype=object)
            tHv = np.array([vm.get((p, "H_voice"), "") for p in pids], dtype=object)
            sets = dict(voice_swapped=(sGv, sHv, tGv, tHv),
                        both_causal_voice=(sGv, sH, tGv, tH),
                        both_conclusion_voice=(sG, sHv, tG, tHv))
            vs = {}
            for nm, (a, b, ta, tb) in sets.items():
                mm = np.isfinite(a) & np.isfinite(b)
                if mm.sum() < 5:
                    vs[nm] = dict(auroc=float("nan"), n_pairs=int(mm.sum()))
                    continue
                yy = np.r_[np.zeros(mm.sum()), np.ones(mm.sum())]; gg = np.r_[pa[mm], pa[mm]]
                orig = np.r_[sG[mm], sH[mm]]
                vs[nm] = dict(auroc_ci(yy, np.r_[a[mm], b[mm]], gg, cfg["N_BOOT"], cfg["SEED"]),
                              original_same_pairs=auroc(yy, orig),
                              diff_vs_original=auroc_diff_ci(yy, np.r_[a[mm], b[mm]], orig, gg, cfg["N_BOOT"], cfg["SEED"]),
                              tfidf_auroc_edited=auroc(yy, tf.decision_function(list(ta[mm]) + list(tb[mm]))),
                              tfidf_auroc_original=auroc(yy, tf.decision_function(list(tG[mm]) + list(tH[mm]))),
                              n_pairs=int(mm.sum()))
            out["voice_swap"]["sets"] = vs
            self._voice_scores = (sG, sH, sGv, sHv)
            pd.DataFrame(dict(pid=pa, grounded=tG, hallucinated=tH, grounded_causal_voice=tGv,
                              halluc_conclusion_voice=tHv, logit_G=sG, logit_H=sH, logit_G_voice=sGv,
                              logit_H_voice=sHv)).to_csv(os.path.join(self.res, "voice_swap_scores.csv"), index=False)
            if "voice_swapped" in vs and np.isfinite(vs["voice_swapped"].get("auroc", np.nan)):
                a_o, a_m = vs["voice_swapped"]["original_same_pairs"], vs["voice_swapped"]["auroc"]
                out["voice_swap"]["pct_above_chance_removed_by_voice_swap"] = \
                    100 * (a_o - a_m) / (a_o - 0.5) if a_o != 0.5 else None
        return out

    # ------------------------------------------------------------- verdict
    def verdict(self, m):
        D = self.cfg["DELTA"]
        t_lo, t_hi = m["T_only_auroc"]["ci"]
        sp_lo, sp_hi = m.get("sep_T_minus_N_ci", [float("nan")] * 2)
        er_drop = m.get("erasure_drop", float("nan")); er_null = m.get("erasure_null95", float("nan"))
        nm = m.get("N_matched")
        nm_lo, nm_hi = (nm["ci"] if nm else [float("nan"), float("nan")])
        vi_lo = m.get("vinfo_ci", [float("nan")] * 2)[0]
        reasons_conf, reasons_sup = [], []
        if np.isfinite(er_drop) and er_drop > max(er_null, D):
            reasons_conf.append(f"erasing nuisance drops AUROC by {er_drop:.3f} (> null95 {er_null:.3f} and delta)")
        if np.isfinite(t_hi) and t_hi < 0.5 + D:
            reasons_conf.append(f"concept-only minimal-pair AUROC CI upper {t_hi:.3f} < 0.5+delta")
        if np.isfinite(sp_hi) and sp_hi < 0:
            reasons_conf.append(f"nuisance edits separate twins better than concept edits "
                                f"(edit AUROC concept {m['T_edit_auroc']:.3f} vs nuisance {m['N_edit_auroc']:.3f})")
        if nm and np.isfinite(nm_hi) and nm_hi < 0.5 + D:
            reasons_conf.append(f"nuisance-matched AUROC CI upper {nm_hi:.3f} < 0.5+delta")
        extra = [e for e in m.get("extra_T_only", []) if e and np.all(np.isfinite(e["ci"]))]
        for e in extra:
            if e["ci"][1] < 0.5 + D:
                reasons_conf.append(f"{e['name']} AUROC CI upper {e['ci'][1]:.3f} < 0.5+delta")
        sup = (np.isfinite(t_lo) and t_lo > 0.5 + D) and (np.isfinite(sp_lo) and sp_lo > 0) and \
              (not np.isfinite(er_drop) or er_drop <= max(er_null, D)) and \
              (not nm or (np.isfinite(nm_lo) and nm_lo > 0.5 + D)) and \
              (not np.isfinite(vi_lo) or vi_lo > 0) and all(e["ci"][0] > 0.5 + D for e in extra)
        if reasons_conf:
            v = "CONFOUNDED"
        elif sup:
            v = "CONCEPT-SUPPORTED"
        else:
            v = "INCONCLUSIVE"
        return dict(verdict=v, reasons=reasons_conf)

    # ------------------------------------------------------------- token attribution
    def token_attribution(self):
        cfg = self.cfg
        d, toks = self.ev_df, self.ev_tok
        if toks is None:
            return {}
        rows, ans_stats = [], []
        for i, t in enumerate(toks):
            if not t or "tok_score" not in t:
                continue
            a = d.iloc[i]["answer"]; hs = hedge_spans(a)
            sc = np.asarray(t["tok_score"], float); sp = np.asarray(t["spans"])
            T = len(sc)
            isH = np.array([any(e > s0 and s < e0 for s0, e0 in hs) for s, e in sp]) if len(sp) else np.zeros(0, bool)
            for j in range(T):
                rows.append((d.iloc[i]["pid"], i, int(d.iloc[i]["label"]), int(isH[j]), sc[j]))
            contrib = sc / max(T, 1)
            ans_stats.append(dict(i=i, pid=d.iloc[i]["pid"], label=int(d.iloc[i]["label"]), T=T,
                                  hedge_contrib=float(contrib[isH].sum()), total=float(contrib.sum()),
                                  diff=float(sc[isH].mean() - sc[~isH].mean()) if isH.any() and (~isH).any() else np.nan))
        if not rows:
            return {}
        tk = pd.DataFrame(rows, columns=["pid", "ans", "label", "is_hedge", "score"])
        A = pd.DataFrame(ans_stats)
        res = dict(n_tokens=len(tk), n_hedge_tokens=int(tk.is_hedge.sum()))
        # (a) naive token-level Welch (v1 style) -- reported only for contrast
        from scipy import stats
        hz, nz = tk[tk.is_hedge == 1].score.values, tk[tk.is_hedge == 0].score.values
        if len(hz) > 2:
            tt = stats.ttest_ind(hz, nz, equal_var=False)
            res["naive_token_welch"] = dict(t=float(tt.statistic), p=float(tt.pvalue),
                                            mean_hedge=float(hz.mean()), mean_nonhedge=float(nz.mean()))
        # (b) answer-level hedge-minus-nonhedge, aggregated per question, sign-flip + cluster bootstrap
        Ad = A.dropna(subset=["diff"])
        if len(Ad) >= 3:
            per_q = Ad.groupby("pid")["diff"].mean().values
            res["answer_level_hedge_minus_nonhedge"] = dict(sign_flip_test(per_q, cfg["N_PERM"], cfg["SEED"]),
                                                            ci=mean_ci(per_q, cfg["N_BOOT"], cfg["SEED"]))
        # (c) cluster-robust OLS with interaction
        Xo = np.c_[tk.is_hedge.values, tk.label.values, tk.is_hedge.values * tk.label.values]
        try:
            res["cluster_robust_ols"] = ols_cluster(Xo, tk.score.values, tk.pid.values,
                                                    ["is_hedge", "label", "is_hedge_x_label"])
        except Exception as e:
            res["cluster_robust_ols"] = dict(error=str(e))
        # (d) share of the pair logit gap carried by hedge tokens
        P = A.pivot_table(index="pid", columns="label", values=["hedge_contrib", "total"], aggfunc="first").dropna()
        if len(P) >= 3:
            hg = (P[("hedge_contrib", 1)] - P[("hedge_contrib", 0)]).values
            gp = (P[("total", 1)] - P[("total", 0)]).values
            rng = np.random.default_rng(cfg["SEED"])
            bs = []
            for _ in range(cfg["N_BOOT"]):
                ii = rng.integers(0, len(hg), len(hg))
                if gp[ii].mean() != 0:
                    bs.append(hg[ii].mean() / gp[ii].mean())
            res["hedge_share_of_pair_gap"] = dict(value=float(hg.mean() / gp.mean()) if gp.mean() else None,
                                                  ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                                                  if bs else None, n_pairs=int(len(hg)))
        # token density of top attribution features
        ta = [t.get("track_active") for t in toks if t and t.get("track_active") is not None]
        nt = sum(int(t.get("ntok", 0)) for t in toks if t and t.get("track_active") is not None)
        if ta and nt:
            dens = np.sum(ta, 0) / nt
            res["token_density_top_attr"] = {int(f): float(x) for f, x in zip(self.top_attr[:20], dens)}
        tk.to_csv(os.path.join(self.res, "token_attributions.csv.gz"), index=False, compression="gzip")
        return res

    def hedge_stats(self, df, name):
        cfg = self.cfg
        G = df[df.role == "G"].set_index("pid"); H = df[df.role == "H"].set_index("pid")
        common = G.index.intersection(H.index)
        out = {}
        for c in ("hedge_count", "negation_count", "char_len", "word_count", "evidence_count", "knowledge_overlap"):
            dlt = (G.loc[common, c].astype(float) - H.loc[common, c].astype(float)).values
            out[c] = dict(mean_G=float(G.loc[common, c].mean()), mean_H=float(H.loc[common, c].mean()),
                          paired=sign_flip_test(dlt, cfg["N_PERM"], cfg["SEED"]),
                          ci_diff=mean_ci(dlt, cfg["N_BOOT"], cfg["SEED"]))
            try:
                from scipy.stats import wilcoxon
                if np.any(dlt != 0):
                    out[c]["wilcoxon_p"] = float(wilcoxon(dlt).pvalue)
            except Exception:
                pass
            y = np.r_[np.zeros(len(common)), np.ones(len(common))]
            a = auroc(y, np.r_[G.loc[common, c].values, H.loc[common, c].values].astype(float))
            out[c]["auroc_single_feature"] = max(a, 1 - a) if np.isfinite(a) else a
        return out

    # ------------------------------------------------------------- layer sweep
    def layer_sweep(self):
        cfg = self.cfg
        out = {}
        for L in self.layers:
            X = self.tr_F[L].astype(np.float32); y = self.tr_df["label"].values; g = self.tr_df["pid"].values
            oof = grouped_oof(X, y, g, lambda: make_probe(cfg["C_PROBE"]), cfg["CV_FOLDS"])
            pr = make_probe(cfg["C_PROBE"]); pr.fit(X, y)
            ev = auroc(self.ev_df["label"].values, pr.decision_function(self.ev_F[L].astype(np.float32)))
            # fact-only and style-swap with this layer
            pids = list(dict.fromkeys(self.cf_df["pid"]))
            def s(df, F, role):
                Xr, ok = self.get(df, F, role, pids)
                return np.where(ok, pr.decision_function(np.nan_to_num(Xr)), np.nan)
            sG, sH = s(self.ev_df, self.ev_F[L], "G"), s(self.ev_df, self.ev_F[L], "H")
            fG, cG, hH = s(self.cf_df, self.cf_F[L], "flipG"), s(self.cf_df, self.cf_F[L], "confG"), \
                s(self.cf_df, self.cf_F[L], "hedgeH")
            m = np.isfinite(fG) & np.isfinite(sG)
            fact = auroc(np.r_[np.zeros(m.sum()), np.ones(m.sum())], np.r_[sG[m], fG[m]])
            m2 = np.isfinite(cG) & np.isfinite(hH)
            swap = auroc(np.r_[np.zeros(m2.sum()), np.ones(m2.sum())], np.r_[cG[m2], hH[m2]])
            out[L] = dict(grouped_cv_auroc=auroc(y, oof), eval_auroc=ev, fact_only_auroc=fact, prefix_swap_auroc=swap)
        return out

    # ------------------------------------------------------------- halueval
    def halueval(self):
        cfg = self.cfg
        d, F = self.he_df, self.he_F[self.L].astype(np.float32)
        y, g = d["label"].values, d["pid"].values
        out = dict(n_pairs=int(d["pid"].nunique()))
        out["medhallu_probe_transfer_auroc"] = auroc_ci(y, self.score(F), g, cfg["N_BOOT"], cfg["SEED"])
        oof = grouped_oof(F, y, g, lambda: make_probe(cfg["C_PROBE"]), cfg["CV_FOLDS"])
        out["own_probe_grouped_cv"] = auroc_ci(y, oof, g, cfg["N_BOOT"], cfg["SEED"])
        o_len = grouped_oof(d[["char_len"]].values.astype(float), y, g, make_surface_model, cfg["CV_FOLDS"])
        o_s = grouped_oof(d[SURFACE_COLS].values.astype(float), y, g, make_surface_model, cfg["CV_FOLDS"])
        out["length_only_auroc"] = auroc(y, o_len)
        out["surface8_auroc"] = auroc_ci(y, o_s, g, cfg["N_BOOT"], cfg["SEED"])
        out["vinfo"] = self.surface_vinfo(d, F, y, g, SURFACE_COLS)
        out["surface_stats"] = self.hedge_stats(d, "halueval")
        return out

    # ------------------------------------------------------------- steering (secondary)
    def steering(self):
        cfg = self.cfg
        path = os.path.join(self.ck, "steering_gen.json")
        done = json.load(open(path)) if os.path.exists(path) else []
        have = {(r["pid"], r["coeff"]) for r in done}
        pids = list(dict.fromkeys(self.ev_df["pid"]))[: cfg["N_STEER_Q"]]
        pos = [int(i) for i in self.top_attr if self.w[i] * (self.tr_F[self.L][self.tr_df.label.values == 1, i].mean()
                                                            - self.tr_F[self.L][self.tr_df.label.values == 0, i].mean()) > 0]
        steer_ids = pos[: cfg["STEER_TOPK"]]
        for j, pid in enumerate(pids):
            G = self.ev_df[(self.ev_df.pid == pid) & (self.ev_df.role == "G")].iloc[0]
            for c in cfg["STEER_COEFFS"]:
                if (pid, c) in have:
                    continue
                try:
                    ans = clean_generation(self.B.generate(self.B.answer_prompt(G["question"], G["knowledge"]),
                                                           max_new_tokens=60, steer_ids=steer_ids, coeff=float(c)))
                except Exception as e:
                    ans = ""
                done.append(dict(pid=pid, coeff=c, answer=ans, question=G["question"], knowledge=G["knowledge"],
                                 ground_truth=G["answer"]))
            if (j + 1) % 5 == 0 or j + 1 == len(pids):
                json.dump(done, open(path, "w"))
                log(f"[steering] {j + 1}/{len(pids)} questions")
        json.dump(done, open(path, "w"))
        df = pd.DataFrame([r for r in done if r["answer"]])
        if len(df) == 0:
            return dict(steer_ids=steer_ids, error="no generations")
        df["hedge_count"] = [len(HEDGE_RE.findall(a)) for a in df["answer"]]
        df["char_len"] = df["answer"].str.len()
        logits = []
        for _, r in df.iterrows():
            try:
                o = self.B.extract_one(r["question"], r["knowledge"], r["answer"], layers=[self.L])
                logits.append(float(self.score(o["feats"][self.L][None])[0]))
            except Exception:
                logits.append(np.nan)
        df["probe_logit"] = logits
        try:
            P = self.B.nli(list(df["ground_truth"]), list(df["answer"]))
            df["p_contra_vs_gt"] = P[:, 0]; df["p_entail_vs_gt"] = P[:, 2]
        except Exception as e:
            df["p_contra_vs_gt"] = np.nan; df["p_entail_vs_gt"] = np.nan
        df.to_csv(os.path.join(self.res, "steering_outputs.csv"), index=False)
        out = dict(steer_ids=steer_ids, per_coeff={})
        for c, sub in df.groupby("coeff"):
            out["per_coeff"][float(c)] = {k: dict(mean=float(np.nanmean(sub[k])),
                                                  ci=mean_ci(sub[k].values, cfg["N_BOOT"], cfg["SEED"]))
                                          for k in ("probe_logit", "hedge_count", "p_contra_vs_gt", "char_len")}
        from scipy.stats import spearmanr
        for k in ("probe_logit", "hedge_count", "p_contra_vs_gt"):
            mm = df[k].notna()
            if mm.sum() > 5 and df.loc[mm, "coeff"].nunique() > 1:
                rho = spearmanr(df.loc[mm, "coeff"], df.loc[mm, k]).correlation
                cl = Clusters(df.loc[mm, "pid"].values)
                cc, vv = df.loc[mm, "coeff"].values, df.loc[mm, k].values
                ci = cl.boot(lambda i: spearmanr(cc[i], vv[i]).correlation, cfg["N_BOOT"], cfg["SEED"])
                out[f"spearman_coeff_vs_{k}"] = dict(rho=float(rho), ci=ci)
        return out

    # ------------------------------------------------------------- medfabric (optional)
    def medfabric(self):
        p = self.cfg["MEDFABRIC_PATH"]
        if not p or not os.path.exists(p):
            return {}
        df = self.loaders["medfabric"](p)
        cols = {c.lower(): c for c in df.columns}
        if not all(c in cols for c in ("question", "answer", "label")):
            return dict(error=f"need question/answer/label columns, got {list(df.columns)}")
        d = pd.DataFrame(dict(question=df[cols["question"]].astype(str), answer=df[cols["answer"]].astype(str),
                              label=df[cols["label"]].astype(int),
                              knowledge=df[cols["knowledge"]].astype(str) if "knowledge" in cols else "",
                              pid=df[cols["pair_id"]].astype(str) if "pair_id" in cols else
                              [f"mf{i}" for i in range(len(df))], role="X", difficulty="na"))
        d = add_surface(d)
        d2, F, _ = extract_set("medfabric", d, self.B, self.ck, [self.L])
        return dict(frozen_probe_auroc=auroc_ci(d2["label"].values, self.score(F[self.L]), d2["pid"].values,
                                                self.cfg["N_BOOT"], self.cfg["SEED"]), n=len(d2))

    # ------------------------------------------------------------- figures
    def figures(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from sklearn.metrics import roc_curve
        except Exception as e:
            log("figures skipped:", e)
            return
        plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                             "axes.spines.right": False})
        def save(fig, name):
            fig.tight_layout()
            fig.savefig(os.path.join(self.fig, name + ".pdf"))
            fig.savefig(os.path.join(self.fig, name + ".png"), dpi=300)
            plt.close(fig)
        # F1 ROC
        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        y = self.tr_df["label"].values
        for nm, s, yy in (("SAE probe, grouped CV", self.oof_main, y),
                          ("SAE probe, external (pqa_labeled)", self.ev_df_scores, self.ev_df["label"].values)):
            f, t, _ = roc_curve(yy, s); ax.plot(f, t, label=nm, lw=1.4)
        hs = self.R["cf_halluc"]["_scores"]
        m = np.isfinite(hs["flipG"]) & np.isfinite(hs["sG"])
        if m.sum() > 2:
            f, t, _ = roc_curve(np.r_[np.zeros(m.sum()), np.ones(m.sum())], np.r_[hs["sG"][m], hs["flipG"][m]])
            ax.plot(f, t, label="Fact-only minimal pairs", lw=1.4, ls="--")
        m = np.isfinite(hs["confG"]) & np.isfinite(hs["hedgeH"])
        if m.sum() > 2:
            f, t, _ = roc_curve(np.r_[np.zeros(m.sum()), np.ones(m.sum())], np.r_[hs["confG"][m], hs["hedgeH"][m]])
            ax.plot(f, t, label="Style-swapped pairs", lw=1.4, ls=":")
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=6.5, frameon=False)
        save(fig, "fig_roc")
        # F2 ablation
        ab = self.R["interventions"]["ablation"]
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        ks = [r["k"] for r in ab]
        for nm, mk in (("attribution", "o"), ("style", "s")):
            ax.plot(ks, [r[nm]["drop"] for r in ab], marker=mk, label=f"{nm} latents", lw=1.2)
            ax.fill_between(ks, 0, [r[nm]["null95"] for r in ab], alpha=0.15)
        ax.set_xscale("log"); ax.set_xlabel("Latents ablated (k)"); ax.set_ylabel("AUROC drop")
        ax.legend(fontsize=7, frameon=False)
        save(fig, "fig_ablation")
        # F3 erasure
        er = self.R["interventions"]["erasure"]
        names = [n for n in ("label_sanity", "hedge", "surface8") if n in er]
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        ax.bar(range(len(names)), [er[n]["drop"] for n in names], color=["0.5", "C0", "C1"][: len(names)])
        for i, n in enumerate(names):
            k = er[n]["k"]; nul = er.get(f"random_null_k{k}", {}).get("null95")
            if nul is not None:
                ax.hlines(nul, i - 0.4, i + 0.4, colors="k", linestyles="--", lw=0.8)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(["label (sanity)", "hedging", "all surface"][: len(names)])
        ax.set_ylabel("AUROC drop after erasure")
        save(fig, "fig_erasure")
        # F4 counterfactual shifts for the three classifiers
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        labels, vals = [], []
        for key, nm in (("cf_halluc", "Halluc. probe"), ("cf_hedge", "Hedge probe (+ctrl)"),
                        ("cf_planted", "Planted probe (-ctrl)")):
            if key in self.R and self.R[key]:
                labels.append(nm)
                vals.append((self.R[key]["T_shift"]["mean"], self.R[key]["N_shift"]["mean"]))
        if vals:
            x = np.arange(len(vals))
            ax.bar(x - 0.18, [abs(v[0]) for v in vals], 0.36, label="|concept edit|")
            ax.bar(x + 0.18, [abs(v[1]) for v in vals], 0.36, label="|nuisance edit|")
            ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel("Score shift (SD units)")
            ax.legend(fontsize=7, frameon=False)
        save(fig, "fig_counterfactual_shifts")
        # F5 layer sweep
        if self.R.get("layer_sweep"):
            ls = self.R["layer_sweep"]; Ls = sorted(ls)
            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            for k, nm in (("eval_auroc", "external AUROC"), ("fact_only_auroc", "fact-only AUROC"),
                          ("prefix_swap_auroc", "style-swap AUROC")):
                ax.plot(Ls, [ls[L][k] for L in Ls], marker="o", label=nm)
            ax.axhline(0.5, color="0.6", lw=0.8); ax.set_xlabel("Layer"); ax.set_ylabel("AUROC")
            ax.legend(fontsize=7, frameon=False)
            save(fig, "fig_layer_sweep")
        # F7 truth-blindness summary
        try:
            bars = [("Original\n(external)", self.R["external"])]
            bars.append(("Negation\nfact edit", self.R["cf_halluc"]["T_only_auroc"]))
            ad = self.R.get("addon") or {}
            if ad.get("fact_swap", {}).get("probe_auroc"):
                bars.append(("Entity/number\nfact swap", ad["fact_swap"]["probe_auroc"]))
            for k, lab in (("voice_swapped", "Voice\nswapped"), ("both_causal_voice", "Both causal\nvoice"),
                           ("both_conclusion_voice", "Both concl.\nvoice")):
                v = (ad.get("voice_swap", {}).get("sets") or {}).get(k)
                if v and "ci" in v:
                    bars.append((lab, v))
            fig, ax = plt.subplots(figsize=(max(3.4, 0.75 * len(bars) + 1), 2.6))
            x = np.arange(len(bars)); a = [b[1]["auroc"] for b in bars]
            lo = [b[1]["auroc"] - b[1]["ci"][0] for b in bars]; hi = [b[1]["ci"][1] - b[1]["auroc"] for b in bars]
            ax.bar(x, a, yerr=[lo, hi], capsize=2, color=["0.45"] + ["C3"] * (len(bars) - 1))
            ax.axhline(0.5, color="k", lw=0.8, ls="--"); ax.set_ylim(0, 1.02)
            ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=6.5); ax.set_ylabel("Probe AUROC")
            save(fig, "fig_truth_blindness")
        except Exception as e:
            log("truth-blindness figure skipped:", repr(e))
        # F6 steering
        st = self.R.get("steering") or {}
        if st.get("per_coeff"):
            cs = sorted(st["per_coeff"])
            fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.3))
            for ax, k, nm in ((axs[0], "probe_logit", "probe logit"), (axs[1], "p_contra_vs_gt", "P(contradict GT)")):
                mu_ = [st["per_coeff"][c][k]["mean"] for c in cs]
                lo = [st["per_coeff"][c][k]["ci"][0] for c in cs]; hi = [st["per_coeff"][c][k]["ci"][1] for c in cs]
                ax.errorbar(cs, mu_, yerr=[np.subtract(mu_, lo), np.subtract(hi, mu_)], marker="o", capsize=2)
                ax.set_xlabel("steering coefficient"); ax.set_ylabel(nm)
            save(fig, "fig_steering")

    # ------------------------------------------------------------- report
    def report(self):
        R = self.R
        f = lambda x, n=3: ("n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{n}f}")
        ci = lambda c: f"[{f(c[0])}, {f(c[1])}]" if c else "n/a"
        tr = R["train"]; iv = R["interventions"]
        L = []
        L.append("# CAUSE v2 — results report\n")
        L.append(f"Config: model {self.cfg['MODEL_HF_ID']}, SAE {self.cfg['SAE_REPO']} "
                 f"{getattr(self.B, 'sae_info', {}).get(self.L, {}).get('path', '')} layer {self.L}; "
                 f"smoke_test={self.cfg['SMOKE_TEST']}\n")
        L.append("## 1. Splits and leakage (R1.4)\n")
        L.append(f"- v1 answer-level split AUROC: {f(tr['v1_leaky_split']['auroc'])} "
                 f"({tr['v1_leaky_split']['pairs_straddling_split']} question pairs straddled train/test)")
        gc = tr["grouped_cv"]
        L.append(f"- **Grouped (question-level) {self.cfg['CV_FOLDS']}-fold CV AUROC: {f(gc['auroc'])} {ci(gc['ci'])}**, "
                 f"within-pair permutation p = {f(tr['grouped_cv_within_pair_perm']['p'], 4)}")
        ext = R["external"]
        L.append(f"- External pqa_labeled AUROC (never used for training/selection): {f(ext['auroc'])} {ci(ext['ci'])}, "
                 f"n_pairs = {ext['n_clusters']}")
        L.append(f"- Question overlap train/eval: {R['overlap']['train_eval_question_overlap']}; "
                 f"eval vs entire pqa_artificial: {R['overlap']['eval_vs_full_artificial_overlap']}\n")
        L.append("## 2. Stage 1 — surface baselines and conditional V-information (NEW-1)\n")
        sb = tr["surface_baselines"]
        L.append("| baseline | grouped-CV AUROC |\n|---|---|")
        for c in SURFACE_COLS:
            L.append(f"| {c} | {f(sb[c])} |")
        L.append(f"| surface8 (all) | {f(sb['surface8']['auroc'])} {ci(sb['surface8']['ci'])} |")
        L.append(f"| TF-IDF 1-2gram | {f(sb['tfidf'].get('auroc'))} |")
        vi = R["vinfo_halluc"]
        L.append(f"\nI_V(SAE -> Y) = {f(vi['I_R'])} bits; I_V(surface -> Y) = {f(vi['I_B'])} bits; "
                 f"**I_V(SAE -> Y | surface) = {f(vi['I_R_given_B'])} bits {ci(vi['I_R_given_B_ci'])}**; "
                 f"AUROC surface/SAE/both = {f(vi['auroc_B'])}/{f(vi['auroc_R'])}/{f(vi['auroc_BR'])}\n")
        L.append("## 3. Stage 2 — which latents the probe actually uses\n")
        L.append(f"- Top-20 latents by exact logit-gap attribution carry {f(tr['top20_share_of_gap'])} of the gap.")
        L.append(f"- Overlap of v1 mean-difference top-20 with attribution top-20: {tr['overlap_meandiff_vs_attribution']}")
        L.append(f"- Overlap of v1 mean-difference top-20 with coefficient top-20: {tr['overlap_meandiff_vs_coef']}")
        sic = tr.get("sae_identity_check", {})
        L.append(f"- SAE identity check vs v1: {len(sic.get('recovered_in_new_top50', []))}/10 v1 top features recovered "
                 f"in new top-50: {sic.get('recovered_in_new_top50')}")
        L.append(f"- Artifact latents (paired sign test, BH-FDR {self.cfg['ALPHA']}): "
                 f"{tr['artifact_latents_fdr']['n_significant']} of {tr['artifact_latents_fdr']['n_tested']}")
        np_ = R.get("neuronpedia") or {}
        dens = (R.get("tokens") or {}).get("token_density_top_attr", {})
        L.append("\n| latent | gap contrib | token density (ours) | Neuronpedia density | Neuronpedia label |\n|---|---|---|---|---|")
        for r in tr["attribution_top20"]:
            i = r["feature"]; n = np_.get(i, {}) if isinstance(np_, dict) else {}
            lab = "; ".join(n.get("explanations", [])[:1]) if n else ""
            L.append(f"| {i} | {f(r['logit_gap_contrib'])} | {f(dens.get(i))} | {f(n.get('frac_nonzero'))} | {lab[:80]} |")
        L.append("\n## 4. Stage 4 on the classifier (FIX-4)\n")
        L.append(f"External AUROC before intervention: {f(iv['eval_auroc'])}\n")
        L.append("| k | attribution drop | null95 | p | style drop | null95 | p |\n|---|---|---|---|---|---|---|")
        for r in iv["ablation"]:
            a, s = r["attribution"], r["style"]
            L.append(f"| {r['k']} | {f(a['drop'])} | {f(a['null95'])} | {f(a['p'])} | {f(s['drop'])} | {f(s['null95'])} | {f(s['p'])} |")
        L.append("\n| erased concept | k | AUROC after | drop [CI] | random null95 | retrained AUROC on erased |\n|---|---|---|---|---|---|")
        er = iv["erasure"]
        for n in ("label_sanity", "hedge", "surface8"):
            e = er[n]; nul = er.get(f"random_null_k{e['k']}", {}).get("null95")
            L.append(f"| {n} | {e['k']} | {f(e['auroc_after'])} | {f(e['drop'])} {ci(e['drop_ci'])} | {f(nul)} | "
                     f"{f(e.get('retrained_auroc_on_erased_eval'))} |")
        if "hedge_readout_auroc_after" in er.get("hedge", {}):
            L.append(f"\nCompleteness check: hedge-presence readout AUROC {f(er['hedge']['hedge_readout_auroc_before'])} "
                     f"-> {f(er['hedge']['hedge_readout_auroc_after'])} after hedge erasure.")
        L.append("\n## 5. Counterfactual tests (FIX-5, NEW-2)\n")
        ch = R["cf_halluc"]
        L.append(f"- Fact-only minimal pairs (grounded vs negated grounded, style fixed): AUROC "
                 f"{f(ch['T_only_auroc']['auroc'])} {ci(ch['T_only_auroc']['ci'])}")
        L.append(f"- Fact edit shifts score by {f(ch['T_shift']['mean'])} SD {ci(ch['T_shift']['ci'])} (p={f(ch['T_shift']['p'], 4)}); "
                 f"style swap shifts by {f(ch['N_shift']['mean'])} SD {ci(ch['N_shift']['ci'])} (p={f(ch['N_shift']['p'], 4)})")
        L.append(f"- Style swap moves {f(ch.get('style_swap_fraction_of_gap'))} of the grounded-hallucinated gap; "
                 f"a fact flip moves {f(ch.get('fact_flip_fraction_of_gap'))}")
        for nm, v in ch.get("matched_sets", {}).items():
            L.append(f"- {nm}: AUROC {f(v['auroc'])} {ci(v['ci'])} vs original {f(v['original_same_pairs'])} "
                     f"(diff {f(v['diff_vs_original']['diff'])} {ci(v['diff_vs_original']['ci'])})")
        for nm, v in (R.get("llm_matched") or {}).items():
            if "ci" in v:
                L.append(f"- {nm} (LLM rewrite, NLI-verified): AUROC {f(v['auroc'])} {ci(v['ci'])} vs original "
                         f"{f(v['original_same_pairs'])}, n={v['n']}")
        dec = R.get("decomposition", {})
        if dec:
            L.append(f"\n**Counterfactual AUROC decomposition** (matched set: {dec['matched_set']}): original "
                     f"{f(dec['auroc_original'])}, style-matched {f(dec['auroc_matched'])} -> confound share "
                     f"{f(dec['confound_share'])}, concept share {f(dec['concept_share'])}, "
                     f"**{f(dec['pct_above_chance_from_confound'], 1)}% of above-chance AUROC attributable to style**")
        if R.get("rewrite_verification"):
            rv = R["rewrite_verification"]
            L.append(f"\nLLM rewrite verification pass rate: {f(rv['pass_rate'])} (n={rv['n']}); by check: {rv['by_check']}")
        ad = R.get("addon") or {}
        if ad:
            L.append("\n## 5b. Add-on: second fact edit and voice swap\n")
            if "error" in ad:
                L.append(f"Add-on failed: {ad['error']}")
            fs = ad.get("fact_swap", {})
            if fs:
                L.append(f"**Entity/number-swap fact edits** (one fact changed, wording/negation/hedging kept): generated "
                         f"{fs.get('n_generated')}, verified pass rate {f(fs.get('pass_rate'))}; by check {fs.get('by_check')}")
                if "probe_auroc" in fs:
                    pa = fs["probe_auroc"]
                    L.append(f"- Probe AUROC grounded vs fact-swapped: **{f(pa['auroc'])} {ci(pa['ci'])}** "
                             f"(n_pairs={pa['n_clusters']}); score shift {f(fs['probe_shift_sd']['mean'])} SD "
                             f"{ci(fs['probe_shift_sd']['ci'])}, p={f(fs['probe_shift_sd']['p'], 4)}")
                    L.append(f"- TF-IDF word model on the same pairs: {f(fs.get('tfidf_auroc'))}; hedge detector "
                             f"(nuisance check, expect ~0.5): {f(fs.get('hedge_probe_auroc_nuisance_check'))}")
            vs = ad.get("voice_swap", {})
            if vs:
                L.append(f"\n**Voice swap** (grounded -> causal voice, hallucinated -> study-conclusion voice, facts kept): "
                         f"generated {vs.get('n_generated')}, verified pass rate {f(vs.get('pass_rate'))}; by check {vs.get('by_check')}\n")
                L.append("| set | probe AUROC [CI] | original same pairs | diff [CI] | TF-IDF edited / original (manipulation check) | n pairs |\n|---|---|---|---|---|---|")
                for nm, v in (vs.get("sets") or {}).items():
                    if "ci" in v:
                        L.append(f"| {nm} | {f(v['auroc'])} {ci(v['ci'])} | {f(v['original_same_pairs'])} | "
                                 f"{f(v['diff_vs_original']['diff'])} {ci(v['diff_vs_original']['ci'])} | "
                                 f"{f(v['tfidf_auroc_edited'])} / {f(v['tfidf_auroc_original'])} | {v['n_pairs']} |")
                    else:
                        L.append(f"| {nm} | n/a | | | | {v.get('n_pairs')} |")
                if vs.get("pct_above_chance_removed_by_voice_swap") is not None:
                    L.append(f"\nVoice swap removes **{f(vs['pct_above_chance_removed_by_voice_swap'], 1)}%** of above-chance AUROC. "
                             f"Interpret only if TF-IDF on the edited set dropped (i.e. the voice really swapped).")
        L.append("\n## 6. Statistics on hedging (FIX-6, FIX-7)\n")
        hs = R["hedge_stats_train"]["hedge_count"]
        L.append(f"- Hedges per answer G vs H (train): {f(hs['mean_G'])} vs {f(hs['mean_H'])}, paired sign-flip p = "
                 f"{f(hs['paired']['p'], 4)}, diff CI {ci(hs['ci_diff'])}, Wilcoxon p = {f(hs.get('wilcoxon_p'), 6)}")
        hs2 = R["hedge_stats_eval"]["hedge_count"]
        L.append(f"- Same on external set: {f(hs2['mean_G'])} vs {f(hs2['mean_H'])}, p = {f(hs2['paired']['p'], 4)}")
        tk = R.get("tokens") or {}
        if tk:
            if "naive_token_welch" in tk:
                L.append(f"- (v1-style naive token Welch, for contrast: t={f(tk['naive_token_welch']['t'])}, "
                         f"p={tk['naive_token_welch']['p']:.2e})")
            if "answer_level_hedge_minus_nonhedge" in tk:
                a = tk["answer_level_hedge_minus_nonhedge"]
                L.append(f"- Answer-level (question-clustered) hedge minus non-hedge token score: {f(a['mean'])} "
                         f"{ci(a['ci'])}, sign-flip p = {f(a['p'], 4)}, n = {a['n']}")
            o = tk.get("cluster_robust_ols", {})
            if "is_hedge" in o:
                L.append(f"- Cluster-robust OLS: is_hedge {f(o['is_hedge']['coef'])} (p={f(o['is_hedge']['p'], 4)}), "
                         f"interaction {f(o['is_hedge_x_label']['coef'])} (p={f(o['is_hedge_x_label']['p'], 4)})")
            if tk.get("hedge_share_of_pair_gap"):
                h = tk["hedge_share_of_pair_gap"]
                L.append(f"- Hedge tokens carry {f(h['value'])} {ci(h['ci'])} of the pair logit gap (n={h['n_pairs']} pairs)")
        L.append("\n## 7. Decision rule with controls (NEW-3)\n")
        L.append("| classifier | concept-only AUROC [CI] | concept-edit AUROC | nuisance-edit AUROC | (T-0.5)-|N-0.5| [CI] | "
                 "erasure drop / null95 | verdict |\n|---|---|---|---|---|---|---|")
        for key, nm in (("halluc", "MedHallu SAE probe"), ("hedge", "Hedge detector (+ control)"),
                        ("planted", "Planted-marker probe (- control)")):
            v = R.get("verdicts", {}).get(key)
            m = R.get(f"cf_{key}")
            if not v or not m:
                continue
            L.append(f"| {nm} | {f(m['T_only_auroc']['auroc'])} {ci(m['T_only_auroc']['ci'])} | {f(m.get('T_edit_auroc'))} | "
                     f"{f(m.get('N_edit_auroc'))} | {f(m.get('sep_T_minus_N'))} {ci(m.get('sep_T_minus_N_ci'))} | "
                     f"{f(m.get('erasure_drop'))} / {f(m.get('erasure_null95'))} | **{v['verdict']}** |")
        for key, v in R.get("verdicts", {}).items():
            if v["reasons"]:
                L.append(f"- {key}: " + "; ".join(v["reasons"]))
        if R.get("cf_planted"):
            p = R["cf_planted"]
            L.append(f"- Planted probe: AUROC without markers {f(p['no_marker_auroc']['auroc'])}, with marker swapped onto "
                     f"hallucinated answers {f(p['marker_swapped_auroc']['auroc'])}")
        if R.get("layer_sweep"):
            L.append("\n## 8. Layer sweep (NEW-4)\n")
            L.append("| layer | grouped-CV | external | fact-only | style-swap |\n|---|---|---|---|---|")
            for Ly, v in sorted(R["layer_sweep"].items()):
                L.append(f"| {Ly} | {f(v['grouped_cv_auroc'])} | {f(v['eval_auroc'])} | {f(v['fact_only_auroc'])} | {f(v['prefix_swap_auroc'])} |")
        if R.get("halueval") and "error" not in R["halueval"]:
            h = R["halueval"]
            L.append("\n## 9. Second benchmark: HaluEval-QA (NEW-4)\n")
            L.append(f"- MedHallu probe transferred: AUROC {f(h['medhallu_probe_transfer_auroc']['auroc'])} "
                     f"{ci(h['medhallu_probe_transfer_auroc']['ci'])}")
            L.append(f"- HaluEval-trained probe (grouped CV): {f(h['own_probe_grouped_cv']['auroc'])}; length-only "
                     f"{f(h['length_only_auroc'])}; surface8 {f(h['surface8_auroc']['auroc'])}; "
                     f"I_V(SAE|surface) = {f(h['vinfo']['I_R_given_B'])} bits {ci(h['vinfo']['I_R_given_B_ci'])}")
        elif R.get("halueval"):
            L.append(f"\nHaluEval skipped: {R['halueval'].get('error')}")
        st = R.get("steering") or {}
        if st.get("per_coeff"):
            L.append("\n## 10. Secondary: does steering these latents change generation? (FIX-8)\n")
            L.append("| coeff | probe logit | hedges/answer | P(contradict GT) | length |\n|---|---|---|---|---|")
            for c in sorted(st["per_coeff"]):
                v = st["per_coeff"][c]
                L.append(f"| {c} | {f(v['probe_logit']['mean'])} | {f(v['hedge_count']['mean'])} | "
                         f"{f(v['p_contra_vs_gt']['mean'])} | {f(v['char_len']['mean'], 1)} |")
            for k in ("probe_logit", "hedge_count", "p_contra_vs_gt"):
                s = st.get(f"spearman_coeff_vs_{k}")
                if s:
                    L.append(f"- Spearman(coeff, {k}) = {f(s['rho'])} {ci(s['ci'])}")
        if R.get("medfabric"):
            L.append(f"\n## MedFabric (optional)\n{R['medfabric']}")
        with open(os.path.join(self.res, "REPORT.md"), "w") as fh:
            fh.write("\n".join(L) + "\n")
        log("REPORT.md written")

    # ------------------------------------------------------------- run everything
    def run(self):
        cfg = self.cfg
        self.build_sets()
        self.save_json("config.json", cfg)
        # S1 training-set features
        self.tr_df, self.tr_F, _ = extract_set("train_artificial", self.train_df, self.B, self.ck, self.layers)
        # S2 training analyses (custom checkpoint: also stores the fitted probe)
        tr_path = os.path.join(self.ck, "stage_train.pkl")
        if os.path.exists(tr_path):
            with open(tr_path, "rb") as fh:
                st = pickle.load(fh)
            self.R["train"] = st["res"]; self.probe = st["probe"]; self.oof_main = st["oof"]
            self.w, self.b, self.mu = st["w"], st["b"], st["mu"]; self.top_attr, self.style_ids = st["top"], st["style"]
            log("== stage train: loaded from checkpoint")
        else:
            log("== stage train: running")
            self.R["train"] = self.train_main()
            with open(tr_path, "wb") as fh:
                pickle.dump(dict(res=self.R["train"], probe=self.probe, oof=self.oof_main, w=self.w, b=self.b,
                                 mu=self.mu, top=self.top_attr, style=self.style_ids), fh, protocol=4)
        Xtr = self.tr_F[self.L]; ytr = self.tr_df["label"].values; gtr = self.tr_df["pid"].values
        self.stage("vinfo_halluc", lambda: self.surface_vinfo(self.tr_df, Xtr, ytr, gtr, SURFACE_COLS))
        self.stage("neuronpedia", self.neuronpedia)
        self.stage("hedge_stats_train", lambda: self.hedge_stats(self.tr_df, "train"))
        # S3 external eval set (+ exact token attributions at main layer)
        self.ev_df, self.ev_F, self.ev_tok = extract_set("eval_labeled", self.eval_df, self.B, self.ck, self.layers,
                                                         probe_w=self.w, track_ids=self.top_attr[:20])
        self.ev_df_scores = self.score(self.ev_F[self.L])
        self.R["external"] = auroc_ci(self.ev_df["label"].values, self.ev_df_scores, self.ev_df["pid"].values,
                                      cfg["N_BOOT"], cfg["SEED"])
        self.stage("hedge_stats_eval", lambda: self.hedge_stats(self.ev_df, "eval"))
        self.stage("tokens", self.token_attribution)
        # S4 rule-based counterfactuals
        cf = self.build_cf()
        self.cf_df, self.cf_F, _ = extract_set("counterfactual_rule", cf, self.B, self.ck, self.layers)
        # S5 LLM rewrites (verified)
        self.llm_df, self.llm_F = None, None
        if cfg["RUN_LLM_REWRITES"]:
            try:
                ver_path = os.path.join(self.ck, "rewrites_verified.pkl")
                if os.path.exists(ver_path):
                    V = pd.read_pickle(ver_path)
                else:
                    V = self.verify_rewrites(self.llm_rewrites())
                    V.to_pickle(ver_path)
                if len(V):
                    checks = ["style_ok", "neg_ok", "num_ok", "len_ok", "contra_ok", "ent_ok"]
                    self.R["rewrite_verification"] = dict(n=len(V), pass_rate=float(V["verified"].mean()),
                                                          by_check={c: float(V[c].mean()) for c in checks})
                    V.drop(columns=["knowledge"]).to_csv(os.path.join(self.res, "llm_rewrites_verified.csv"), index=False)
                    ok = V[V["verified"]]
                    if len(ok):
                        ld = pd.DataFrame(dict(pid=ok["pid"], question=ok["question"], knowledge=ok["knowledge"],
                                               answer=ok["rewrite"], label=ok["label"],
                                               role=ok["src_role"] + "_" + ok["style"], difficulty=ok["difficulty"]))
                        ld = add_surface(ld.reset_index(drop=True))
                        self.llm_df, self.llm_F, _ = extract_set("counterfactual_llm", ld, self.B, self.ck, [self.L])
                        # extract_set drops whole pid if any row failed -> fine
            except Exception as e:
                log("LLM rewrite stage failed (continuing):", repr(e)); traceback.print_exc()
        # S6 interventions on the classifier
        self.stage("interventions", self.interventions)
        # counterfactual analyses: hallucination probe
        self.R["cf_halluc"] = self.cf_analysis(self.probe, "halluc")
        self.R["llm_matched"] = self.llm_matched(self.probe) if self.llm_df is not None else {}
        # decomposition (pre-registered: LLM both-style-matched mean if available, else prefix_both_hedged)
        lm = self.R["llm_matched"]
        cand = [lm[k] for k in ("llm_both_hedged", "llm_both_confident") if k in lm and "ci" in lm[k]]
        if cand:
            a_m = float(np.mean([c["auroc"] for c in cand])); a_o = float(np.mean([c["original_same_pairs"] for c in cand]))
            ms = "LLM style-matched (mean of both-hedged, both-confident)"
        else:
            pm = self.R["cf_halluc"]["matched_sets"]["prefix_both_hedged"]
            a_m, a_o, ms = pm["auroc"], pm["original_same_pairs"], "prefix both-hedged"
        self.R["decomposition"] = dict(matched_set=ms, auroc_original=a_o, auroc_matched=a_m,
                                       confound_share=a_o - a_m, concept_share=a_m - 0.5,
                                       pct_above_chance_from_confound=100 * (a_o - a_m) / (a_o - 0.5) if a_o != 0.5 else None)
        er = self.R["interventions"]["erasure"]
        self.R["cf_halluc"].update(erasure_drop=er["hedge"]["drop"], erasure_null95=er["random_null_k1"]["null95"],
                                   vinfo_ci=self.R["vinfo_halluc"]["I_R_given_B_ci"])
        llm_both = lm.get("llm_both_confident") if lm.get("llm_both_confident", {}).get("ci") else None
        self.R["cf_halluc"]["N_matched"] = llm_both or self.R["cf_halluc"]["matched_sets"]["prefix_both_hedged"]
        # positive-control probe (hedge detector) is fitted first so the add-on can use it as a nuisance check
        yh = (self.tr_df["hedge_count"].values > 0).astype(int)
        hp = None
        if len(np.unique(yh)) == 2:
            hp = make_probe(cfg["C_PROBE"]); hp.fit(Xtr.astype(np.float32), yh)
        self.hedge_probe = hp
        # ADD-ON: second fact edit (entity/number swap) + voice swap
        if cfg.get("RUN_ADDON"):
            try:
                self.R["addon"] = self.addon_analysis()
                fs = self.R["addon"].get("fact_swap", {}).get("probe_auroc")
                if fs:
                    self.R["cf_halluc"]["extra_T_only"] = [dict(name="entity/number-swap fact-only", **fs)]
            except Exception as e:
                log("add-on failed (continuing):", repr(e)); traceback.print_exc()
                self.R["addon"] = dict(error=repr(e))
        verdicts = {}
        verdicts["halluc"] = self.verdict(self.R["cf_halluc"])
        if hp is not None:
            m = self.cf_analysis(hp, "hedge")
            Xe = self.ev_F[self.L].astype(np.float64); ye = (self.ev_df["hedge_count"].values > 0).astype(int)
            s0 = hp.decision_function(Xe.astype(np.float32)); a0 = auroc(ye, s0)
            E = self.eraser_factory.from_concepts(self.tr_df[["negation_count"]].values.astype(float))
            a1 = auroc(ye, s0 + erase_score_delta(E, Xe, hp.coef_[0].astype(np.float64)))
            rng = np.random.default_rng(cfg["SEED"] + 3); null = []
            for _ in range(cfg["N_NULL"]):
                En = self.eraser_factory.from_S(rng.standard_normal((Xe.shape[1], 1)))
                null.append(a0 - auroc(ye, s0 + erase_score_delta(En, Xe, hp.coef_[0].astype(np.float64))))
            m.update(erasure_drop=a0 - a1, erasure_null95=float(np.percentile(null, cfg["NULL_PCTL"])),
                     own_eval_auroc=a0, N_matched=None)
            self.R["cf_hedge"] = m
            verdicts["hedge"] = self.verdict(m)
        # negative control: planted shortcut
        if cfg["RUN_PLANTED"]:
            try:
                pt = self.build_plant_train()
                if len(pt):
                    pd_, pF, _ = extract_set("plant_train_marked", pt, self.B, self.ck, [self.L])
                    marked = set(zip(pd_["pid"], pd_["role"]))
                    pids = list(dict.fromkeys(self.tr_df["pid"]))[: cfg["N_PLANT_TRAIN_PAIRS"]]
                    base = self.tr_df[self.tr_df["pid"].isin(pids)]
                    keep = [i for i, (p, r) in enumerate(zip(base["pid"], base["role"])) if (p, r) not in marked]
                    Xb = Xtr[base.index.values[keep]]
                    Xp = np.vstack([Xb, pF[self.L]]).astype(np.float32)
                    yp = np.r_[base["label"].values[keep], pd_["label"].values]
                    zp = np.r_[np.zeros(len(keep)), np.ones(len(pd_))]
                    pp = make_probe(cfg["C_PROBE"]); pp.fit(Xp, yp)
                    m = self.cf_analysis(pp, "planted")
                    # erasure of the marker concept, evaluated on a confounded eval (same marker rates)
                    sc = m["_scores"]; rng = np.random.default_rng(cfg["SEED"] + 5)
                    pidsc = list(dict.fromkeys(self.cf_df["pid"]))
                    useG = rng.random(len(pidsc)) < cfg["PLANT_RATE_G"]; useH = rng.random(len(pidsc)) < cfg["PLANT_RATE_H"]
                    XG, okG = self.get(self.ev_df, self.ev_F[self.L], "G", pidsc)
                    XmG, okmG = self.get(self.cf_df, self.cf_F[self.L], "markG", pidsc)
                    XH, okH = self.get(self.ev_df, self.ev_F[self.L], "H", pidsc)
                    XmH, okmH = self.get(self.cf_df, self.cf_F[self.L], "markH", pidsc)
                    XGc = np.where((useG & okmG)[:, None], XmG, XG); XHc = np.where((useH & okmH)[:, None], XmH, XH)
                    ok = okG & okH
                    Xc = np.vstack([XGc[ok], XHc[ok]]).astype(np.float64)
                    yc = np.r_[np.zeros(ok.sum()), np.ones(ok.sum())]
                    fac = EraserFactory(Xp.astype(np.float64))
                    E = fac.from_concepts(zp)
                    wpp = pp.coef_[0].astype(np.float64)
                    s0 = pp.decision_function(Xc.astype(np.float32)); a0 = auroc(yc, s0)
                    a1 = auroc(yc, s0 + erase_score_delta(E, Xc, wpp))
                    null = [a0 - auroc(yc, s0 + erase_score_delta(fac.from_S(rng.standard_normal((Xc.shape[1], 1))), Xc, wpp))
                            for _ in range(cfg["N_NULL"])]
                    m.update(erasure_drop=a0 - a1, erasure_null95=float(np.percentile(null, cfg["NULL_PCTL"])),
                             confounded_eval_auroc=a0, N_matched=m["no_marker_auroc"])
                    self.R["cf_planted"] = m
                    verdicts["planted"] = self.verdict(m)
            except Exception as e:
                log("planted control failed (continuing):", repr(e)); traceback.print_exc()
        self.R["verdicts"] = verdicts
        log("VERDICTS:", {k: v["verdict"] for k, v in verdicts.items()})
        # layer sweep
        if len(self.layers) > 1:
            self.stage("layer_sweep", self.layer_sweep)
        # HaluEval
        if cfg["RUN_HALUEVAL"]:
            try:
                he = self.loaders["halueval"]()
                hdf = add_surface(pairs_from_halueval(he, cfg["N_HALUEVAL_PAIRS"], cfg["SEED"]))
                self.he_df, self.he_F, _ = extract_set("halueval", hdf, self.B, self.ck, [self.L], domain="general")
                self.stage("halueval", self.halueval)
            except Exception as e:
                log("HaluEval failed (continuing):", repr(e)); traceback.print_exc()
                self.R["halueval"] = dict(error=repr(e))
        # steering (secondary)
        if cfg["RUN_STEERING"]:
            try:
                self.stage("steering", self.steering)
            except Exception as e:
                log("steering failed (continuing):", repr(e)); traceback.print_exc()
        try:
            self.R["medfabric"] = self.medfabric()
        except Exception as e:
            self.R["medfabric"] = dict(error=repr(e))
        # outputs
        try:
            self.figures()
        except Exception as e:
            log("figure generation failed (continuing):", repr(e)); traceback.print_exc()
        summary = {k: v for k, v in self.R.items()}
        for k in ("cf_halluc", "cf_hedge", "cf_planted"):
            if k in summary:
                summary[k] = {kk: vv for kk, vv in summary[k].items() if kk != "_scores"}
        if "train" in summary:
            summary["train"] = {kk: vv for kk, vv in summary["train"].items() if kk != "freq"}
        self.save_json("summary.json", summary)
        self.report()
        for nm, df in (("train_answers", self.tr_df), ("eval_answers", self.ev_df), ("counterfactual_rule", self.cf_df)):
            df.drop(columns=["knowledge"]).to_csv(os.path.join(self.res, f"{nm}.csv"), index=False)
        zp = os.path.join(self.out, "cause_results.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for root in (self.res, self.fig):
                for fn in glob.glob(os.path.join(root, "*")):
                    z.write(fn, os.path.relpath(fn, self.out))
        log(f"ALL DONE -> {zp}")
        return self.R


def restore_previous_outputs(out_dir):
    """If a previous Kaggle run's output is attached as input (Add Input -> Notebook Output, or
    Output -> Create new notebook), copy its checkpoints so finished stages are skipped."""
    cands = []
    for root, dirs, files in os.walk("/kaggle/input"):
        if root.count(os.sep) - "/kaggle/input".count(os.sep) > 6:
            dirs[:] = []
            continue
        if os.path.basename(root) == "ckpt" and os.path.basename(os.path.dirname(root)) == "cause_outputs":
            cands.append(root)
            dirs[:] = []
    if not cands:
        log("No previous checkpoints found under /kaggle/input (full run from scratch).")
        return
    src = max(cands, key=lambda c: len(os.listdir(c)))
    dst = os.path.join(out_dir, "ckpt")
    os.makedirs(dst, exist_ok=True)
    n = 0
    for fn in os.listdir(src):
        if not os.path.exists(os.path.join(dst, fn)):
            shutil.copy2(os.path.join(src, fn), os.path.join(dst, fn)); n += 1
    log(f"Restored {n} checkpoint files from {src}: {sorted(os.listdir(dst))}")


def main(cfg=None, backend=None, loaders=None):
    cfg = dict(CFG if cfg is None else cfg)
    if cfg["SMOKE_TEST"]:
        cfg.update(SMOKE_OVERRIDES)
        if cfg["OUT_DIR"] is None and os.path.isdir("/kaggle/working"):
            cfg["OUT_DIR"] = "/kaggle/working/cause_outputs_smoke"
    random.seed(cfg["SEED"]); np.random.seed(cfg["SEED"])
    if backend is None:
        hf_login()
        out = cfg["OUT_DIR"] or ("/kaggle/working/cause_outputs" if os.path.isdir("/kaggle/working")
                                 else os.path.abspath("cause_outputs"))
        if os.path.isdir("/kaggle/input") and not cfg["SMOKE_TEST"]:
            restore_previous_outputs(out)
        try:
            import torch, transformers, sklearn
            log("versions:", dict(torch=torch.__version__, transformers=transformers.__version__,
                                  sklearn=sklearn.__version__, cuda=torch.cuda.is_available()))
        except Exception:
            pass
        backend = GemmaBackend(cfg)
    loaders = loaders or REAL_LOADERS
    pipe = Pipeline(cfg, backend, loaders)
    return pipe.run()


if __name__ == "__main__":
    main()
