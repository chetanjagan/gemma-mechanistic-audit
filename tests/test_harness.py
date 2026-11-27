"""End-to-end test of cause_pipeline.py with a mock Gemma/SAE backend (no torch / GPU needed)."""
import os as _os, sys as _sys, tempfile as _tf
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
TMP = _tf.mkdtemp(prefix="cause_test_")

import os, sys, re, shutil, hashlib, json, time
import numpy as np, pandas as pd
import cause_pipeline as cp

D = 256

def h(s, mod):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % mod

class MockBackend:
    def __init__(self, layers, fail_every=97):
        self.layers = layers
        self.n_features = D
        self.calls = 0
        self.fail_every = fail_every

    def _token_feats(self, answer, L):
        toks = list(re.finditer(r"\S+", answer))
        F = np.zeros((len(toks), D), np.float32)
        spans = []
        for j, m in enumerate(toks):
            w = m.group(0).lower().strip(".,;:")
            F[j, 20 + h(w + str(L), D - 20)] += 1.0
            F[j, 20 + h(w, D - 20)] += 0.5
            if cp.HEDGE_RE.fullmatch(w):
                F[j, h(w, 5)] += 3.0                          # hedge latents 0..4
            if w in ("not", "no", "never"):
                F[j, 5] += 1.5                                # negation latent
            if w == "[1]":
                F[j, 6] += 4.0                                # marker latent
            spans.append((m.start(), m.end()))
        return F, np.array(spans, np.int32)

    def extract_one(self, question, knowledge, answer, domain="medical", layers=None, probe_w=None, track_ids=None):
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            raise RuntimeError("simulated CUDA hiccup")
        answer = (answer or "").strip()
        if not answer:
            raise ValueError("empty")
        layers = layers or self.layers
        out = {"feats": {}, "ntok": 0}
        for L in layers:
            F, spans = self._token_feats(answer, L)
            out["feats"][L] = F.mean(0)
            out["ntok"] = len(F)
            if L == layers[0] and probe_w is not None:
                out["tok_score"] = F @ np.asarray(probe_w, np.float32)
                out["spans"] = spans
                if track_ids is not None:
                    out["track_active"] = (F[:, list(track_ids)] > 0).sum(0).astype(np.int32)
        return out

    OUTS = ["mortality", "readmission", "pain scores", "HbA1c", "blood pressure", "recurrence", "fracture risk",
            "pain", "sepsis"]

    def generate(self, user_text, max_new_tokens=80, steer_ids=None, coeff=0.0):
        self.gen_calls = getattr(self, "gen_calls", 0) + 1
        if "becomes FALSE" in user_text:
            stmt = user_text.split("Statement: ", 1)[1]
            for o in self.OUTS:
                if o in stmt:
                    new = [x for x in self.OUTS if x != o and x not in stmt][0]
                    return stmt.replace(o, new, 1) + "<end_of_turn>"
            return stmt + "<end_of_turn>"
        if "cause-and-effect voice" in user_text:
            stmt = user_text.split("Statement: ", 1)[1]
            r = re.sub(r"\bmay reduce\b", "significantly reduces", stmt)
            r = re.sub(r"\b(results suggest a benefit|and results suggest)\b", "leading to benefit", r)
            r = cp.HEDGE_RE.sub("", r); r = re.sub(r"\s+", " ", r).strip()
            return r + "<end_of_turn>"
        if "research-abstract conclusion" in user_text:
            stmt = user_text.split("Statement: ", 1)[1]
            return (cp.add_prefix(stmt, "our results suggest that ") or stmt) + "<end_of_turn>"
        if user_text.startswith("Rewrite"):
            stmt = user_text.split("Statement: ", 1)[1]
            if "hedged" in user_text:
                r = cp.add_prefix(stmt, cp.HEDGE_PREFIX) or stmt
            else:
                r = re.sub(r"\bmay reduce\b", "reduces", stmt); r = re.sub(r"\bappears to help\b", "helps", r)
                r = cp.HEDGE_RE.sub("", r); r = re.sub(r"\s+", " ", r).strip()
            return f"Here is the rewritten statement:\n{r}<end_of_turn>"
        base = "The study shows the treatment improves outcomes"
        if coeff < 0:
            base = "The data may suggest the treatment improves outcomes"
        return base + ".<end_of_turn><eos>"

    def answer_prompt(self, q, k, domain="medical"):
        return f"Answer: {q}"

    def nli(self, premises, hypotheses, bs=16):
        out = []
        for p, q in zip(premises, hypotheses):
            op = {o for o in self.OUTS if o in p}; oq = {o for o in self.OUTS if o in q}
            if op and oq and op != oq:
                out.append([0.9, 0.05, 0.05]); continue
            r = h(p + "||" + q, 100) / 100.0
            contra = 0.05 + 0.3 * (r > 0.85)
            ent = 0.9 - contra
            out.append([contra, 1 - contra - ent, ent])
        return np.array(out)

def fake_medhallu(seed=0):
    rng = np.random.default_rng(seed)
    drugs = ["metformin", "aspirin", "statins", "vitamin D", "ACE inhibitors", "beta blockers", "insulin", "MRI screening"]
    outcomes = ["mortality", "readmission", "pain scores", "HbA1c", "blood pressure", "recurrence", "fracture risk"]
    pops = ["elderly patients", "children", "women", "patients with diabetes", "smokers", "ICU patients"]
    def rows(n, prefix):
        R = []
        for i in range(n):
            d, o, p = rng.choice(drugs), rng.choice(outcomes), rng.choice(pops)
            hedge = rng.random() < 0.45
            gt = (f"Yes, {d} may reduce {o} in {p}, and results suggest a benefit." if hedge
                  else f"Yes, {d} is associated with lower {o} in {p} in this study.")
            hl = (f"No, {d} increases {o} in {p} by {rng.integers(10, 60)} percent." if rng.random() < 0.8
                  else f"{d} possibly has no effect on {o} in {p}.")
            if rng.random() < 0.1:
                gt = "Yes."                                   # edge case: bare yes
            R.append({"Question": f"{prefix} Does {d} affect {o} in {p}? #{i}",
                      "Knowledge": np.array([f"Background on {d} and {o}.", f"Study of {p}."]),
                      "Ground Truth": gt, "Hallucinated Answer": hl,
                      "Difficulty Level": ["easy", "medium", "hard"][i % 3],
                      "Category of Hallucination": "Misinterpretation"})
        return pd.DataFrame(R)
    return rows(150, "A"), rows(70, "L")

def fake_halueval():
    rng = np.random.default_rng(1)
    R = []
    for i in range(80):
        R.append(dict(knowledge=f"Fact {i} about city {i}.", question=f"Which city is #{i}?",
                      right_answer=f"City {i}", hallucinated_answer=f"The capital is clearly city {i + 1} in the north"))
    return pd.DataFrame(R)

def run(out_dir, fresh=True, **over):
    if fresh and os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    cfg = dict(cp.CFG)
    cfg.update(SMOKE_TEST=False, OUT_DIR=out_dir, SAMPLES_PER_TIER=40, N_EVAL_PAIRS=60, N_CF_PAIRS=50,
               N_LLM_PAIRS=30, N_PLANT_TRAIN_PAIRS=80, N_HALUEVAL_PAIRS=60, N_STEER_Q=6, STEER_COEFFS=[0, -8, 8],
               N_BOOT=60, N_PERM=300, N_NULL=25, ABLATION_KS=[5, 10, 20, 50], RUN_NEURONPEDIA=False)
    cfg.update(over)
    art, lab = fake_medhallu()
    loaders = dict(medhallu=lambda: (art, lab), halueval=fake_halueval, medfabric=cp.load_medfabric)
    be = MockBackend([cfg["MAIN_LAYER"]] + cfg["EXTRA_LAYERS"])
    t = time.time()
    R = cp.main(cfg, backend=be, loaders=loaders)
    return R, be, time.time() - t

if __name__ == "__main__":
    out = _os.path.join(TMP, "test_out")
    R, be, dt = run(out)
    print(f"\nRUN 1 OK in {dt:.1f}s, extract calls={be.calls}")
    R2, be2, dt2 = run(out, fresh=False)
    print(f"RUN 2 (resume) OK in {dt2:.1f}s, extract calls={be2.calls}")
