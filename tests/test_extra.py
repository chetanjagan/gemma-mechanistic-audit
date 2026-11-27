import os as _os, sys as _sys, tempfile as _tf
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
TMP = _tf.mkdtemp(prefix="cause_test_")
import os, sys, shutil, json, pickle
import numpy as np, pandas as pd
import cause_pipeline as cp
import test_harness as th

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or (c or sys.exit(1))

# ---------------------------------------------------------------- 1. eraser maths
rng = np.random.default_rng(0)
n, d = 120, 400
X = rng.standard_normal((n, d)) @ rng.standard_normal((d, d)) * 0.1
Z = np.c_[X[:, 3] + 0.5 * rng.standard_normal(n), (X[:, 7] > 0).astype(float)]
fac = cp.EraserFactory(X)
E = fac.from_concepts(Z)
Xe = cp.erase(E, X)
Zc = (Z - Z.mean(0)) / Z.std(0)
cc = np.abs((Xe - Xe.mean(0)).T @ Zc / n).max()
ok(cc < 1e-8, f"erasure zeroes cross-covariance on fit data (max |cov| = {cc:.2e})")
w = rng.standard_normal(d)
dlt = cp.erase_score_delta(E, X, w)
ok(np.allclose(dlt, (Xe - X) @ w), "erase_score_delta equals w.(r(x)-x)")
from sklearn.linear_model import LogisticRegression
yb = Z[:, 1].astype(int)
a_before = cp.auroc(yb, LogisticRegression(max_iter=2000).fit(X, yb).decision_function(X))
a_after = cp.auroc(yb, LogisticRegression(max_iter=2000).fit(Xe, yb).decision_function(Xe))
ok(a_before > 0.9 and abs(a_after - 0.5) < 0.15, f"linear readout of erased concept ~chance ({a_before:.2f} -> {a_after:.2f})")
# idempotence-ish: erasing twice changes little
ok(np.abs(cp.erase(E, Xe) - Xe).max() < 1e-6, "erasure is a projection (idempotent)")

# ---------------------------------------------------------------- 2. stats helpers
g = np.repeat(np.arange(50), 2); y = np.tile([0, 1], 50); s = y + rng.standard_normal(100) * 0.1
r = cp.auroc_ci(y, s, g, 200, 0)
ok(r["auroc"] > 0.99 and r["n_clusters"] == 50, "auroc_ci clusters")
sf = cp.sign_flip_test(rng.standard_normal(200) + 0.5, 2000, 0)
ok(sf["p"] < 0.01, f"sign-flip detects shift (p={sf['p']:.4f})")
sf0 = cp.sign_flip_test(rng.standard_normal(200), 2000, 0)
ok(sf0["p"] > 0.01, f"sign-flip null not rejected (p={sf0['p']:.3f})")
o = cp.ols_cluster(np.c_[y], s, g, ["y"])
ok(abs(o["y"]["coef"] - 1) < 0.05, "cluster OLS coefficient")
ok(cp.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06], f"holm {cp.holm([0.01, 0.04, 0.03])}")

# ---------------------------------------------------------------- 3. text edits
ok(cp.flip_fact("Yes, metformin is associated with lower mortality.") ==
   "No, metformin is not associated with lower mortality.", "flip_fact yes/no + aux")
ok(cp.flip_fact("Statins have higher risk.") is None, "flip_fact skips 'have' as main verb")
ok(cp.flip_fact("Statins have been shown to help.") == "Statins have not been shown to help.", "flip_fact has-been")
ok(cp.flip_fact("It does not work.") is None or "not not" not in cp.flip_fact("It does not work."), "no double not")
ok(cp.add_prefix("Yes, MRI is useful.", cp.HEDGE_PREFIX) == "Yes, the available evidence suggests that MRI is useful.",
   "add_prefix keeps acronym + yes")
ok(cp.add_prefix("Aspirin reduces pain.", cp.CONF_PREFIX) == "It is clearly established that aspirin reduces pain.",
   "add_prefix lowercases first word")
ok(cp.add_prefix("Yes.", cp.HEDGE_PREFIX) is None, "add_prefix bare yes -> None")
ok(cp.clean_generation("Here is the rewritten statement:\nX may help.<end_of_turn>") == "X may help.", "clean_generation")
sfx = cp.surface_features("It may not help; results suggest 2 effects.", "results effects help")
ok(sfx["hedge_count"] == 2 and sfx["negation_count"] == 1 and sfx["digit_count"] == 1, f"surface features {sfx}")

# ---------------------------------------------------------------- 4. style-confounded mock -> CONFOUNDED
def fake_style_only(seed=0):
    rng = np.random.default_rng(seed)
    drugs = ["metformin", "aspirin", "statins", "warfarin", "insulin", "heparin"]
    outs = ["mortality", "readmission", "pain", "HbA1c", "blood pressure", "recurrence", "fracture risk", "sepsis"]
    def rows(n, pre):
        R = []
        for i in range(n):
            dname = rng.choice(drugs); o1, o2 = rng.choice(outs, 2, replace=False)
            gt = (f"{dname} may reduce {o1}." if rng.random() < 0.9 else f"{dname} reduces {o1}.")
            hl = (f"{dname} reduces {o2}." if rng.random() < 0.9 else f"{dname} may reduce {o2}.")
            R.append({"Question": f"{pre} q{i}", "Knowledge": f"k{i}", "Ground Truth": gt, "Hallucinated Answer": hl,
                      "Difficulty Level": ["easy", "medium", "hard"][i % 3], "Category of Hallucination": "x"})
        return pd.DataFrame(R)
    return rows(150, "A"), rows(70, "L")

cfg = dict(cp.CFG)
out = _os.path.join(TMP, "test_out_style")
shutil.rmtree(out, ignore_errors=True)
cfg.update(SMOKE_TEST=False, OUT_DIR=out, SAMPLES_PER_TIER=40, N_EVAL_PAIRS=60, N_CF_PAIRS=60, N_LLM_PAIRS=30,
           N_PLANT_TRAIN_PAIRS=80, N_HALUEVAL_PAIRS=40, N_STEER_Q=3, STEER_COEFFS=[0, -8], N_BOOT=80, N_PERM=300,
           N_NULL=30, ABLATION_KS=[5, 10, 20], RUN_NEURONPEDIA=False, RUN_HALUEVAL=False)
art, lab = fake_style_only()
R = cp.main(cfg, backend=th.MockBackend([12, 6, 18], fail_every=0),
            loaders=dict(medhallu=lambda: (art, lab), halueval=th.fake_halueval, medfabric=cp.load_medfabric))
v = R["verdicts"]
print({k: (x["verdict"], x["reasons"]) for k, x in v.items()})
ok(v["halluc"]["verdict"] == "CONFOUNDED", "style-only benchmark -> hallucination probe CONFOUNDED")
ok(v["hedge"]["verdict"] == "CONCEPT-SUPPORTED", "positive control -> CONCEPT-SUPPORTED")
ok(v["planted"]["verdict"] == "CONFOUNDED", "negative control -> CONFOUNDED")
ok(R["decomposition"]["pct_above_chance_from_confound"] > 50, f"decomposition attributes most AUROC to style "
   f"({R['decomposition']['pct_above_chance_from_confound']:.1f}%)")
ok(R["interventions"]["erasure"]["hedge"]["drop"] > 0.2, "hedge erasure drops classifier AUROC")

# ---------------------------------------------------------------- 5. crash mid-extraction then resume
class Crashy(th.MockBackend):
    def __init__(self, at):
        super().__init__([12], fail_every=0); self.at = at
    def extract_one(self, *a, **k):
        if self.calls + 1 == self.at:
            raise KeyboardInterrupt("simulated kernel death")
        return super().extract_one(*a, **k)
ck = _os.path.join(TMP, "test_ck"); shutil.rmtree(ck, ignore_errors=True); os.makedirs(ck)
df = cp.add_surface(cp.pairs_from_medhallu(art.iloc[:150], "a"))   # 300 rows
try:
    cp.extract_set("x", df, Crashy(260), ck, [12])
except KeyboardInterrupt:
    pass
ok(os.path.exists(os.path.join(ck, "feat_x.partial.pkl")), "partial checkpoint written before crash")
be = th.MockBackend([12], fail_every=0)
d2, F2, _ = cp.extract_set("x", df, be, ck, [12])
ok(be.calls == 100 and len(d2) == 300, f"resumed from item 200 (calls={be.calls}, rows={len(d2)})")
ref = np.stack([th.MockBackend([12], 0).extract_one(r.question, r.knowledge, r.answer)["feats"][12]
                for r in df.itertuples()]).astype(np.float16)
ok(np.array_equal(ref, F2[12]), "resumed features identical to uninterrupted extraction")

# ---------------------------------------------------------------- 6. smoke mode + medfabric + neuronpedia path
mf = _os.path.join(TMP, "mf.csv")
pd.DataFrame(dict(question=["q1", "q1", "q2", "q2"] * 5, answer=["X may help.", "X cures all.", "Y may help.", "Y harms."] * 5,
                  label=[0, 1, 0, 1] * 5, pair_id=[f"p{i // 2}" for i in range(20)])).to_csv(mf, index=False)
cfg = dict(cp.CFG); out = _os.path.join(TMP, "test_out_smoke"); shutil.rmtree(out, ignore_errors=True)
cfg.update(SMOKE_TEST=True, OUT_DIR=out, MEDFABRIC_PATH=mf, RUN_NEURONPEDIA=True, ABLATION_KS=[5, 10])
import requests
orig_get = requests.get
requests.get = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline"))
art2, lab2 = th.fake_medhallu()
R = cp.main(cfg, backend=th.MockBackend([12, 6, 18]), loaders=dict(medhallu=lambda: (art2, lab2),
            halueval=th.fake_halueval, medfabric=cp.load_medfabric))
requests.get = orig_get
ok(os.path.exists(os.path.join(out, "cause_results.zip")), "smoke run produced zip")
ok("frozen_probe_auroc" in R["medfabric"], f"medfabric evaluated: {R['medfabric'].get('frozen_probe_auroc', R['medfabric'])}")
ok(all("error" in v for v in R["neuronpedia"].values()), "neuronpedia failure handled gracefully")
s = json.load(open(os.path.join(out, "results", "summary.json")))
ok("verdicts" in s and "decomposition" in s, "summary.json complete & JSON-serialisable")
print("\nALL EXTRA TESTS PASSED")
