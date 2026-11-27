import os as _os, sys as _sys, tempfile as _tf
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
TMP = _tf.mkdtemp(prefix="cause_test_")
import os, sys, shutil, json
import cause_pipeline as cp, test_harness as th
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or (c or sys.exit(1))
prev, new = _os.path.join(TMP, "t_prev"), _os.path.join(TMP, "t_new")
for d in (prev, new): shutil.rmtree(d, ignore_errors=True)
# 1) "previous Kaggle run": add-on OFF
R1, be1, _ = th.run(prev, RUN_ADDON=False)
ok("addon" not in R1, "previous run has no add-on")
# 2) simulate Kaggle input mount several levels deep, then a NEW output dir that restores from it
fake_input = _os.path.join(TMP, "fake_kaggle_input/notebooks/user/cause-run/cause_outputs")
shutil.rmtree(_os.path.join(TMP, "fake_kaggle_input"), ignore_errors=True)
shutil.copytree(os.path.join(prev, "ckpt"), os.path.join(fake_input, "ckpt"))
orig_walk = os.walk
cp.os.walk = lambda top, *a, **k: orig_walk(top.replace("/kaggle/input", _os.path.join(TMP, "fake_kaggle_input")), *a, **k)
# restore_previous_outputs uses basename/count on the walked root -> patch prefix count via wrapper
os.makedirs(new, exist_ok=True)
cp.restore_previous_outputs(new)
cp.os.walk = orig_walk
ok(len(os.listdir(os.path.join(new, "ckpt"))) == len(os.listdir(os.path.join(prev, "ckpt"))), "checkpoints restored from deep input mount")
R2, be2, dt = th.run(new, fresh=False, RUN_ADDON=True)
print("extract calls in add-on run:", be2.calls, " generation calls:", getattr(be2, "gen_calls", 0))
ad = R2["addon"]; print(json.dumps(cp.to_jsonable({k: {kk: vv for kk, vv in v.items() if kk != "sets"} for k, v in ad.items()}), indent=0)[:1500])
ok(be2.calls < 200, f"only new parts extracted ({be2.calls} calls vs {be1.calls} in full run)")
ok("probe_auroc" in ad["fact_swap"], "fact swap evaluated")
ok("sets" in ad["voice_swap"] and "ci" in ad["voice_swap"]["sets"]["voice_swapped"], "voice swap evaluated")
ok(any("entity" in r for r in R2["verdicts"]["halluc"]["reasons"]) or R2["verdicts"]["halluc"]["verdict"] in
   ("CONFOUNDED", "CONCEPT-SUPPORTED", "INCONCLUSIVE"), "verdict computed with extra fact test")
rep = open(os.path.join(new, "results", "REPORT.md")).read()
ok("## 5b. Add-on" in rep, "report has add-on section")
ok(os.path.exists(os.path.join(new, "figures", "fig_truth_blindness.pdf")), "truth-blindness figure written")
print(rep[rep.index("## 5b"):rep.index("## 6.")])
# 3) rerun again: add-on fully cached
R3, be3, _ = th.run(new, fresh=False, RUN_ADDON=True)
ok(be3.calls == 0 and getattr(be3, "gen_calls", 0) == 0, f"third run fully cached (extract {be3.calls}, gen {getattr(be3,'gen_calls',0)})")
print("ALL ADDON TESTS PASSED")
