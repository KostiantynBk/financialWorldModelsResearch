"""Evaluator-style self-check: load every capsule via its manifest entry in an isolated interpreter
and reproduce replay_examples.npz exactly. Usage: python -I -B check_capsules.py <capsules_dir>"""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

root = sys.argv[1]
ex = np.load(os.path.join(root, "replay_examples.npz"))
worst = 0.0
for pid in ("R17", "R29", "R53", "I17", "I29", "I53", "U17", "U29", "U53", "D"):
    d = os.path.join(root, pid)
    man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    for fn, h in man["files"].items():
        assert hashlib.sha256(open(os.path.join(d, fn), "rb").read()).hexdigest() == h, (pid, fn)
    modfile, fn = man["entry"].split(":")
    spec = importlib.util.spec_from_file_location(f"cap_{pid}", os.path.join(d, modfile))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    obj = getattr(mod, fn)(d)
    for i in range(len(ex["decisions"])):
        out = obj.act({"open_win": ex["open_win"][i], "close_win": ex["close_win"][i], "cash": ex["cash"],
                       "stock_value_prevclose": ex["stock_value_prevclose"], "shares": ex["shares"][i],
                       "nav_prevclose": ex["nav_prevclose"]})
        for key in ("keep", "w_cash", "w", "raw"):
            worst = max(worst, float(np.abs(out[key] - ex[f"{key}_{pid}"][i]).max()))
        assert np.all(np.abs(out["w_cash"] + out["w"].sum(-1) - 1) <= 1e-9) and np.all(out["w"] >= 0)
        assert np.all((out["keep"] >= 0) & (out["keep"] <= 1))
print("torch imported:", "torch" in sys.modules, "| max abs diff vs stored:", worst)
