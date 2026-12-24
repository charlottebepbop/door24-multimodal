"""Recompute every score from the saved predictions and compare with results/runs.jsonl.
Offline, no API calls. Also checks that the README quotes the comparison table values
and the derived percentages and paired differences."""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import data  # noqa: E402
from multabench.benchmark.metrics import score  # noqa: E402

RES = os.path.join(HERE, "results")
SETUPS = ["baseline", "pca30", "pca8", "pls8"]
runs = pd.read_json(os.path.join(RES, "runs.jsonl"), lines=True)
assert len(runs) == 72, len(runs)
assert not runs.duplicated(["dataset", "fold", "setup"]).any()
worst = 0.0
rescored = []
for _, r in runs.iterrows():
    z = np.load(os.path.join(RES, "preds", f"{r.dataset}_fold{r.fold}_{r.setup}.npz"))
    sc = score(data.mb_task(r.dataset), z["yte"], z["pred"])
    worst = max(worst, abs(sc.test_error - r.error))
    rescored.append(dict(dataset=r.dataset, fold=int(r.fold), setup=r.setup, error=sc.test_error))
print(f"{len(runs)} saved runs rescored; max difference {worst:.2e}")
assert worst < 1e-12

fs = pd.DataFrame(rescored)
readme = open(os.path.join(HERE, "README.md")).read()
missing = []
wins8, wins30, beat = 0, 0, {s: 0 for s in SETUPS[1:]}
for n in data.DATASETS:
    p = fs[fs.dataset == n].pivot(index="fold", columns="setup", values="error")
    for s in SETUPS:
        txt = f"{p[s].mean():.4f}"
        if txt not in readme:
            missing.append((n, s, txt))
    checks = {
        "pca30 vs drop": f"{100 * (p.pca30.mean() - p.baseline.mean()) / p.baseline.mean():+.1f}%",
        "pca8 vs drop": f"{100 * (p.pca8.mean() - p.baseline.mean()) / p.baseline.mean():+.1f}%",
        "pls8 vs drop": f"{100 * (p.pls8.mean() - p.baseline.mean()) / p.baseline.mean():+.1f}%",
        "pls8 vs pca8": f"{100 * (p.pls8.mean() - p.pca8.mean()) / p.pca8.mean():+.1f}%",
        "pca8 vs pca30": f"{100 * (p.pca8.mean() - p.pca30.mean()) / p.pca30.mean():.1f}%",
        "pls8 - pca8 mean": f"{(p.pls8 - p.pca8).mean():+.4f}".replace("+", "").replace("-", "-"),
    }
    for k, v in checks.items():
        if v.lstrip("-") not in readme:
            missing.append((n, k, v))
    for s in beat:
        beat[s] += int((p[s] < p.baseline).sum())
    wins8 += int((p.pls8 < p.pca8).sum())
    wins30 += int((p.pls8 < p.pca30).sum())
    print(n, {s: round(p[s].mean(), 4) for s in SETUPS}, checks)
for s, w in beat.items():
    print(f"{s} beats drop columns on {w}/18 splits")
print(f"pls8 beats pca30 on {wins30}/18 splits; pls8 beats pca8 on {wins8}/18 splits")
print("README values missing:", missing if missing else "none")
