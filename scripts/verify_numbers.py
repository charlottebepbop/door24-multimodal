"""Recompute every score from the saved predictions and check the numbers quoted in README.md.

Offline, no API calls, no downloads. The task type of each dataset is read from results/runs.jsonl.
Checks the saved runs against runs.jsonl, then checks each README line that quotes a result against
the recomputed value. Exits with status 1 if any quoted number is missing or does not match.

Usage: python scripts/verify_numbers.py [path/to/README.md]
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
README = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "README.md")
SETUPS = ["baseline", "pca30", "pca8", "pls8", "pca30+oof"]
OOF = "pca30+oof"
NAMES = {"product_sentiment": "Product Sentiment", "book_price": "Book Price", "cbis_ddsm": "CBIS-DDSM"}
METRIC = {"product_sentiment": "log loss", "book_price": "RMSE", "cbis_ddsm": "log loss"}
ORDER = ["product_sentiment", "book_price", "cbis_ddsm"]

problems = []


def error(task: str, yte: np.ndarray, pred: np.ndarray) -> float:
    """Same definitions as multabench.score for the two task types used here."""
    if task == "classification":
        return float(log_loss(yte.astype(np.int32), pred, labels=np.arange(pred.shape[1], dtype=np.int32)))
    if task == "regression":
        return float(np.sqrt(((yte - pred.ravel()) ** 2).mean()))
    raise ValueError(f"unknown task {task!r}")


runs = pd.read_json(os.path.join(RES, "runs.jsonl"), lines=True)
if len(runs) != 90 or runs.duplicated(["dataset", "fold", "setup"]).any():
    problems.append(f"runs.jsonl should hold 90 unique runs, found {len(runs)}")

rows = []
worst = 0.0
for _, r in runs.iterrows():
    z = np.load(os.path.join(RES, "preds", f"{r.dataset}_fold{r.fold}_{r.setup}.npz"))
    e = error(r.task, z["yte"], z["pred"])
    worst = max(worst, abs(e - r.error))
    rows.append(dict(dataset=r.dataset, fold=int(r.fold), setup=r.setup, error=e, n_features=int(r.n_features)))
print(f"{len(runs)} saved runs rescored; max difference {worst:.2e}")
if worst >= 1e-12:
    problems.append(f"saved predictions do not match runs.jsonl (max difference {worst:.2e})")

fs = pd.DataFrame(rows)
piv = {n: fs[fs.dataset == n].pivot(index="fold", columns="setup", values="error") for n in ORDER}
mean = {n: {s: piv[n][s].mean() for s in SETUPS} for n in ORDER}
sd = {n: {s: piv[n][s].std(ddof=1) for s in SETUPS} for n in ORDER}
nfeat = {(r.dataset, r.setup): r.n_features for r in fs.itertuples()}


def rel(n, a, b):
    return 100 * (mean[n][a] - mean[n][b]) / mean[n][b]


def retain(n, s):
    return 100 * (mean[n]["baseline"] - mean[n][s]) / (mean[n]["baseline"] - mean[n]["pca30"])


readme = open(README, encoding="utf-8").read()
lines = readme.splitlines()
checked = 0


def check_line(label, prefix, pattern, expected, contains=None, section=None):
    """Find the single README line starting with prefix, match pattern, compare captured groups."""
    global checked
    pool = lines
    if section is not None:
        i = lines.index(section)
        j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("## ")), len(lines))
        pool = lines[i:j]
    hits = [ln for ln in pool if ln.startswith(prefix) and (contains is None or contains in ln)]
    if len(hits) != 1:
        problems.append(f"{label}: expected one line starting {prefix!r}, found {len(hits)}")
        return
    m = re.search(pattern, hits[0])
    if not m:
        problems.append(f"{label}: line does not match the expected layout: {hits[0]}")
        return
    for got, exp in zip(m.groups(), expected):
        checked += 1
        if got != exp:
            problems.append(f"{label}: README says {got}, recomputed {exp}")


def check_sentence(label, pattern, expected):
    """Match a sentence anywhere in the README and compare captured groups."""
    global checked
    ms = re.findall(pattern, readme)
    if len(ms) != 1:
        problems.append(f"{label}: expected one match for the sentence, found {len(ms)}")
        return
    got = ms[0] if isinstance(ms[0], tuple) else (ms[0],)
    for g, exp in zip(got, expected):
        checked += 1
        if g != exp:
            problems.append(f"{label}: README says {g}, recomputed {exp}")


num = r"(\d+\.\d+)"
pct = r"([+-]?\d+\.\d+%)"
upct = r"(\d+\.\d+%)"

# Intro paragraph: retained shares and feature reduction
check_sentence(
    "retained share, PLS-8",
    r"PLS-8 keeps " + upct + r" of the PCA-30 improvement on Product Sentiment, " + upct + r" on Book Price and " + upct + r" on CBIS-DDSM",
    [f"{retain(n, 'pls8'):.1f}%" for n in ORDER],
)
check_sentence(
    "retained share, PCA-8",
    r"PCA-8 keeps " + upct + r", " + upct + r" and " + upct + r" on the same measure",
    [f"{retain(n, 'pca8'):.1f}%" for n in ORDER],
)
emb = {n: nfeat[(n, "pca30")] - nfeat[(n, "baseline")] for n in ORDER}
emb8 = {n: nfeat[(n, "pca8")] - nfeat[(n, "baseline")] for n in ORDER}
ratios = {round(1 - emb8[n] / emb[n], 6) for n in ORDER}
if len(ratios) != 1:
    problems.append(f"feature reduction differs by dataset: {ratios}")
check_sentence("feature reduction", r"which is " + upct + r" fewer", [f"{100 * ratios.pop():.1f}%"] if len(ratios) == 1 else ["?"])

# Headline results list
for n in ORDER:
    check_line(
        f"headline {n}",
        f"- {NAMES[n]}, {METRIC[n]}: ",
        r": " + num + r" dropped, " + num + r" with PCA-30, " + num + r" with PCA-8, " + num + r" with PLS-8, \*\*" + num + r" with PCA-30 \+ OOF\*\*\.",
        [f"{mean[n][s]:.4f}" for s in SETUPS],
    )

beat = {s: sum(int((piv[n][s] < piv[n]["baseline"]).sum()) for n in ORDER) for s in SETUPS[1:]}
wins_oof = {n: int((piv[n][OOF] < piv[n]["pca30"]).sum()) for n in ORDER}
check_sentence(
    "PCA-30 + OOF vs PCA-30 wins per dataset",
    r"PCA-30 \+ OOF beats PCA-30 on (\d+) of 6 splits on Product Sentiment, (\d+) of 6 on Book Price and (\d+) of 6 on CBIS-DDSM, (\d+) of 18 in total",
    [str(wins_oof[n]) for n in ORDER] + [str(sum(wins_oof.values()))],
)
if len(set(beat.values())) == 1:
    check_sentence("beats drop, all setups", r"each beat dropping the columns on (\d+) of 18 paired splits", [str(beat["pca30"])])
else:
    problems.append(f"setups beat drop on different counts: {beat}")
wins30 = sum(int((piv[n]["pls8"] < piv[n]["pca30"]).sum()) for n in ORDER)
wins8 = sum(int((piv[n]["pls8"] < piv[n]["pca8"]).sum()) for n in ORDER)
check_sentence("PLS-8 vs PCA-30 wins", r"PLS-8 beat PCA-30 on (\d+) of 18 splits", [str(wins30)])
check_sentence("PLS-8 vs PCA-8 wins", r"PLS-8 beat PCA-8, at the same feature count, on (\d+) of 18 splits", [str(wins8)])

# Results table with SD
for n in ORDER:
    exp = []
    for s in SETUPS:
        exp += [f"{mean[n][s]:.4f}", f"{sd[n][s]:.4f}"]
    check_line(
        f"results table {n}",
        f"| {NAMES[n]} | {METRIC[n]} | ",
        r"\| " + r" \| ".join([num + r" \+/- " + num] * 4 + [r"\*\*" + num + r"\*\* \+/- " + num]) + r" \|$",
        exp,
        contains="+/-",
    )

# Relative change table
for n in ORDER:
    check_line(
        f"change table {n}",
        f"| {NAMES[n]} | {nfeat[(n, 'baseline')]} / ",
        r"\| (\d+ / \d+ / \d+ / \d+) \| " + pct + r" \| " + pct + r" \| " + pct + r" \| (\d)/6 splits \|$",
        [
            " / ".join(str(nfeat[(n, s)]) for s in SETUPS[:4]),
            f"{rel(n, 'pca30', 'baseline'):+.1f}%",
            f"{rel(n, 'pls8', 'baseline'):+.1f}%",
            f"{rel(n, 'pls8', 'pca8'):+.1f}%",
            str(int((piv[n]["pls8"] < piv[n]["pca8"]).sum())),
        ],
    )
check_sentence(
    "PCA-8 vs drop",
    r"PCA-8 vs drop: " + pct + r" on Product Sentiment, " + pct + r" on Book Price, " + pct + r" on CBIS-DDSM",
    [f"{rel(n, 'pca8', 'baseline'):+.1f}%" for n in ORDER],
)
check_sentence(
    "PLS-8 vs PCA-30",
    r"PLS-8 vs PCA-30: " + pct + r", " + pct + r", " + pct,
    [f"{rel(n, 'pls8', 'pca30'):+.1f}%" for n in ORDER],
)

# Add-on table
for n in ORDER:
    d = piv[n][OOF] - piv[n]["pca30"]
    check_line(
        f"add-on table {n}",
        f"| {NAMES[n]} | {nfeat[(n, 'pca30')]} / {nfeat[(n, OOF)]} | ",
        r"\| (\d+ / \d+) \| " + pct + r" \| ([+-]?\d+\.\d+) \+/- (\d+\.\d+) \| (\d)/6 splits \|$",
        [
            f"{nfeat[(n, 'pca30')]} / {nfeat[(n, OOF)]}",
            f"{rel(n, OOF, 'pca30'):+.1f}%",
            f"{d.mean():+.4f}",
            f"{d.std(ddof=1):.4f}",
            str(int((d < 0).sum())),
        ],
        section="## Add-on: PCA-30 plus supervised out-of-fold features",
    )
check_sentence(
    "add-on headline margins",
    r"lowers the mean error slightly on all three datasets, by " + upct + r" to " + upct + r", and wins (\d+) of 18 splits",
    [f"{min(abs(rel(n, OOF, 'pca30')) for n in ORDER):.1f}%", f"{max(abs(rel(n, OOF, 'pca30')) for n in ORDER):.1f}%",
     str(sum(wins_oof.values()))],
)

# Published results
import multabench as mb  # noqa: E402

pub = mb.load_published_results()
pub.columns = [str(c) for c in pub.columns]
ids = {"product_sentiment": "MUL_TEXT_PRODUCT_SENTIMENT", "book_price": "REG_TEXT_BOOK_PRICE", "cbis_ddsm": "MUL_IMAGE_CBIS_DDSM"}
pubmean, lighttar_better, worst_rel = {}, 0, 0.0
lighttar_vs_oof, oof_lower_than_lt = {}, 0
lighttar_losses = []
for n in ORDER:
    pubmean[n] = {}
    for e in ["TabPFN-4 (Frozen-S)", "TabPFN-4 (LightTAR)"]:
        t = pub[(pub.entry == e) & (pub.dataset == ids[n])].sort_values("fold")
        pubmean[n][e] = t.test_error.mean()
        if e == "TabPFN-4 (Frozen-S)":
            worst_rel = max(worst_rel, abs(100 * (mean[n]["pca30"] - t.test_error.mean()) / t.test_error.mean()))
        else:
            ours = piv[n]["pca30"]
            for f, v in zip(t.fold.astype(int), t.test_error):
                if v < ours.loc[f]:
                    lighttar_better += 1
                else:
                    lighttar_losses.append(f"{NAMES[n]} fold {f}")
            oof = piv[n][OOF]
            lighttar_vs_oof[n] = int(sum(v < oof.loc[f] for f, v in zip(t.fold.astype(int), t.test_error)))
            oof_lower_than_lt += int(sum(oof.loc[f] < v for f, v in zip(t.fold.astype(int), t.test_error)))
    check_line(
        f"published table {n}",
        f"| {NAMES[n]} | {METRIC[n]} | ",
        r"^\| [^|]+ \| [^|]+ \| " + num + r" \| " + num + r" \| " + num + r" \| " + num + r" \|$",
        [f"{mean[n]['pca30']:.4f}", f"{mean[n][OOF]:.4f}", f"{pubmean[n]['TabPFN-4 (Frozen-S)']:.4f}", f"{pubmean[n]['TabPFN-4 (LightTAR)']:.4f}"],
        section="## Published MulTaBench results",
    )
check_sentence("Frozen-S agreement", r"matches the published Frozen-S means within " + upct, ["0.5%" if worst_rel < 0.5 else f"{worst_rel:.3f}%"])
lt_counts = re.findall(r"LightTAR has a lower error than our PCA-30 on (\d+) of 18 splits", readme)
checked += len(lt_counts)
if not lt_counts:
    problems.append("LightTAR split count: sentence not found")
for c in lt_counts:
    if c != str(lighttar_better):
        problems.append(f"LightTAR split count: README says {c}, recomputed {lighttar_better}")
if len(lighttar_losses) == 1:
    check_sentence("LightTAR exception", r"The one exception is ([^.]+)\.", [lighttar_losses[0]])
else:
    problems.append(f"LightTAR is not lower on {lighttar_losses}")

lt_oof_total = sum(lighttar_vs_oof.values())
if lt_oof_total == 18:
    check_sentence("LightTAR vs PCA-30 + OOF splits", r"Published TabPFN-4 LightTAR also has a lower error than our PCA-30 \+ OOF on (\d+) of 18 splits", ["18"])
else:
    problems.append(f"LightTAR vs PCA-30 + OOF: LightTAR lower on {lt_oof_total} of 18, PCA-30 + OOF lower on {oof_lower_than_lt}; README sentence assumes 18")
check_sentence(
    "PCA-30 + OOF vs LightTAR relative",
    r"PCA-30 \+ OOF is " + upct + r" above published LightTAR on Product Sentiment, " + upct + r" on Book Price and " + upct + r" on CBIS-DDSM",
    [f"{100 * (mean[n][OOF] - pubmean[n]['TabPFN-4 (LightTAR)']) / pubmean[n]['TabPFN-4 (LightTAR)']:.1f}%" for n in ORDER],
)

# Ablation
check_sentence(
    "ablation PLS-8 vs PCA-8",
    r"lower mean error than PCA-8 on all three datasets: " + pct + r" on Product Sentiment, " + pct + r" on Book Price, " + pct + r" on CBIS-DDSM\. It wins (\d+) of 18",
    [f"{rel(n, 'pls8', 'pca8'):+.1f}%" for n in ORDER] + [str(wins8)],
)
check_sentence(
    "ablation paired difference",
    r"difference is ([+-]?\d+\.\d+) \+/- (\d+\.\d+) \(SD\) on Product Sentiment, ([+-]?\d+\.\d+) \+/- (\d+\.\d+) on Book Price, and ([+-]?\d+\.\d+) \+/- (\d+\.\d+) on CBIS-DDSM",
    sum([[f"{(piv[n]['pls8'] - piv[n]['pca8']).mean():+.4f}", f"{(piv[n]['pls8'] - piv[n]['pca8']).std(ddof=1):.4f}"] for n in ORDER], []),
)
check_sentence(
    "ablation PCA-8 vs PCA-30",
    r"PCA-8 is worse than PCA-30 by " + upct + r" on Product Sentiment, " + upct + r" on Book Price and " + upct + r" on CBIS-DDSM",
    [f"{rel(n, 'pca8', 'pca30'):.1f}%" for n in ORDER],
)

# Linear probe table
dg = pd.read_csv(os.path.join(RES, "diagnostics.csv"))
probe = dg[dg.kind == "probe"].groupby(["dataset", "variant"]).value.mean().unstack()
for n in ORDER:
    check_line(
        f"probe table {n}",
        f"| {NAMES[n]} | ",
        r"^\| [^|]+ \| " + num + r" \| " + num + r" \| " + num + r" \|$",
        [f"{probe.loc[n, v]:.4f}" for v in ["pca30_per_column", "pca8_per_column", "pls8_per_column"]],
        section="## Why PLS-8 trails PCA-30",
    )

# Credits
usage = pd.read_json(os.path.join(RES, "usage_log.jsonl"), lines=True)
ends = usage[usage.event == "end"].reset_index(drop=True)
starts = usage[usage.event == "start"].drop_duplicates("used").reset_index(drop=True)
cred = []
for i, label in enumerate(["First run", "PCA-8 ablation", "PCA-30 + OOF add-on"]):
    u0, r0 = int(starts.used[i]), int(starts.remaining[i])
    u1, r1 = int(ends.used[i]), int(ends.remaining[i])
    calls = int(ends.runs_done[i])
    cred.append((calls, u1 - u0, (u1 - u0) / calls))
    fmt = lambda x: f"{x:,}"
    check_line(
        f"credits {label}",
        f"- {label} (",
        r"\((\d+) calls\): ([\d,]+) used before \(([\d,]+) left\), ([\d,]+) after \(([\d,]+) left\)\. ([\d,]+) credits\.",
        [str(calls), fmt(u0), fmt(r0), fmt(u1), fmt(r1), fmt(u1 - u0)],
    )
per_call = {c[2] for c in cred}
check_sentence("credits per call", r"Each call used ([\d,]+) credits\.", [f"{int(per_call.pop()):,}" if len(per_call) == 1 else "?"])

for n in ORDER:
    print(n, {s: round(mean[n][s], 4) for s in SETUPS},
          f"PLS-8 retains {retain(n, 'pls8'):.1f}%, PCA-8 retains {retain(n, 'pca8'):.1f}%")
print(f"pls8 beats pca30 on {wins30}/18 splits; pls8 beats pca8 on {wins8}/18 splits")
print(f"published LightTAR lower than our PCA-30 on {lighttar_better}/18 splits; other splits: {lighttar_losses or 'none'}")
print(f"published LightTAR lower than our PCA-30 + OOF on {lt_oof_total}/18 splits; PCA-30 + OOF lower on {oof_lower_than_lt}/18")
print("pca30+oof beats pca30:", {n: wins_oof[n] for n in ORDER}, "total", sum(wins_oof.values()))
for n in ORDER:
    print(n, "pca30+oof", round(mean[n][OOF], 4), f"vs pca30 {rel(n, OOF, 'pca30'):+.2f}%",
          f"vs LightTAR {100 * (mean[n][OOF] - pubmean[n]['TabPFN-4 (LightTAR)']) / pubmean[n]['TabPFN-4 (LightTAR)']:+.2f}%")
print(f"largest relative gap between our PCA-30 and published Frozen-S: {worst_rel:.3f}%")
print(f"README numbers checked: {checked}")
if problems:
    print("FAILED:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print("OK: every checked README number matches the recomputed value")
