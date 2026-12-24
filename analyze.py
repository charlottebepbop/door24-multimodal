"""Offline analysis from saved predictions and cached embeddings. No API calls, no credits.

Writes results/comparison.csv, results/comparison.md, results/fold_scores.csv,
results/diagnostics.csv and results/comparison.png.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import data, features

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ORDER = ["baseline", "pca30", "pca8", "pls8"]
LABEL = {"baseline": "Drop columns", "pca30": "PCA-30 per column", "pca8": "PCA-8 per column", "pls8": "PLS-8 per column"}
METRIC_LABEL = {"log_loss": "log loss", "root_mean_squared_error": "RMSE"}


def fold_scores() -> pd.DataFrame:
    runs = pd.read_json(os.path.join(RES, "runs.jsonl"), lines=True)
    assert not runs.duplicated(["dataset", "fold", "setup"]).any()
    from multabench.benchmark.metrics import score
    rows = []
    for _, r in runs.iterrows():
        z = np.load(os.path.join(RES, "preds", f"{r.dataset}_fold{r.fold}_{r.setup}.npz"))
        sc = score(data.mb_task(r.dataset), z["yte"], z["pred"])
        assert abs(sc.test_error - r.error) < 1e-12, (r.dataset, r.fold, r.setup)
        rows.append(dict(dataset=r.dataset, fold=int(r.fold), setup=r.setup, metric=r.metric,
                         error=sc.test_error, n_features=int(r.n_features)))
    return pd.DataFrame(rows)


def comparison(fs: pd.DataFrame):
    out = []
    for n in data.DATASETS:
        g = fs[fs.dataset == n]
        piv = g.pivot(index="fold", columns="setup", values="error")
        row = dict(dataset=n, metric=METRIC_LABEL[g.metric.iloc[0]])
        for s in ORDER:
            row[s] = piv[s].mean()
            row[s + "_sd"] = piv[s].std(ddof=1)
            row[s + "_features"] = int(g[g.setup == s].n_features.iloc[0])
        for s in ["pca30", "pca8", "pls8"]:
            row[s + "_minus_baseline"] = (piv[s] - piv.baseline).mean()
            row[s + "_beats_baseline_folds"] = int((piv[s] < piv.baseline).sum())
        row["pls8_minus_pca30"] = (piv.pls8 - piv.pca30).mean()
        row["pls8_beats_pca30_folds"] = int((piv.pls8 < piv.pca30).sum())
        row["pls8_minus_pca8"] = (piv.pls8 - piv.pca8).mean()
        row["pls8_minus_pca8_sd"] = (piv.pls8 - piv.pca8).std(ddof=1)
        row["pls8_beats_pca8_folds"] = int((piv.pls8 < piv.pca8).sum())
        row["pca8_minus_pca30"] = (piv.pca8 - piv.pca30).mean()
        out.append(row)
    return pd.DataFrame(out)


def probe_error(task, Ztr, ytr, Zte, yte, n_classes):
    """Linear probe on reduced features: log loss (classification) or RMSE (regression)."""
    if task == "regression":
        m = Ridge(alpha=1.0).fit(Ztr, ytr)
        return float(np.sqrt(mean_squared_error(yte, m.predict(Zte))))
    m = LogisticRegression(max_iter=5000, C=1.0).fit(Ztr, ytr)
    return float(log_loss(yte, m.predict_proba(Zte), labels=np.arange(n_classes)))


def diagnostics() -> pd.DataFrame:
    """Embedding-only probes and how much linear target signal sits in each part of the PCA spectrum.
    Reducers and probes are fit on training rows only."""
    rows = []
    for n in data.DATASETS:
        for f in range(data.N_SPLITS):
            d = data.load(n, f)
            Y = (d["ytr"].reshape(-1, 1) if d["task"] == "regression"
                 else OneHotEncoder(sparse_output=False).fit_transform(d["ytr"].reshape(-1, 1)))
            Ztr_all, Zte_all, P8tr, P8te, L8tr, L8te, P30tr, P30te = [], [], [], [], [], [], [], []
            sig_top8, sig_9_30, sig_rest = [], [], []
            for c in d["rich"]:
                sc = StandardScaler().fit(d["Etr"][c])
                Ztr, Zte = sc.transform(d["Etr"][c]), sc.transform(d["Ete"][c])
                pca = PCA(random_state=0).fit(Ztr)
                Str, Ste = pca.transform(Ztr), pca.transform(Zte)
                pls8 = PLSRegression(n_components=8, scale=False).fit(Ztr, Y)
                Ztr_all.append(Ztr); Zte_all.append(Zte)
                P30tr.append(Str[:, :30]); P30te.append(Ste[:, :30])
                P8tr.append(Str[:, :8]); P8te.append(Ste[:, :8])
                L8tr.append(pls8.transform(Ztr)); L8te.append(pls8.transform(Zte))
                if d["task"] == "regression":
                    sig = np.array([np.corrcoef(Str[:, i], d["ytr"])[0, 1] ** 2 for i in range(Str.shape[1])])
                else:
                    def eta2(x):
                        gm = x.mean(); tot = ((x - gm) ** 2).sum()
                        return sum((x[d["ytr"] == k].mean() - gm) ** 2 * (d["ytr"] == k).sum()
                                   for k in np.unique(d["ytr"])) / tot
                    sig = np.array([eta2(Str[:, i]) for i in range(Str.shape[1])])
                sig_top8.append(sig[:8].sum()); sig_9_30.append(sig[8:30].sum()); sig_rest.append(sig[30:].sum())
            cat = lambda xs: np.hstack(xs)
            nc = len(d["classes"]) if d["classes"] else 0
            base = dict(dataset=n, fold=f)
            probes = {
                "raw_384_per_column": (cat(Ztr_all), cat(Zte_all)),
                "pca30_per_column": (cat(P30tr), cat(P30te)),
                "pca8_per_column": (cat(P8tr), cat(P8te)),
                "pls8_per_column": (cat(L8tr), cat(L8te)),
            }
            for k, (a, b) in probes.items():
                rows.append(dict(**base, kind="probe", variant=k, value=probe_error(d["task"], a, d["ytr"], b, d["yte"], nc)))
            tot = sum(sig_top8) + sum(sig_9_30) + sum(sig_rest)
            rows.append(dict(**base, kind="signal_share", variant="pca_1_to_8", value=sum(sig_top8) / tot))
            rows.append(dict(**base, kind="signal_share", variant="pca_9_to_30", value=sum(sig_9_30) / tot))
            rows.append(dict(**base, kind="signal_share", variant="pca_31_plus", value=sum(sig_rest) / tot))
    return pd.DataFrame(rows)


def plot(fs: pd.DataFrame, path: str):
    names = list(data.DATASETS)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    colors = {"baseline": "#9ca3af", "pca30": "#2563eb", "pca8": "#93c5fd", "pls8": "#f59e0b"}
    display = {"product_sentiment": "Product Sentiment", "book_price": "Book Price", "cbis_ddsm": "CBIS-DDSM"}
    for ax, n in zip(axes, names):
        g = fs[fs.dataset == n]
        for i, s in enumerate(ORDER):
            v = g[g.setup == s].sort_values("fold").error.to_numpy()
            ax.bar(i, v.mean(), color=colors[s], width=0.65)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, color="black", s=18, zorder=3)
        ax.set_xticks(range(len(ORDER)), [LABEL[s].replace(" per column", "") for s in ORDER], fontsize=13)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_title(f"{display[n]}\n{METRIC_LABEL[g.metric.iloc[0]]} (lower is better)", fontsize=14)
        ax.set_ylim(0, g.error.max() * 1.15)
    fig.suptitle("Hosted TabPFN-4, mean of 6 MulTaBench splits, dots are single splits", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    fs = fold_scores()
    fs.sort_values(["dataset", "fold", "setup"]).to_csv(os.path.join(RES, "fold_scores.csv"), index=False)
    comp = comparison(fs)
    comp.to_csv(os.path.join(RES, "comparison.csv"), index=False)
    dg = diagnostics()
    dg.to_csv(os.path.join(RES, "diagnostics.csv"), index=False)
    plot(fs, os.path.join(RES, "comparison.png"))

    lines = ["| Dataset | Metric | Drop columns | PCA-30 per column | PCA-8 per column | PLS-8 per column |",
             "|---|---|---:|---:|---:|---:|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.dataset} | {r.metric} | " + " | ".join(
            f"{r[s]:.4f} +/- {r[s + '_sd']:.4f}" for s in ORDER) + " |")
    lines += ["", "| Dataset | Features: drop / PCA-30 / PCA-8 / PLS-8 | PCA-30 vs drop | PCA-8 vs drop | PLS-8 vs drop | PLS-8 vs PCA-30 | PLS-8 vs PCA-8 | PLS-8 beats PCA-8 (splits) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    pct = lambda new, ref: f"{100 * (new - ref) / ref:+.1f}%"
    for _, r in comp.iterrows():
        lines.append(f"| {r.dataset} | {r.baseline_features} / {r.pca30_features} / {r.pca8_features} / {r.pls8_features} | "
                     f"{pct(r.pca30, r.baseline)} | {pct(r.pca8, r.baseline)} | {pct(r.pls8, r.baseline)} | "
                     f"{pct(r.pls8, r.pca30)} | {pct(r.pls8, r.pca8)} | {r.pls8_beats_pca8_folds}/6 |")
    tot = {s: 0 for s in ["pca30", "pca8", "pls8"]}
    wins8 = 0
    for n in data.DATASETS:
        g = fs[fs.dataset == n].pivot(index="fold", columns="setup", values="error")
        for s in tot:
            tot[s] += int((g[s] < g.baseline).sum())
        wins8 += int((g.pls8 < g.pca8).sum())
    lines += ["", f"Splits beating drop columns (of 18): PCA-30 {tot['pca30']}, PCA-8 {tot['pca8']}, PLS-8 {tot['pls8']}. "
              f"PLS-8 beats PCA-8 on {wins8} of 18 paired splits."]
    piv = dg[dg.kind == "probe"].groupby(["dataset", "variant"]).value.mean().unstack()
    lines += ["", "Embedding-only linear probe (mean over 6 splits, lower is better):", "",
              "| Dataset | Raw 384 per column | PCA-30 | PCA-8 | PLS-8 |", "|---|---:|---:|---:|---:|"]
    for n in data.DATASETS:
        p = piv.loc[n]
        lines.append(f"| {n} | {p.raw_384_per_column:.4f} | {p.pca30_per_column:.4f} | {p.pca8_per_column:.4f} | {p.pls8_per_column:.4f} |")
    sh = dg[dg.kind == "signal_share"].groupby(["dataset", "variant"]).value.mean().unstack()
    lines += ["", "Share of linear target signal across PCA directions (training rows, mean over 6 splits):", "",
              "| Dataset | PCA 1-8 | PCA 9-30 | PCA 31+ |", "|---|---:|---:|---:|"]
    for n in data.DATASETS:
        s = sh.loc[n]
        lines.append(f"| {n} | {s.pca_1_to_8:.1%} | {s.pca_9_to_30:.1%} | {s.pca_31_plus:.1%} |")
    md = "\n".join(lines) + "\n"
    open(os.path.join(RES, "comparison.md"), "w").write(md)
    print(md)
    cols = ["metric"] + ORDER + ["pls8_minus_pca8", "pls8_minus_pca8_sd", "pls8_beats_pca8_folds", "pca8_beats_baseline_folds"]
    print(comp.set_index("dataset")[cols].round(4).T.to_string())
    for n in data.DATASETS:
        g = fs[fs.dataset == n].pivot(index="fold", columns="setup", values="error")
        print(n, "pls8 - pca8 per split:", np.round((g.pls8 - g.pca8).to_numpy(), 4))


if __name__ == "__main__":
    main()
