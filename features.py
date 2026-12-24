"""Feature recipes. Every reducer is fit on the training rows of the fold only.

baseline : tabular columns only (text/image columns dropped)
pca30    : tabular + 30 PCA components per rich column (MulTaBench default: standardize, then PCA)
pls8     : tabular + 8 PLS components per rich column (standardize, then PLS on the training target)
pca8     : tabular + the first 8 components of the same 30-component PCA fit (ablation: same feature count
           as pls8, no target). sklearn's default randomized SVD gives slightly different leading components
           when asked for 8 instead of 30, so pca8 reuses the pca30 fit and keeps its first 8 columns.
"""
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
PCA_COMPONENTS = 30
PLS_COMPONENTS = 8
PCA8_COMPONENTS = 8
SETUPS = ["baseline", "pca30", "pls8", "pca8"]


def _target_matrix(d: dict) -> np.ndarray:
    if d["task"] == "regression":
        return d["ytr"].reshape(-1, 1)
    return OneHotEncoder(sparse_output=False).fit_transform(d["ytr"].reshape(-1, 1))


def build(d: dict, setup: str):
    Xtr, Xte = d["Xtr"].copy(), d["Xte"].copy()
    if setup == "baseline":
        return Xtr, Xte
    Y = _target_matrix(d)
    for c in d["rich"]:
        Etr, Ete = d["Etr"][c], d["Ete"][c]
        scaler = StandardScaler().fit(Etr)
        Ztr, Zte = scaler.transform(Etr), scaler.transform(Ete)
        if setup in ("pca30", "pca8"):
            red = PCA(n_components=PCA_COMPONENTS, random_state=SEED).fit(Ztr)
            tag = "pca" if setup == "pca30" else "pca8"
            keep = PCA_COMPONENTS if setup == "pca30" else PCA8_COMPONENTS
            Rtr, Rte = red.transform(Ztr)[:, :keep], red.transform(Zte)[:, :keep]
        elif setup == "pls8":
            k = min(PLS_COMPONENTS, Ztr.shape[1], len(Ztr) - 1)
            red = PLSRegression(n_components=k, scale=False).fit(Ztr, Y)
            tag = "pls"
            Rtr, Rte = red.transform(Ztr), red.transform(Zte)
        else:
            raise ValueError(setup)
        cols = [f"{c}_{tag}_{i}" for i in range(Rtr.shape[1])]
        Xtr = pd.concat([Xtr, pd.DataFrame(Rtr, index=Xtr.index, columns=cols)], axis=1)
        Xte = pd.concat([Xte, pd.DataFrame(Rte, index=Xte.index, columns=cols)], axis=1)
    return Xtr, Xte
