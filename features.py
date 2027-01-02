"""Feature recipes. Every reducer is fit on the training rows of the fold only.

baseline : tabular columns only (text/image columns dropped)
pca30    : tabular + 30 PCA components per rich column (MulTaBench default: standardize, then PCA)
pls8     : tabular + 8 PLS components per rich column (standardize, then PLS on the training target)
pca8     : tabular + the first 8 components of the same 30-component PCA fit (ablation: same feature count
           as pls8, no target). sklearn's default randomized SVD gives slightly different leading components
           when asked for 8 instead of 30, so pca8 reuses the pca30 fit and keeps its first 8 columns.
pca30+oof : tabular + the same 30 PCA components per rich column + supervised out-of-fold features per rich
           column from a linear model on the full 384-d embedding. Logistic regression for classification
           (class probabilities, last class dropped because the probabilities sum to 1), ridge regression
           otherwise (one prediction). Training rows get predictions from inner 5-fold cross-validation on the
           training rows; test rows get predictions from the model fit on all training rows. No test labels.
"""
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
PCA_COMPONENTS = 30
PLS_COMPONENTS = 8
PCA8_COMPONENTS = 8
OOF_FOLDS = 5
SETUPS = ["baseline", "pca30", "pls8", "pca8", "pca30+oof"]


def _target_matrix(d: dict) -> np.ndarray:
    if d["task"] == "regression":
        return d["ytr"].reshape(-1, 1)
    return OneHotEncoder(sparse_output=False).fit_transform(d["ytr"].reshape(-1, 1))


def _linear(task: str):
    if task == "classification":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0, solver="newton-cg", tol=1e-8))
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def _predict(model, task: str, E: np.ndarray) -> np.ndarray:
    if task == "classification":
        return model.predict_proba(E)[:, :-1]  # drop the last class, probabilities sum to 1
    return model.predict(E).reshape(-1, 1)


def oof_features(d: dict, c: str):
    """Supervised linear features for rich column c, out of fold on the training rows."""
    Etr, Ete, y = d["Etr"][c], d["Ete"][c], d["ytr"]
    if d["task"] == "classification":
        splitter = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=SEED)
    else:
        splitter = KFold(n_splits=OOF_FOLDS, shuffle=True, random_state=SEED)
    Ftr = None
    for inner_tr, inner_va in splitter.split(Etr, y):
        m = _linear(d["task"]).fit(Etr[inner_tr], y[inner_tr])
        p = _predict(m, d["task"], Etr[inner_va])
        if Ftr is None:
            Ftr = np.zeros((len(Etr), p.shape[1]))
        Ftr[inner_va] = p
    full = _linear(d["task"]).fit(Etr, y)
    return Ftr, _predict(full, d["task"], Ete)


def build(d: dict, setup: str):
    Xtr, Xte = d["Xtr"].copy(), d["Xte"].copy()
    if setup == "baseline":
        return Xtr, Xte
    Y = _target_matrix(d)
    for c in d["rich"]:
        Etr, Ete = d["Etr"][c], d["Ete"][c]
        scaler = StandardScaler().fit(Etr)
        Ztr, Zte = scaler.transform(Etr), scaler.transform(Ete)
        if setup in ("pca30", "pca8", "pca30+oof"):
            red = PCA(n_components=PCA_COMPONENTS, random_state=SEED).fit(Ztr)
            tag = "pca8" if setup == "pca8" else "pca"
            keep = PCA8_COMPONENTS if setup == "pca8" else PCA_COMPONENTS
            Rtr, Rte = red.transform(Ztr)[:, :keep], red.transform(Zte)[:, :keep]
        elif setup == "pls8":
            k = min(PLS_COMPONENTS, Ztr.shape[1], len(Ztr) - 1)
            red = PLSRegression(n_components=k, scale=False).fit(Ztr, Y)
            tag = "pls"
            Rtr, Rte = red.transform(Ztr), red.transform(Zte)
        else:
            raise ValueError(setup)
        cols = [f"{c}_{tag}_{i}" for i in range(Rtr.shape[1])]
        if setup == "pca30+oof":
            Ftr, Fte = oof_features(d, c)
            kind = "prob" if d["task"] == "classification" else "pred"
            cols += [f"{c}_oof_{kind}_{i}" for i in range(Ftr.shape[1])]
            Rtr, Rte = np.hstack([Rtr, Ftr]), np.hstack([Rte, Fte])
        Xtr = pd.concat([Xtr, pd.DataFrame(Rtr, index=Xtr.index, columns=cols)], axis=1)
        Xte = pd.concat([Xte, pd.DataFrame(Rte, index=Xte.index, columns=cols)], axis=1)
    return Xtr, Xte
