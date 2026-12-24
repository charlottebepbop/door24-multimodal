"""Load MulTaBench splits, cached embeddings and column types for Door 24."""
import numpy as np
import pandas as pd
import multabench as mb
from multabench.baselines.preprocessing.feature_types import detect_feature_types
from sklearn.preprocessing import LabelEncoder

DATASETS = {
    "product_sentiment": dict(id="MUL_TEXT_PRODUCT_SENTIMENT", encoder="e5-small", modality="text"),
    "book_price": dict(id="REG_TEXT_BOOK_PRICE", encoder="e5-small", modality="text"),
    "cbis_ddsm": dict(id="MUL_IMAGE_CBIS_DDSM", encoder="dino-small", modality="image"),
}
N_SPLITS = mb.SPLITS  # 6 = 3 folds x 2 repeats


def load(name: str, fold: int) -> dict:
    spec = DATASETS[name]
    s = mb.load_split(spec["id"], fold=fold, with_image_files=False)
    e = mb.load_embeddings(spec["id"], fold=fold, encoder=spec["encoder"])
    ft = detect_feature_types(s.x_train, s.image_column)
    rich = [c for c in s.x_train.columns if c in ft.text_features or c in ft.image_features]
    tab = [c for c in s.x_train.columns if c not in rich]
    for c in rich:
        assert c in e.train and c in e.test, f"missing cached embedding for {c}"
        assert len(e.train[c]) == len(s.x_train) and len(e.test[c]) == len(s.x_test)
    task = "regression" if "REGRESSION" in str(s.task_type) else "classification"

    def tabular(x: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=x.index)
        for c in tab:
            if c in ft.categorical_features:
                out[c] = x[c].astype(object).where(x[c].notna(), np.nan)
            else:
                out[c] = x[c].astype(float)
        return out

    ytr, yte = s.y_train, s.y_test
    if task == "classification":
        le = LabelEncoder().fit(pd.concat([ytr, yte]).astype(str))
        ytr_enc, yte_enc = le.transform(ytr.astype(str)), le.transform(yte.astype(str))
        classes = list(le.classes_)
    else:
        ytr_enc, yte_enc, classes = ytr.to_numpy(float), yte.to_numpy(float), None
    return dict(
        name=name, fold=fold, task=task, task_type=s.task_type, rich=rich, tab=tab,
        cat=[c for c in tab if c in ft.categorical_features],
        Xtr=tabular(s.x_train), Xte=tabular(s.x_test),
        Etr={c: np.asarray(e.train[c], dtype=np.float64) for c in rich},
        Ete={c: np.asarray(e.test[c], dtype=np.float64) for c in rich},
        ytr=ytr_enc, yte=yte_enc, classes=classes,
    )


def mb_task(name: str):
    """The benchmark task enum, without loading a split."""
    return mb.load_split(DATASETS[name]["id"], fold=0, with_image_files=False).task_type
