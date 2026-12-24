"""Run hosted TabPFN-4 on 3 MulTaBench datasets x 6 splits x 3 setups.

Every prediction is cached in results/preds/, so a rerun only calls the API for missing runs.
Usage: python run_experiments.py [--dry-run]
"""
import argparse, json, os, re, sys, time
import numpy as np
import pandas as pd
import tabpfn_client
from tabpfn_client import TabPFNClassifier, TabPFNRegressor

import data, features
from multabench.benchmark.metrics import score

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PREDS = os.path.join(RES, "preds")
RUNS = os.path.join(RES, "runs.jsonl")
USAGE = os.path.join(RES, "usage_log.jsonl")
os.makedirs(PREDS, exist_ok=True)
os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"  # as MulTaBench runs TabPFN-4
SEED = 0
LIMIT = 20_000_000


def usage_used() -> int:
    u = tabpfn_client.get_api_usage()
    m = re.search(r"used ([\d,]+) of", str(u))
    return int(m.group(1).replace(",", ""))


def log_usage(event: str, used: int, **kw):
    with open(USAGE, "a") as f:
        f.write(json.dumps(dict(event=event, used=used, remaining=LIMIT - used,
                                at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw)) + "\n")


def done_keys():
    keys = set()
    if os.path.exists(RUNS):
        for line in open(RUNS):
            r = json.loads(line)
            keys.add((r["dataset"], r["fold"], r["setup"]))
    return keys


def make_model(task, cat_idx):
    cls = TabPFNClassifier if task == "classification" else TabPFNRegressor
    return cls.create_default_for_version("v4", random_state=SEED,
                                          categorical_features_indices=cat_idx or None,
                                          ignore_pretraining_limits=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
    used0 = usage_used()
    log_usage("start", used0)
    print(f"credits used {used0:,} of {LIMIT:,}; remaining {LIMIT - used0:,}", flush=True)
    done = done_keys()
    todo = [(n, f, s) for n in data.DATASETS for f in range(data.N_SPLITS) for s in features.SETUPS
            if (n, f, s) not in done]
    print(f"{len(todo)} runs to do", flush=True)
    if args.dry_run:
        return
    cache = {}
    for n, f, s in todo:
        if (n, f) not in cache:
            cache = {(n, f): data.load(n, f)}
        d = cache[(n, f)]
        Xtr, Xte = features.build(d, s)
        cat_idx = [i for i, c in enumerate(Xtr.columns) if c in d["cat"]]
        model = make_model(d["task"], cat_idx)
        t0 = time.time()
        model.fit(Xtr, d["ytr"])
        if d["task"] == "classification":
            pred = model.predict_proba(Xte)
            assert list(model.classes_) == list(range(len(d["classes"]))), model.classes_
        else:
            pred = model.predict(Xte)
        dt = time.time() - t0
        sc = score(d["task_type"], d["yte"], pred)
        np.savez_compressed(os.path.join(PREDS, f"{n}_fold{f}_{s}.npz"), pred=pred, yte=d["yte"])
        rec = dict(dataset=n, fold=f, setup=s, task=d["task"], metric=sc.metric, error=sc.test_error,
                   n_train=len(Xtr), n_test=len(Xte), n_features=Xtr.shape[1], seconds=round(dt, 1),
                   finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        with open(RUNS, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
    time.sleep(10)
    used1 = usage_used()
    log_usage("end", used1, runs_done=len(todo))
    print(f"credits used {used1:,}; remaining {LIMIT - used1:,}; delta {used1 - used0:,}", flush=True)


if __name__ == "__main__":
    main()
