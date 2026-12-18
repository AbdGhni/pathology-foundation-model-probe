"""Linear probes on frozen embeddings: how many labelled patches does each
encoder need?

For each encoder and each label budget (patches per class), a logistic
regression is trained on a class-balanced random subset of the train pool,
its regularisation C is chosen on the validation subset, and it is evaluated
on the 2,000 test patches. Budgets below 300 per class are repeated with 10
random subsets. A paired bootstrap on the test patches compares the two
encoders at each budget (same subset seed for both).

Usage: python src/probe.py
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
E = ROOT / "results" / "embeddings"
OUT = ROOT / "results"
ENCODERS = ["phikon", "imagenet_vit_b16"]
BUDGETS = [5, 10, 25, 50, 100, 300]
N_REPEATS = 10
CS = list(np.logspace(-4, 2, 7))  # 1e-4 ... 100

y = {s: np.load(E / f"{s}_y.npy") for s in ["train", "val", "test"]}
X = {(enc, s): np.load(E / f"{s}_{enc}.npy") for enc in ENCODERS for s in ["train", "val", "test"]}


def subset(budget, seed):
    rng = np.random.RandomState(seed)
    return np.concatenate([rng.choice(np.where(y["train"] == c)[0], budget, replace=False) for c in range(9)])


def fit_eval(enc, idx):
    sc = StandardScaler().fit(X[(enc, "train")][idx])
    xtr, xva, xte = (sc.transform(X[(enc, s)][i]) for s, i in
                     [("train", idx), ("val", slice(None)), ("test", slice(None))])
    best = max(CS, key=lambda c: balanced_accuracy_score(
        y["val"], LogisticRegression(C=c, max_iter=3000).fit(xtr, y["train"][idx]).predict(xva)))
    clf = LogisticRegression(C=best, max_iter=3000).fit(xtr, y["train"][idx])
    return clf.predict(xte), best


rows, preds = [], {}
for b in BUDGETS:
    for r in range(N_REPEATS if b < 300 else 1):
        idx = subset(b, seed=r)
        for enc in ENCODERS:
            pred, c = fit_eval(enc, idx)
            preds[(enc, b, r)] = pred
            rows.append({"encoder": enc, "per_class": b, "n_labels": 9 * b, "repeat": r, "C": c,
                         "accuracy": accuracy_score(y["test"], pred),
                         "balanced_accuracy": balanced_accuracy_score(y["test"], pred),
                         "macro_f1": f1_score(y["test"], pred, average="macro")})
    print(b, flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / "probe_runs.csv", index=False)
summary = df.groupby(["encoder", "per_class", "n_labels"]).agg(
    bal_acc_mean=("balanced_accuracy", "mean"), bal_acc_sd=("balanced_accuracy", "std"),
    acc_mean=("accuracy", "mean"), macro_f1_mean=("macro_f1", "mean"), runs=("repeat", "count")).reset_index()
summary.to_csv(OUT / "probe_summary.csv", index=False)

# Paired differences per repeat (same training subset for both encoders)
w = df.pivot_table(index=["per_class", "repeat"], columns="encoder", values="balanced_accuracy").reset_index()
w["diff"] = w["phikon"] - w["imagenet_vit_b16"]
w.groupby("per_class")["diff"].agg(["mean", "min", "max", "count"]).reset_index().to_csv(
    OUT / "paired_differences_over_repeats.csv", index=False)
best_imnet = summary[(summary.encoder == "imagenet_vit_b16") & (summary.per_class == 300)].bal_acc_mean.item()
ph5 = df[(df.encoder == "phikon") & (df.per_class == 5)].balanced_accuracy
json.dump({"imagenet_300_per_class": best_imnet, "phikon_5_per_class_runs": ph5.round(4).tolist(),
           "phikon_5_runs_above_imagenet_300": int((ph5 > best_imnet).sum())},
          open(OUT / "headline_check.json", "w"), indent=2)

# Paired bootstrap of the balanced-accuracy difference (Phikon - ImageNet), first repeat of each budget
rng = np.random.RandomState(0)
yt = y["test"]
paired = []
for b in BUDGETS:
    pa, pb = preds[("phikon", b, 0)], preds[("imagenet_vit_b16", b, 0)]
    d = []
    for _ in range(1000):
        i = rng.randint(0, len(yt), len(yt))
        d.append(balanced_accuracy_score(yt[i], pa[i]) - balanced_accuracy_score(yt[i], pb[i]))
    paired.append({"per_class": b, "diff_bal_acc": balanced_accuracy_score(yt, pa) - balanced_accuracy_score(yt, pb),
                   "ci95_low": float(np.percentile(d, 2.5)), "ci95_high": float(np.percentile(d, 97.5))})
pd.DataFrame(paired).to_csv(OUT / "paired_bootstrap_repeat0.csv", index=False)

# Per-class recall and confusion matrices at 300 per class
labels = ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle", "normal colon mucosa",
          "cancer-associated stroma", "colorectal adenocarcinoma epithelium"]
full = {}
for enc in ENCODERS:
    cm = confusion_matrix(yt, preds[(enc, 300, 0)], labels=range(9))
    full[enc] = {"confusion_matrix": cm.tolist(),
                 "recall_per_class": {labels[c]: float(cm[c, c] / cm[c].sum()) for c in range(9)}}
json.dump({"labels": labels, "test_class_counts": np.bincount(yt, minlength=9).tolist(), "at_300_per_class": full},
          open(OUT / "per_class_300.json", "w"), indent=2)

print(summary.round(4).to_string())
print(pd.DataFrame(paired).round(4).to_string())
