"""Figures from results/probe_summary.csv and results/per_class_300.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = pathlib.Path(__file__).resolve().parents[1] / "results"
s = pd.read_csv(R / "probe_summary.csv")
names = {"phikon": "Phikon (histology, self-supervised)", "imagenet_vit_b16": "ViT-B/16 (ImageNet)"}
fig, ax = plt.subplots(figsize=(6, 4))
for enc, m in [("phikon", "o-"), ("imagenet_vit_b16", "s--")]:
    d = s[s.encoder == enc].sort_values("per_class")
    ax.errorbar(d.per_class, d.bal_acc_mean, yerr=d.bal_acc_sd.fillna(0), fmt=m, capsize=3, label=names[enc])
ax.set_xscale("log")
ax.set_xticks([5, 10, 25, 50, 100, 300])
ax.set_xticklabels(["5", "10", "25", "50", "100", "300"])
ax.set_xlabel("labelled training patches per class (9 classes)")
ax.set_ylabel("balanced accuracy on 2,000 test patches")
ax.set_title("Linear probe on frozen features, PathMNIST (mean ± sd, 10 subsets)", fontsize=9)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(R / "label_efficiency.png", dpi=150)

pc = json.load(open(R / "per_class_300.json"))
labels = pc["labels"]
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(9)
for i, enc in enumerate(["phikon", "imagenet_vit_b16"]):
    r = [pc["at_300_per_class"][enc]["recall_per_class"][l] for l in labels]
    ax.bar(x + (i - 0.5) * 0.4, r, 0.4, label=names[enc], edgecolor="black")
ax.set_xticks(x)
ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(labels, pc["test_class_counts"])], rotation=35, ha="right", fontsize=7)
ax.set_ylim(0, 1.05)
ax.set_ylabel("recall on test")
ax.set_title("Per-class recall, 300 labelled patches per class", fontsize=9)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(R / "per_class_recall_300.png", dpi=150)
print("ok")
