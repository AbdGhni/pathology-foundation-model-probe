"""Extract frozen embeddings from two ViT-B/16 encoders on PathMNIST patches:
- Phikon (Owkin): self-supervised (iBOT) on 40M histology tiles from TCGA.
- ImageNet ViT-B/16 (timm, augreg in21k -> in1k): same architecture, natural images.

Images: MedMNIST+ PathMNIST at 64 x 64, resized to 224 x 224.
Subsets (seeded, from the official splits): train pool 300 per class, validation
500, test 2,000 (random, natural class distribution).

Usage: python src/embed.py
"""
import pathlib
import time

import numpy as np
import timm
import torch
import medmnist
from PIL import Image
from transformers import ViTModel

torch.set_num_threads(2)
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "embeddings"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0
data_root = pathlib.Path("~/.medmnist").expanduser()
data_root.mkdir(exist_ok=True)

splits = {s: medmnist.PathMNIST(split=s, download=True, size=64, root=str(data_root)) for s in
          ["train", "val", "test"]}
rng = np.random.RandomState(SEED)
ytr = splits["train"].labels.ravel()
idx = {"train": np.concatenate([rng.choice(np.where(ytr == c)[0], 300, replace=False) for c in range(9)]),
       "val": rng.choice(len(splits["val"]), 500, replace=False),
       "test": rng.choice(len(splits["test"]), 2000, replace=False)}

# Each encoder gets the normalisation it was trained with.
NORM = {"phikon": (np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])),  # preprocessor_config
        "imagenet_vit_b16": (np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5]))}    # timm pretrained_cfg


def batches(split, name, bs=32):
    mean, std = NORM[name]
    imgs = splits[split].imgs[idx[split]]
    for i in range(0, len(imgs), bs):
        x = np.stack([np.asarray(Image.fromarray(im).resize((224, 224), Image.BICUBIC)) for im in imgs[i:i + bs]])
        x = (x / 255.0 - mean) / std
        yield torch.tensor(x.transpose(0, 3, 1, 2), dtype=torch.float32)


phikon = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval()
imnet = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=0).eval()
encoders = {"phikon": lambda x: phikon(pixel_values=x).last_hidden_state[:, 0],
            "imagenet_vit_b16": lambda x: imnet(x)}

for split in ["train", "val", "test"]:
    y = splits[split].labels.ravel()[idx[split]]
    np.save(OUT / f"{split}_y.npy", y)
    np.save(OUT / f"{split}_idx.npy", idx[split])
    for name, enc in encoders.items():
        f = OUT / f"{split}_{name}.npy"
        if f.exists():
            continue
        t0 = time.time()
        with torch.inference_mode():
            feats = np.concatenate([enc(x).numpy() for x in batches(split, name)])
        np.save(f, feats.astype(np.float32))
        print(f"{split} {name} {feats.shape} {time.time() - t0:.0f}s", flush=True)
