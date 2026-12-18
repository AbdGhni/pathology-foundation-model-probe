"""Gradio demo: classify a colorectal histology patch with a linear probe on
Phikon (histology foundation model) and on an ImageNet ViT, side by side, and
show the nearest training patches in each embedding space.

Run from the repository root: python demo/app.py
Needs results/embeddings/ (produced by src/embed.py, included in the repo).
"""
import pathlib

import gradio as gr
import medmnist
import numpy as np
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import ViTModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
E = ROOT / "results" / "embeddings"
LABELS = ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle", "normal colon mucosa",
          "cancer-associated stroma", "colorectal adenocarcinoma epithelium"]
NORM = {"phikon": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]), "imagenet_vit_b16": ([0.5] * 3, [0.5] * 3)}

phikon = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval()
imnet = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=0).eval()
ENC = {"phikon": lambda x: phikon(pixel_values=x).last_hidden_state[:, 0], "imagenet_vit_b16": lambda x: imnet(x)}

ytr = np.load(E / "train_y.npy")
tr_idx = np.load(E / "train_idx.npy")
train_imgs = medmnist.PathMNIST(split="train", download=True, size=64,
                                root=str(pathlib.Path("~/.medmnist").expanduser())).imgs
probes = {}
for enc in ENC:
    Xtr = np.load(E / f"train_{enc}.npy")
    sc = StandardScaler().fit(Xtr)
    # C = 0.1 is the value chosen on validation at 300 patches per class (src/probe.py)
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xtr), ytr)
    probes[enc] = (sc, clf, Xtr / np.linalg.norm(Xtr, axis=1, keepdims=True))


def embed(img, enc):
    mean, std = NORM[enc]
    x = np.asarray(Image.fromarray(img).convert("RGB").resize((224, 224), Image.BICUBIC)) / 255.0
    x = torch.tensor(((x - mean) / std).transpose(2, 0, 1)[None], dtype=torch.float32)
    with torch.inference_mode():
        return ENC[enc](x).numpy()


def classify(img):
    if img is None:
        return [None] * 4
    outs = []
    for enc in ENC:
        sc, clf, Xn = probes[enc]
        f = embed(img, enc)
        p = clf.predict_proba(sc.transform(f))[0]
        sims = Xn @ (f[0] / np.linalg.norm(f[0]))
        nn = np.argsort(-sims)[:6]
        gallery = [(train_imgs[tr_idx[i]], f"{LABELS[ytr[i]]} ({sims[i]:.2f})") for i in nn]
        outs += [{LABELS[i]: float(p[i]) for i in range(9)}, gallery]
    return outs


examples = sorted(str(p) for p in (ROOT / "demo" / "examples").glob("*.png"))
with gr.Blocks(title="Histology foundation model probe") as app:
    gr.Markdown("# Phikon vs ImageNet features on colorectal histology patches\n"
                "Frozen encoders + a logistic regression trained on 300 labelled patches per class "
                "(PathMNIST, 64 x 64 px upsampled to 224). Research demo, not a diagnostic tool.")
    img = gr.Image(label="Histology patch", height=224)
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Phikon (Owkin, self-supervised on TCGA histology)")
            p1 = gr.Label(num_top_classes=3)
            g1 = gr.Gallery(label="Nearest training patches (cosine similarity)", columns=6, height=140)
        with gr.Column():
            gr.Markdown("### ViT-B/16 pretrained on ImageNet")
            p2 = gr.Label(num_top_classes=3)
            g2 = gr.Gallery(label="Nearest training patches (cosine similarity)", columns=6, height=140)
    gr.Examples(examples, inputs=img, label="Test-split patches, one per class")
    img.change(classify, img, [p1, g1, p2, g2])

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7865)
