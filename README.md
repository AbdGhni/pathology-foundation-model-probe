# Does a histology foundation model need fewer labels? Phikon vs ImageNet features on colorectal tissue

Pathology foundation models are trained on millions of unlabelled tissue tiles so that a small labelled dataset is enough for a new task. This project tests that claim on a public dataset: frozen features from **Phikon** (Owkin, self-supervised on histology) against the **same architecture pretrained on ImageNet**, each with a simple linear classifier, from 5 to 300 labelled patches per class.

Research project on public data. Not a diagnostic tool.

![Label efficiency](results/label_efficiency.png)

## Setup

- **Data:** PathMNIST (MedMNIST v2): H&E patches of colorectal cancer and normal tissue, 9 tissue classes (Kather et al., 2019). Its train and validation splits come from NCT-CRC-HE-100K; its test split is **CRC-VAL-HE-7K, a separate set of slides from other patients**. MedMNIST+ version at 64 x 64 pixels, resized to 224 x 224. Licence CC BY 4.0.
- **Subsets (seeded):** a training pool of 300 patches per class from the official train split, 500 validation patches, and 2,000 test patches drawn at random from the official test split (natural class distribution).
- **Encoders, both ViT-B/16, frozen, class token (768 dimensions):**
  - Phikon (`owkin/phikon`): iBOT self-supervised training on 40 million pan-cancer tiles from TCGA (Filiot et al., 2023).
  - `vit_base_patch16_224.augreg_in21k_ft_in1k` (timm): supervised on ImageNet-21k then ImageNet-1k.
  Each encoder gets its own input normalisation.
- **Probe:** standardised features, logistic regression, `C` chosen in {10^-4, ..., 10^2} by balanced accuracy on the validation patches. Budgets of 5, 10, 25, 50 and 100 patches per class are each repeated on 10 random training subsets; 300 per class uses the whole pool once. The two encoders always see the same subsets.
- Metric: balanced accuracy on the 2,000 test patches (mean of 9 per-class recalls), because the classes are unbalanced (95 to 373 test patches).

## Results

Balanced accuracy on the test patches (mean ± sd over 10 training subsets; `results/probe_summary.csv`), and the Phikon minus ImageNet difference computed subset by subset (same training patches for both; `results/paired_differences_over_repeats.csv`):

| Labelled patches per class | Total labels | Phikon | ImageNet ViT | Difference: mean (min to max over subsets) |
|---|---|---|---|---|
| 5 | 45 | 90.1% ± 1.9 | 80.2% ± 2.7 | +9.9 points (+4.7 to +15.9) |
| 10 | 90 | 91.8% ± 1.3 | 82.4% ± 2.7 | +9.4 (+4.7 to +13.5) |
| 25 | 225 | 92.4% ± 1.2 | 86.9% ± 1.9 | +5.5 (+3.4 to +8.1) |
| 50 | 450 | 93.1% ± 0.8 | 87.2% ± 2.6 | +5.9 (+2.6 to +10.9) |
| 100 | 900 | 93.2% ± 0.6 | 87.8% ± 1.0 | +5.5 (+3.6 to +7.0) |
| 300 | 2,700 | 93.5% | 88.9% | +4.6 (one subset) |

On the first training subset of each budget, a paired bootstrap over the test patches (1,000 resamples) gives intervals that all exclude zero, from +3.1 to +6.3 points at 300 per class to +6.1 to +9.9 at 5 per class (`results/paired_bootstrap_repeat0.csv`). These intervals cover test-sampling noise only, not the choice of training subset; the min-max column above shows that second source of variation.

## What the results show

1. **With 45 labelled patches, Phikon matches ImageNet features trained on 2,700.** Its mean balanced accuracy at 5 patches per class (90.1%) is above the ImageNet probe at 300 per class (88.9%), and 7 of the 10 random 45-patch subsets beat it (`results/headline_check.json`). For pathology, where expert annotation is the scarce resource, this is the practical value of a domain foundation model.
2. **Phikon wins on every one of the 51 training subsets**, by about 9-10 points with 5-10 patches per class, narrowing to about 5 points with more labels.
3. **Its features are also more stable.** The spread across training subsets is smaller at every budget (sd 1.9 vs 2.7 points at 5 per class): which 45 patches get labelled matters less.
4. **It is not better everywhere.** At 300 patches per class (`results/per_class_300.json`), Phikon recognises debris (100% vs 74.7%), normal mucosa (100% vs 95.0%) and tumour epithelium (98.8% vs 95.0%) better, but smooth muscle (72.2% vs 83.3%) and adipose (98.7% vs 99.7%) slightly worse. Both struggle with cancer-associated stroma (71.8% and 56.4%): Phikon sends 26 of its 33 stroma errors to smooth muscle, the ImageNet probe 29 of 51 (the rest to mucus and tumour). Phikon's smooth-muscle errors go the other way (39 of 162 patches called stroma).

![Per-class recall](results/per_class_recall_300.png)

## Limitations

- **Phikon has already seen colorectal tissue.** Its TCGA pre-training data includes colorectal cancer slides, while the ImageNet model has seen no histology. Part of the gain is in-domain pre-training, which is the point of a foundation model, but this test says nothing about organs or stains Phikon was not trained on.
- **Wrong magnification for Phikon.** The original patches are 224 x 224 at 0.5 µm per pixel (about 20x), the scale Phikon was trained at. PathMNIST shrinks them to 64 x 64 and this project resizes them back to 224, so each pixel covers about 1.75 µm: both encoders see blurred tissue at an unusual scale. How the gap would change at full resolution is not tested here.
- **Patch-level task, one dataset.** The test slides are separate from the training slides, which is good, but the validation patches used to choose `C` come from the same slides as the training patches. A slide-level task (multiple-instance learning) or another hospital's data would be the next step.
- **The probe uses 500 labelled validation patches to choose `C`**, more than the smallest training budgets. Both encoders get the same advantage, but a real 45-label project would not have them. `C` sometimes lands on the edge of the grid (100 in 15 of 102 fits), so a wider search might move a few numbers slightly.
- Only linear probes and frozen features: no fine-tuning, no kNN probe, no other foundation models (UNI, Virchow, H-optimus) in this comparison.
- One random draw of the 2,000 test patches.

## Demo

`demo/app.py` (Gradio): pick a test patch or upload one, and compare the two probes' predictions and the six nearest training patches in each embedding space.

![Demo](results/demo.png)

## Run it

```bash
pip install -r requirements.txt
python src/embed.py     # extracts the embeddings: about 30 min on a 2-core CPU (already in results/embeddings/)
python src/probe.py     # linear probes, about 5 min
python src/plots.py
pytest -q tests
python demo/app.py      # http://localhost:7865
```

Colab: `notebooks/pathology_probe_colab.ipynb` (uses the included embeddings, so it runs in minutes).

## Licences

Code: MIT (`LICENSE`). PathMNIST and the example patches in `demo/examples/`: CC BY 4.0, from NCT-CRC-HE-100K and CRC-VAL-HE-7K (Kather, Halama, Marx, 2018, Zenodo, doi:10.5281/zenodo.1214456). Phikon is released under the [Owkin non-commercial licence](https://github.com/owkin/HistoSSLscaling/blob/main/LICENSE.txt): the Phikon embeddings in `results/embeddings/` (31 MB, committed so the probes run without re-extraction) and the demo, which runs Phikon, are for non-commercial research use only.

## Sources

- Filiot A. et al., 2023. Scaling self-supervised learning for histopathology with masked image modeling (Phikon). medRxiv. Model: https://huggingface.co/owkin/phikon
- Kather J. N. et al., 2019. Predicting survival from colorectal cancer histology slides using deep learning: a retrospective multicenter study. PLOS Medicine (NCT-CRC-HE-100K).
- Yang J. et al., 2023. MedMNIST v2. Scientific Data.
- Steiner A. et al., 2022. How to train your ViT? Data, augmentation, and regularization in vision transformers (AugReg). TMLR.

## Author

Abdullah Ghani, Data & AI engineering student at ECE Paris, apprentice Data & AI engineer at Danone Research.
