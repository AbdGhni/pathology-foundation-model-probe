import pathlib

import numpy as np
import pytest

E = pathlib.Path(__file__).resolve().parents[1] / "results" / "embeddings"


@pytest.mark.parametrize("split,n", [("train", 2700), ("val", 500), ("test", 2000)])
def test_shapes_and_labels(split, n):
    y = np.load(E / f"{split}_y.npy")
    assert y.shape == (n,) and set(np.unique(y)) <= set(range(9))
    for enc in ["phikon", "imagenet_vit_b16"]:
        x = np.load(E / f"{split}_{enc}.npy")
        assert x.shape == (n, 768) and np.isfinite(x).all()


def test_train_pool_is_balanced():
    assert (np.bincount(np.load(E / "train_y.npy")) == 300).all()


def test_no_index_overlap_within_train():
    idx = np.load(E / "train_idx.npy")
    assert len(np.unique(idx)) == len(idx)
