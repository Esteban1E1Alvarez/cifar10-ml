"""Shared train/validation/test split so every model is compared on the same data."""

import numpy as np
from sklearn.model_selection import train_test_split

from .data import load_cifar10

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def get_splits(train=0.7, val=0.1, test=0.2, seed=0):
    """Return Xtr, ytr, Xval, yval, Xte, yte.

    Pools all 60k CIFAR-10 images and splits them 70/10/20 (42k/6k/12k),
    stratified by class, with a fixed seed so everyone gets the same split.
    - Train: fit models.
    - Val: pick hyperparameters / the best model.
    - Test: only use once at the end, for final results.
    Pixels are scaled to [0, 1] as float32; each row is a flat 3072-length image.

    Do any further preprocessing (StandardScaler, PCA, ...) inside a sklearn
    Pipeline so it is fit on the training data only.
    """
    assert abs(train + val + test - 1) < 1e-9
    Xa, ya, Xb, yb = load_cifar10()
    X = np.concatenate([Xa, Xb])
    y = np.concatenate([ya, yb])

    X_rest, Xte, y_rest, yte = train_test_split(
        X, y, test_size=test, stratify=y, random_state=seed)
    Xtr, Xval, ytr, yval = train_test_split(
        X_rest, y_rest, test_size=val / (train + val), stratify=y_rest,
        random_state=seed)

    def scale(A):
        return A.astype(np.float32) / 255.0

    return scale(Xtr), ytr, scale(Xval), yval, scale(Xte), yte
