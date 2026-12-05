"""Shared evaluation helpers. Each model writes its own files in results/,
so teammates never edit the same file (no merge conflicts)."""

import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def fit_and_validate(model, name, Xtr, ytr, Xval, yval, params=None):
    """Fit `model`, record train + validation accuracy to results/<name>_val.csv.

    Call this once per hyperparameter setting while tuning. `params` is a dict
    of the hyperparameters you tried (saved so the tuning is reproducible).
    Returns the fitted model and validation accuracy.
    """
    t0 = time.time()
    model.fit(Xtr, ytr)
    fit_s = time.time() - t0
    train_acc = accuracy_score(ytr, model.predict(Xtr))
    val_acc = accuracy_score(yval, model.predict(Xval))
    _append_row(RESULTS / f"{name}_val.csv", {
        "model": name,
        "params": json.dumps(params or {}, sort_keys=True),
        "train_acc": round(train_acc, 4),
        "val_acc": round(val_acc, 4),
        "fit_seconds": round(fit_s, 1),
    })
    print(f"{name} {params or ''}: train={train_acc:.4f} val={val_acc:.4f} ({fit_s:.0f}s)")
    return model, val_acc


def tune(name, build, grid, Xtr, ytr, Xval, yval):
    """Try every combination in `grid` (dict of lists), logging each with
    fit_and_validate. `build(**params)` must return a new unfitted model.
    Returns the params with the best validation accuracy.
    """
    from sklearn.model_selection import ParameterGrid

    best_params, best_acc = None, -1.0
    for params in ParameterGrid(grid):
        _, acc = fit_and_validate(build(**params), name, Xtr, ytr, Xval, yval, params)
        if acc > best_acc:
            best_params, best_acc = params, acc
    print(f"BEST {name}: {best_params} val={best_acc:.4f}")
    return best_params


def final_test(model, name, Xtr, ytr, Xte, yte, params=None):
    """Evaluate your FINAL tuned model on the test set. Run this once.

    Saves results/<name>_test.csv (accuracies), <name>_test_preds.npy
    (predictions, for comparing which images each model gets wrong) and
    <name>_confusion.csv (10x10 confusion matrix).
    """
    train_acc = accuracy_score(ytr, model.predict(Xtr))
    preds = model.predict(Xte)
    test_acc = accuracy_score(yte, preds)
    _append_row(RESULTS / f"{name}_test.csv", {
        "model": name,
        "params": json.dumps(params or {}, sort_keys=True),
        "train_acc": round(train_acc, 4),
        "test_acc": round(test_acc, 4),
    })
    np.save(RESULTS / f"{name}_test_preds.npy", preds)
    np.savetxt(RESULTS / f"{name}_confusion.csv",
               confusion_matrix(yte, preds), fmt="%d", delimiter=",")
    print(f"{name} FINAL: train={train_acc:.4f} test={test_acc:.4f}")
    return test_acc
