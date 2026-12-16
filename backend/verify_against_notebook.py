"""
Check that the app reproduces the notebook's saved predictions.

Runs every test image through the app's own preprocessing + model loading
(the same code the UI uses) and compares with the notebook's
{ds}_{model}_predictions.npz (CELL 16) and results.json (CELL 17).

Needs the real artifacts (see config.py) and random weights switched off:

    python verify_against_notebook.py BloodMNIST QSwin-ring
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config                                   # noqa: E402
from model import get_model                     # noqa: E402
from notebook_code import BiomedDataset         # noqa: E402


@torch.no_grad()
def predict_test_split(dataset, variant, batch_size=config.NOTEBOOK_TEST_BATCH):
    """CELL 15 evaluation loop, using the app's model loader."""
    net, meta = get_model(dataset, variant)
    d = np.load(config.split_path(dataset))
    X, y = d["X_test"], d["y_test"].reshape(-1)
    loader = DataLoader(BiomedDataset(X, y, augment=False), batch_size=batch_size, shuffle=False)
    probs = []
    for imgs, _ in loader:
        probs.append(F.softmax(net(imgs.to(config.DEVICE)), dim=1).cpu().numpy())
    p = np.concatenate(probs)
    return y, p.argmax(1), p, meta


def verify(dataset, variant):
    y_true, y_pred, y_prob, meta = predict_test_split(dataset, variant)
    report = {"dataset": dataset, "variant": variant, "weights": meta["weights"], "n": int(len(y_true)),
              "app_accuracy": float((y_pred == y_true).mean())}
    pf = config.model_file(dataset, variant, "predictions.npz")
    if os.path.exists(pf):
        nb = np.load(pf)
        report["identical_predictions"] = int((nb["y_pred"] == y_pred).sum())
        report["prediction_agreement"] = float((nb["y_pred"] == y_pred).mean())
        report["max_abs_prob_diff"] = float(np.abs(nb["y_prob"] - y_prob).max())
        report["labels_match"] = bool((nb["y_true"] == y_true).all())
    rf = config.model_file(dataset, variant, "results.json")
    if os.path.exists(rf):
        with open(rf) as f:
            report["notebook_test_accuracy"] = json.load(f)["test_accuracy"]
    return report


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "BloodMNIST"
    var = sys.argv[2] if len(sys.argv) > 2 else "QSwin-ring"
    if config.uses_random(ds, var):
        print("NOTE: random weights are ON — this only checks plumbing, not the trained model.")
    print(json.dumps(verify(ds, var), indent=2))
