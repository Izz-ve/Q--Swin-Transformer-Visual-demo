"""
Central configuration.

=====================================================================
  SWITCHING FROM RANDOM WEIGHTS TO THE TRAINED CHECKPOINTS
=====================================================================
By default (WEIGHTS_MODE = "auto") each dataset / variant runs its trained
checkpoint when the .pth file is present, and random weights otherwise
(the UI then says the predictions are meaningless).

Checkpoints go here (the layout the notebook writes in CELL 13):
    model_artifacts/{Dataset}/{Model}_Classifier/{dataset}_{model}_best.pth
e.g.
    model_artifacts/BloodMNIST/QSwin-ring_Classifier/bloodmnist_qswin-ring_best.pth
    model_artifacts/BloodMNIST/QSwin-grid_Classifier/bloodmnist_qswin-grid_best.pth
(both included). Or point QSWIN_BASE_DIR at your Drive folder QCNN_Thesis.

Optional files picked up automatically from the same folder tree:
  {BASE}/{Dataset}/{dataset}_70_30_split.npz          -> test-set samples
  {BASE}/{Dataset}/{dataset}_labels.json               -> class names
  {BASE}/{Dataset}/{Model}_Classifier/*_results.json   -> comparison table
  {BASE}/{Dataset}/{Model}_Classifier/*_predictions.npz-> confusion matrices + parity test
  {BASE}/{Dataset}/{Model}_Classifier/*_history.csv    -> training curves
=====================================================================
"""
import os

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Mirror of the notebook's BASE_DIR = "/content/drive/MyDrive/QCNN_Thesis"
BASE_DIR = os.environ.get("QSWIN_BASE_DIR", os.path.join(PROJECT_ROOT, "model_artifacts"))

# Which weights to run:
#   "auto"    (default) the trained checkpoint when its .pth file exists, random weights otherwise
#   "trained" always the checkpoint (error if the file is missing)
#   "random"  always random weights
# Set it here or with QSWIN_WEIGHTS=auto|trained|random.
# (The older QSWIN_USE_RANDOM_WEIGHTS=1 / =0 still works and means "random" / "trained".)
_legacy = os.environ.get("QSWIN_USE_RANDOM_WEIGHTS", "").strip().lower()
WEIGHTS_MODE = os.environ.get("QSWIN_WEIGHTS", "").strip().lower() or (
    "random" if _legacy in ("1", "true", "yes") else "trained" if _legacy in ("0", "false", "no") else "auto")
if WEIGHTS_MODE not in ("auto", "trained", "random"):
    raise ValueError(f"QSWIN_WEIGHTS must be auto, trained or random, not {WEIGHTS_MODE!r}")

# True only when random weights are forced for every dataset.
USE_RANDOM_WEIGHTS = WEIGHTS_MODE == "random"

# Seed for the random initialisation (the notebook's SEED in CELL 3).
RANDOM_SEED = 42

# CELL 3: CUDA when available, CPU fallback.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Notebook constants (CELL 5 / CELL 9 / CELL 20)
DATASET_CONFIG = {
    "PathMNIST":      ("pathmnist_70_30_split.npz",      "pathmnist_labels.json"),
    "TissueMNIST":    ("tissuemnist_70_30_split.npz",    "tissuemnist_labels.json"),
    "BloodMNIST":     ("bloodmnist_70_30_split.npz",     "bloodmnist_labels.json"),
    "BreastMNIST":    ("breastmnist_70_30_split.npz",    "breastmnist_labels.json"),
    "DermaMNIST":     ("dermamnist_70_30_split.npz",     "dermamnist_labels.json"),
    "OCTMNIST":       ("octmnist_70_30_split.npz",       "octmnist_labels.json"),
    "PneumoniaMNIST": ("pneumoniamnist_70_30_split.npz", "pneumoniamnist_labels.json"),
    "RetinaMNIST":    ("retinamnist_70_30_split.npz",    "retinamnist_labels.json"),
}
ALL_DATASETS = ["PathMNIST", "TissueMNIST", "BloodMNIST", "BreastMNIST",
                "DermaMNIST", "OCTMNIST", "PneumoniaMNIST", "RetinaMNIST"]
# CELL 20: "the five QSwin ran on"
QSWIN_DATASETS = ["BloodMNIST", "BreastMNIST", "DermaMNIST", "PneumoniaMNIST", "RetinaMNIST"]
QSWIN_VARIANTS = ["QSwin-grid", "QSwin-ring"]
CLASSICAL_MODELS = ["UNet", "AttentionUNet", "ViT", "SwinTransformer"]
ALL_MODELS = CLASSICAL_MODELS + QSWIN_VARIANTS

IMAGE_SIZE = 28          # MedMNIST 28x28 split used throughout the notebook
NOTEBOOK_TEST_BATCH = 128  # CELL 9 BATCH_SIZE


def model_dir(dataset, model):
    return os.path.join(BASE_DIR, dataset, f"{model}_Classifier")


def model_file(dataset, model, suffix):
    """CELL 20 _mfile(): {BASE}/{ds}/{model}_Classifier/{ds}_{model}_{suffix}"""
    return os.path.join(model_dir(dataset, model), f"{dataset.lower()}_{model.lower()}_{suffix}")


def checkpoint_path(dataset, model):
    return model_file(dataset, model, "best.pth")


def split_path(dataset):
    return os.path.join(BASE_DIR, dataset, DATASET_CONFIG[dataset][0])


def labels_path(dataset):
    return os.path.join(BASE_DIR, dataset, DATASET_CONFIG[dataset][1])


def uses_random(dataset, variant):
    """Whether this dataset / variant runs on random weights under WEIGHTS_MODE."""
    if WEIGHTS_MODE == "random":
        return True
    if WEIGHTS_MODE == "trained":
        return False
    return not os.path.exists(checkpoint_path(dataset, variant))
