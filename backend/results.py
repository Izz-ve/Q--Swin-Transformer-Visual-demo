"""
Saved results for the Model Comparison view. Nothing here is computed from a
model run in this app; every number is read from an artifact, with its source.

Priority per value:
  1. {BASE}/{Dataset}/{Model}_Classifier/{ds}_{model}_results.json   (CELL 17 output files)
  2. values printed in the notebook's saved outputs (notebook_results.json)
Missing values stay None ("N/A" in the UI).
"""
import csv
import json
import os

import numpy as np

import config

HERE = os.path.dirname(os.path.abspath(__file__))
NB_RESULTS = os.path.join(HERE, "notebook_artifacts", "notebook_results.json")
FIG_DIR = os.path.join(HERE, "notebook_artifacts", "figures")

# CELL 18 _METRIC_KEYS
METRICS = [
    ("Accuracy", "test_accuracy"),
    ("Macro Precision", "test_macro_precision"),
    ("Macro Recall", "test_macro_recall"),
    ("Macro F1", "test_macro_f1"),
    ("Macro ROC-AUC", "test_macro_auc_ovr"),
    ("Best Epoch", "best_epoch"),
    ("Epochs Run", "epochs_run"),
    ("Total Params", "total_params"),
]


def _nb():
    if os.path.exists(NB_RESULTS):
        with open(NB_RESULTS) as f:
            return json.load(f)
    return {}


def _results_json(ds, model):
    p = config.model_file(ds, model, "results.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f), os.path.relpath(p, config.BASE_DIR)
    return None, None


_PARAM_CACHE = {}


def counted_params(ds, model):
    """Parameter count of the notebook's own model definition for this dataset's
    channels/classes (CELL 11 build_model, CELL 12Q for QSwin). Architecture only:
    the count does not depend on the weights."""
    key = (ds, model)
    if key not in _PARAM_CACHE:
        import model as mdl
        import notebook_code as nbc
        info = mdl.dataset_info(ds)
        if not info.get("channels") or not info.get("num_classes"):
            _PARAM_CACHE[key] = None
        else:
            c, k = info["channels"], info["num_classes"]
            net = (mdl.build_qswin(model, c, k, config.IMAGE_SIZE) if model in config.QSWIN_VARIANTS
                   else nbc.build_model(model, c, k, config.IMAGE_SIZE))
            _PARAM_CACHE[key] = int(sum(p.numel() for p in net.parameters()))
    return _PARAM_CACHE[key]


def attention_scoring_params():
    """Parameters that score patch pairs, summed over QSwin's 4 blocks, against the
    Q and K projections a classical Swin block uses for the same job (CELL 20 f12)."""
    import model as mdl
    net = mdl.build_qswin("QSwin-ring", 3, 8, config.IMAGE_SIZE)
    q = c = 0
    for st in net.stages:
        for blk in st.blocks:
            q += mdl.similarity_params(blk.attn)
            c += 2 * blk.attn.dim * blk.attn.dim + 2 * blk.attn.dim
    return {"quantum": q, "classical_qk": c, "blocks": sum(len(st.blocks) for st in net.stages)}


def cell(ds, model, nb=None):
    nb = nb if nb is not None else _nb()
    rj, rj_src = _results_json(ds, model)
    run = nb.get("runs", {}).get(f"{ds}/{model}", {})
    acc_tab = nb.get("accuracy_table", {}).get("values", {}).get(model, {})
    out = {}
    for label, key in METRICS:
        v, src = None, None
        if rj and rj.get(key) is not None:
            v, src = rj[key], rj_src
        elif run.get(key) is not None:
            v, src = run[key], "notebook: " + run.get("source", "saved output")
        elif key == "test_accuracy" and acc_tab.get(ds) is not None:
            v, src = acc_tab[ds], "notebook: " + nb["accuracy_table"]["source"]
        elif key == "total_params":
            v = counted_params(ds, model)
            src = "counted from the notebook's model definition (CELL 11 / 12Q)" if v is not None else None
        out[label] = {"value": v, "source": src}
    return out


def saved_metrics(ds, model):
    return cell(ds, model)


def saved_run_identity(ds, model):
    """best_epoch / best_val_loss of the training run the saved metrics came from, if recorded."""
    rj, src = _results_json(ds, model)
    if rj and rj.get("best_epoch") is not None:
        return {"best_epoch": rj.get("best_epoch"), "best_val_loss": rj.get("best_val_loss"), "source": src}
    run = _nb().get("runs", {}).get(f"{ds}/{model}", {})
    if run.get("best_epoch") is not None:
        return {"best_epoch": run.get("best_epoch"), "best_val_loss": run.get("best_val_loss"),
                "source": "notebook: " + run.get("source", "saved output")}
    return None


def same_run(ds, model, checkpoint_meta):
    """True / False when the saved metrics can be matched to the checkpoint by its best epoch and
    best validation loss; None when there is nothing to compare with."""
    ident = saved_run_identity(ds, model)
    if not ident or not checkpoint_meta or checkpoint_meta.get("best_epoch") is None:
        return None, ident
    ok = int(ident["best_epoch"]) == int(checkpoint_meta["best_epoch"])
    if ok and ident.get("best_val_loss") is not None and checkpoint_meta.get("best_val_loss") is not None:
        ok = abs(float(ident["best_val_loss"]) - float(checkpoint_meta["best_val_loss"])) < 5e-6
    return ok, ident


def confusion(ds, model):
    p = config.model_file(ds, model, "predictions.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    y_true, y_pred = d["y_true"].astype(int), d["y_pred"].astype(int)
    k = int(d["y_prob"].shape[1]) if "y_prob" in d else int(max(y_true.max(), y_pred.max()) + 1)
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return {"matrix": cm.tolist(), "source": os.path.relpath(p, config.BASE_DIR)}


def history(ds, model):
    p = config.model_file(ds, model, "history.csv")
    if os.path.exists(p):
        with open(p) as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        return {"rows": rows, "source": os.path.relpath(p, config.BASE_DIR)}
    run = _nb().get("runs", {}).get(f"{ds}/{model}", {})
    if run.get("history"):
        return {"rows": run["history"], "source": "notebook: CELL 13 training log"}
    return None


def comparison():
    nb = _nb()
    cells = {m: {d: cell(d, m, nb) for d in config.ALL_DATASETS} for m in config.ALL_MODELS}
    extras = {}
    for m in config.ALL_MODELS:
        for d in config.ALL_DATASETS:
            run = nb.get("runs", {}).get(f"{d}/{m}", {})
            e = {}
            cm = confusion(d, m)
            if cm:
                e["confusion"] = cm
            if run.get("classification_report"):
                e["classification_report"] = {"rows": run["classification_report"],
                                              "source": "notebook: CELL 16 output"}
            h = history(d, m)
            if h:
                e["history"] = h
            if e:
                extras.setdefault(m, {})[d] = e
    figs = []
    idx = os.path.join(FIG_DIR, "index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            figs = json.load(f)
    return {
        "models": config.ALL_MODELS, "quantum_models": config.QSWIN_VARIANTS,
        "datasets": config.ALL_DATASETS, "qswin_datasets": config.QSWIN_DATASETS,
        "metrics": [m for m, _ in METRICS], "cells": cells, "extras": extras,
        "figures": figs, "qswin_printout": nb.get("qswin_printout"),
        "attention_scoring": attention_scoring_params(),
        "note": "Saved results only. No model on this page is executed by the app.",
    }
