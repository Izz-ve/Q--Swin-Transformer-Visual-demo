"""
Faithfulness tests.

Always run (random weights, synthetic fixture images):
  * extracted model code is byte-identical to the notebook cells
  * parameter counts equal the notebook's printouts
  * instrumentation hooks do not change the logits (bit-identical)
  * the app's single-image path == the notebook's CELL 9 + CELL 15 batched path
  * recomputed attention / circuit internals equal the module's real outputs
  * validation rejects malformed inputs

Run only when real artifacts are present (checkpoint + split .npz + predictions.npz):
  * app predictions on the full test split == notebook predictions.npz
"""
import ast
import base64
import io
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools"))

import config                         # noqa: E402
import inference                      # noqa: E402
import model as mdl                   # noqa: E402
import notebook_code as nbc           # noqa: E402
import preprocessing as pp            # noqa: E402
from pipeline_events import RunController  # noqa: E402

NB_PATH = os.path.join(config.PROJECT_ROOT, "original_notebook.ipynb")
REAL = not config.USE_RANDOM_WEIGHTS


def run_events(ds, variant, source):
    ctl = RunController("realtime")
    inference.run_pipeline(ctl, ds, variant, source)
    evs = []
    while not ctl.q.empty():
        evs.append(ctl.q.get())
    return ctl.run_id, evs


@pytest.fixture
def synthetic_split(tmp_path, monkeypatch):
    """A fake test split in the notebook's file layout. Synthetic pixels, for plumbing only."""
    monkeypatch.setattr(config, "BASE_DIR", str(tmp_path))
    pp._split_cache.clear()
    rs = np.random.RandomState(0)
    for ds, shape in (("BloodMNIST", (40, 28, 28, 3)), ("BreastMNIST", (40, 28, 28))):
        os.makedirs(tmp_path / ds)
        X = (rs.rand(*shape) * 255).astype(np.uint8)
        y = rs.randint(0, 2, size=(len(X), 1))
        np.savez_compressed(config.split_path(ds), X_train=X[:2], y_train=y[:2], X_test=X, y_test=y)
    yield tmp_path
    pp._split_cache.clear()


# ---------------------------------------------------------------- code identity

def test_extracted_code_is_verbatim():
    with open(NB_PATH) as f:
        cells = json.load(f)["cells"]
    with open(os.path.join(os.path.dirname(HERE), "notebook_code.py")) as f:
        generated = f.read()
    src = {"".join(c["source"]) for c in cells if c["cell_type"] == "code"}
    tree = ast.parse(generated)
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            seg = ast.get_source_segment(generated, node)
            assert any(seg in s for s in src), f"{node.name} differs from the notebook"


@pytest.mark.parametrize("variant", ["QSwin-ring", "QSwin-grid"])
def test_param_count_matches_notebook(variant):
    net = mdl.build_qswin(variant, 3, 8, 28)
    assert sum(p.numel() for p in net.parameters()) == 1_015_652   # CELL 12Q / CELL 17 output (BloodMNIST)


# ---------------------------------------------------------------- instrumentation

@pytest.mark.parametrize("variant", ["QSwin-ring", "QSwin-grid"])
def test_hooks_do_not_change_logits(variant):
    net, _ = mdl.get_model("BloodMNIST", variant)
    x = torch.rand(1, 3, 28, 28, generator=torch.Generator().manual_seed(1)).to(config.DEVICE)
    with torch.inference_mode():
        plain = net(x)
        handles, _ = inference._install_hooks(net, RunController("realtime"), {"blocks": {}})
        try:
            hooked = net(x)
        finally:
            for h in handles:
                h.remove()
    assert torch.equal(plain, hooked)


@pytest.mark.parametrize("ds", ["BloodMNIST", "BreastMNIST"])
def test_app_path_equals_notebook_eval_path(synthetic_split, ds):
    variant = "QSwin-ring"
    net, meta = mdl.get_model(ds, variant)
    d = np.load(config.split_path(ds))
    X, y = d["X_test"], d["y_test"].reshape(-1)

    # notebook: CELL 9 test_loader (batch 128) + CELL 15 softmax/argmax
    loader = DataLoader(nbc.BiomedDataset(X, y, augment=False), batch_size=128, shuffle=False)
    with torch.no_grad():
        nb_probs = torch.cat([F.softmax(net(i.to(config.DEVICE)), dim=1).cpu() for i, _ in loader])

    for idx in (0, 7, 39):
        _, evs = run_events(ds, variant, {"type": "test", "index": idx})
        sm = next(e for e in evs if e["stage"] == "softmax" and e["event"] == "completed")
        pred = next(e for e in evs if e["stage"] == "prediction" and e["event"] == "completed")
        np.testing.assert_allclose(sm["viz"]["probs"], nb_probs[idx].numpy(), atol=2e-6)
        assert pred["viz"]["pred"] == int(nb_probs[idx].argmax())
        assert pred["viz"]["true_label"] == int(y[idx])
        assert evs[-1]["event"] == "run_completed"


def test_internals_recompute_exactly(synthetic_split):
    rid, evs = run_events("BloodMNIST", "QSwin-grid", {"type": "test", "index": 3})
    assert evs[-1]["event"] == "run_completed"
    for blk in ("s1b1", "s1b2", "s2b1", "s2b2"):
        a = inference.attention_internals(rid, blk)
        assert a["recompute_check_max_abs_diff"] < 1e-5
        assert a["symmetry_max_abs"] < 1e-5            # C is symmetric by construction (CELL 20 f7)
        attn = np.array(a["attn"])
        np.testing.assert_allclose(attn.sum(-1), 1.0, atol=1e-3)
    c = inference.circuit_internals(rid, "s1b1", 4, 0)
    assert c["check_vs_module_correlator_max_abs_diff"] < 1e-6
    assert c["max_offdiag_without_cnots"] < 1e-4      # no entanglement -> no pair scores (CELL 20 f9)
    assert abs(sum(c["probs"]) - 1) < 1e-3


def test_upload_path_and_adapter():
    img = Image.fromarray((np.random.RandomState(2).rand(64, 50, 3) * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    _, evs = run_events("BloodMNIST", "QSwin-ring",
                        {"type": "upload", "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
    stages = [(e["stage"], e["event"]) for e in evs]
    assert ("adapter", "completed") in stages
    assert evs[-1]["event"] == "run_completed"


def test_validation_rejects_wrong_shape():
    with pytest.raises(pp.ValidationError):
        pp.validate(np.zeros((28, 28, 3), np.uint8), channels=1, size=28)
    with pytest.raises(pp.ValidationError):
        pp.validate(np.zeros((32, 32, 3), np.uint8), channels=3, size=28)
    assert pp.validate(np.zeros((28, 28), np.uint8), channels=1, size=28)


# ---------------------------------------------------------------- real artifacts

@pytest.mark.skipif(not REAL, reason="random weights forced (QSWIN_WEIGHTS=random)")
@pytest.mark.parametrize("ds", config.QSWIN_DATASETS)
@pytest.mark.parametrize("variant", config.QSWIN_VARIANTS)
def test_matches_notebook_saved_predictions(ds, variant):
    from verify_against_notebook import verify
    if not (os.path.exists(config.checkpoint_path(ds, variant)) and os.path.exists(config.split_path(ds))
            and os.path.exists(config.model_file(ds, variant, "predictions.npz"))):
        pytest.skip("artifacts missing for this pair")
    r = verify(ds, variant)
    assert r["labels_match"]
    assert r["prediction_agreement"] >= 0.999, r     # allow ≤0.1% flips from GPU-vs-CPU float noise
    assert r["max_abs_prob_diff"] < 1e-3, r
    if "notebook_test_accuracy" in r:
        assert abs(r["app_accuracy"] - r["notebook_test_accuracy"]) < 2e-3, r


def test_entanglement_off_experiment(synthetic_split):
    """Entanglement-off runs remove the CNOTs only in that run's copy; details match that circuit."""
    net, _ = mdl.get_model("BloodMNIST", "QSwin-ring")
    before = [blk.attn.n_cnots for st in net.stages for blk in st.blocks]

    ctl = RunController("realtime")
    inference.run_pipeline(ctl, "BloodMNIST", "QSwin-ring", {"type": "test", "index": 5}, entangle=False)
    evs = []
    while not ctl.q.empty():
        evs.append(ctl.q.get())
    assert evs[-1]["event"] == "run_completed"
    assert [blk.attn.n_cnots for st in net.stages for blk in st.blocks] == before   # shared model untouched

    for blk in ("s1b1", "s2b2"):
        a = inference.attention_internals(ctl.run_id, blk)
        assert a["recompute_check_max_abs_diff"] < 1e-5
        off = np.array(a["corr"])
        n = off.shape[-1]
        off[..., range(n), range(n)] = 0
        assert np.abs(off).max() < 1e-4            # no CNOTs -> no pair scores
    c = inference.circuit_internals(ctl.run_id, "s1b1", 0, 0)
    assert c["pairs"] == [] and not c["entangle"] and c["check_vs_module_correlator_max_abs_diff"] < 1e-6

    # with entanglement on, the same image gives different probabilities
    _, on = run_events("BloodMNIST", "QSwin-ring", {"type": "test", "index": 5})
    p_on = next(e for e in on if e["stage"] == "softmax" and e["event"] == "completed")["viz"]["probs"]
    p_off = next(e for e in evs if e["stage"] == "softmax" and e["event"] == "completed")["viz"]["probs"]
    assert np.abs(np.array(p_on) - np.array(p_off)).max() > 1e-4
