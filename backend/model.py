"""
Model registry: builds the notebook's QSwinTransformerClassifier exactly as
CELL 12Q / CELL 20 (load_trained) do, loads it once, and keeps it in eval mode.
"""
import json
import os
import threading

import numpy as np
import torch

import config
import notebook_code as nbc

NOTEBOOK_RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "notebook_artifacts", "notebook_results.json")

_cache = {}
_cache_lock = threading.Lock()


def _torch_load(path):
    # CELL 20 _torch_load
    try:
        return torch.load(path, map_location=config.DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=config.DEVICE)


MEDMNIST_INFO = os.path.join(os.path.dirname(NOTEBOOK_RESULTS), "medmnist_info.json")


def _medmnist_info(dataset):
    """Labels / channels as medmnist.INFO gives them (CELL 6's source). A snapshot is
    stored in notebook_artifacts/ so the medmnist package isn't needed at runtime."""
    if os.path.exists(MEDMNIST_INFO):
        with open(MEDMNIST_INFO) as f:
            snap = json.load(f)
        if dataset.lower() in snap:
            return snap[dataset.lower()]
    try:
        from medmnist import INFO
        return INFO[dataset.lower()]
    except Exception:
        return None


def dataset_info(dataset):
    """Channels / classes / label names, each with where it came from."""
    info = {"dataset": dataset, "image_size": config.IMAGE_SIZE}

    labels, src = None, None
    if os.path.exists(config.labels_path(dataset)):
        with open(config.labels_path(dataset)) as f:
            labels, src = json.load(f), f"{os.path.basename(config.labels_path(dataset))}"
    if labels is None and os.path.exists(NOTEBOOK_RESULTS):
        with open(NOTEBOOK_RESULTS) as f:
            nb = json.load(f)
        if dataset in nb.get("labels", {}):
            labels, src = nb["labels"][dataset], "notebook CELL 7 output"
    mi = _medmnist_info(dataset)
    if labels is None and mi is not None:
        # CELL 6 builds labels.json from exactly this: INFO[name.lower()]["label"]
        labels, src = mi["label"], "medmnist.INFO snapshot (the source CELL 6 used)"
    info["labels"] = [labels[str(i)] for i in range(len(labels))] if labels else None
    info["labels_source"] = src

    channels = None
    if os.path.exists(config.split_path(dataset)):
        with np.load(config.split_path(dataset), mmap_mode="r") as d:
            shp = d["X_test"].shape
        channels = shp[-1] if len(shp) == 4 else 1  # CELL 7 rule
        info["channels_source"] = "split .npz (CELL 7 rule)"
    elif mi is not None:
        channels = mi["n_channels"]
        info["channels_source"] = "medmnist.INFO"
    info["channels"] = channels
    info["num_classes"] = len(info["labels"]) if info["labels"] else None
    info["has_test_split"] = os.path.exists(config.split_path(dataset))
    return info


def build_qswin(variant, in_chans, num_classes, image_size):
    """Identical constructor call to CELL 12Q and CELL 20 load_trained()."""
    topology = variant.split("-")[1]
    return nbc.QSwinTransformerClassifier(
        img_size=image_size, patch_size=4,
        in_chans=in_chans, num_classes=num_classes,
        embed_dim=96, depths=(2, 2), num_heads=(3, 6), window_size=3,
        drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1,
        n_layers=nbc.QC_LAYERS, topology=topology, tau_init=nbc.QC_TAU_INIT,
    )


def weights_status(dataset, variant):
    ck = config.checkpoint_path(dataset, variant)
    return {
        "use_random_weights": config.uses_random(dataset, variant),
        "weights_mode": config.WEIGHTS_MODE,
        "checkpoint_path": ck,
        "checkpoint_exists": os.path.exists(ck),
    }


def get_model(dataset, variant):
    """Load once, reuse. Returns (model, meta)."""
    if variant not in config.QSWIN_VARIANTS:
        raise ValueError(f"Unknown QSwin variant {variant!r}")
    if dataset not in config.QSWIN_DATASETS:
        raise ValueError(f"QSwin was not run on {dataset!r} in the notebook")
    use_random = config.uses_random(dataset, variant)
    key = (dataset, variant, use_random)
    with _cache_lock:
        if key in _cache:
            return _cache[key]

        dinfo = dataset_info(dataset)
        meta = {"dataset": dataset, "variant": variant, **weights_status(dataset, variant)}

        if use_random:
            if not dinfo["channels"] or not dinfo["num_classes"]:
                raise RuntimeError(f"Cannot determine channels/classes for {dataset}; "
                                   "install medmnist or provide the labels/split files.")
            torch.manual_seed(config.RANDOM_SEED)
            net = build_qswin(variant, dinfo["channels"], dinfo["num_classes"], config.IMAGE_SIZE)
            meta.update(weights="random", weights_note=(
                f"Randomly initialised (torch.manual_seed({config.RANDOM_SEED})). "
                "Not a trained model: predictions are meaningless."),
                in_chans=dinfo["channels"], num_classes=dinfo["num_classes"],
                image_size=config.IMAGE_SIZE)
        else:
            ck_path = config.checkpoint_path(dataset, variant)
            if not os.path.exists(ck_path):
                raise FileNotFoundError(
                    f"Checkpoint not found: {ck_path}\n"
                    "Copy the notebook's Drive folder into model_artifacts/ or set QSWIN_BASE_DIR.")
            ckpt = _torch_load(ck_path)
            net = build_qswin(variant, ckpt["input_channels"], ckpt["num_classes"], ckpt["image_size"])
            net.load_state_dict(ckpt["model_state_dict"])  # strict: architecture must match exactly
            meta.update(weights="checkpoint", weights_note=f"Loaded {ck_path}",
                        in_chans=ckpt["input_channels"], num_classes=ckpt["num_classes"],
                        image_size=ckpt["image_size"],
                        checkpoint_meta={k: ckpt.get(k) for k in
                                         ("dataset", "model", "best_epoch", "best_val_loss")})

        net = net.to(config.DEVICE).eval()     # CELL 15: model.eval()
        meta["total_params"] = int(sum(p.numel() for p in net.parameters()))
        meta["device"] = str(config.DEVICE)
        meta["labels"] = dinfo["labels"]
        meta["labels_source"] = dinfo["labels_source"]
        _cache[key] = (net, meta)
        return net, meta


# ---------------------------------------------------------------- architecture

def _nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


def similarity_params(attn):
    """CELL 20 similarity_params() for one attention module."""
    return int(attn.to_theta.weight.numel() + attn.to_theta.bias.numel()
               + attn.to_phi.weight.numel() + attn.to_phi.bias.numel()
               + attn.ansatz.numel() + attn.log_tau.numel())


@torch.inference_mode()
def describe_architecture(base_net, meta):
    """
    Layer list for the Level-2 view. Hyper-parameters are read from the module
    objects; tensor shapes come from a real forward pass (zero image) traced
    with forward hooks.
    """
    net = __import__("copy").deepcopy(base_net)   # hook a private copy, never the shared model
    shapes = {}
    handles = []

    def shp(t):
        if isinstance(t, torch.Tensor):
            return list(t.shape)
        if isinstance(t, (tuple, list)):
            return [shp(x) for x in t if isinstance(x, torch.Tensor)] or None
        return None

    def mk(name):
        def hook(mod, args, out):
            shapes[name] = {"in": shp(args[0]) if args else None, "out": shp(out)}
        return hook

    for name, mod in net.named_modules():
        if name:
            handles.append(mod.register_forward_hook(mk(name)))
    x = torch.zeros(1, meta["in_chans"], meta["image_size"], meta["image_size"], device=config.DEVICE)
    try:
        net(x)
    finally:
        for h in handles:
            h.remove()

    pe = net.patch_embed.proj
    layers = [{
        "id": "patch_embed", "name": "Patch embedding", "type": "_PatchEmbed (Conv2d)",
        "params": _nparams(net.patch_embed),
        "hparams": {"in_channels": pe.in_channels, "out_channels": pe.out_channels,
                    "kernel_size": list(pe.kernel_size), "stride": list(pe.stride)},
        "in": shapes["patch_embed.proj"]["in"], "out": shapes["patch_embed.proj"]["out"],
        "tokens_out": shapes["patch_embed"]["out"][0] if shapes["patch_embed"]["out"] else None,
    }]
    for si, stage in enumerate(net.stages):
        for bi, blk in enumerate(stage.blocks):
            a = blk.attn
            name = f"stages.{si}.blocks.{bi}"
            layers.append({
                "id": f"s{si+1}b{bi+1}", "stage": si + 1, "block": bi + 1,
                "name": f"Stage {si+1} · Block {bi+1} ({'SW-QMSA' if blk.shift else 'W-QMSA'})",
                "type": "_QSwinBlock", "params": _nparams(blk),
                "in": shapes[name]["in"], "out": shapes[name]["out"],
                "hparams": {
                    "dim": a.dim, "num_heads": a.num_heads, "window_size": blk.ws,
                    "shift_size": blk.shift, "n_qubits": a.n_qubits,
                    "amplitudes": 2 ** a.n_qubits, "ansatz_layers": a.n_layers,
                    "topology": a.topology, "cnots_per_layer": a.n_cnots,
                    "mlp_hidden": blk.mlp[0].out_features,
                    "drop_path": float(getattr(blk.drop_path, "drop_prob", 0.0)),
                    "similarity_params": similarity_params(a),
                    "classical_qk_params": 2 * a.dim * a.dim + 2 * a.dim,
                    "tau": [round(float(t), 5) for t in torch.exp(a.log_tau).cpu()],
                },
                "sub": {
                    "norm1": {"type": "LayerNorm", "shape": list(blk.norm1.normalized_shape)},
                    "to_theta": {"type": "Linear", "in": a.to_theta.in_features, "out": a.to_theta.out_features,
                                 "io": shapes[name + ".attn.to_theta"]},
                    "to_phi": {"type": "Linear", "in": a.to_phi.in_features, "out": a.to_phi.out_features,
                               "io": shapes[name + ".attn.to_phi"]},
                    "v": {"type": "Linear", "io": shapes[name + ".attn.v"]},
                    "proj": {"type": "Linear", "io": shapes[name + ".attn.proj"]},
                    "attn": {"io": shapes[name + ".attn"]},
                    "mlp": {"type": "Linear→GELU→Linear",
                            "dims": [blk.mlp[0].in_features, blk.mlp[0].out_features, blk.mlp[3].out_features],
                            "io": shapes[name + ".mlp"]},
                },
                "entangle_pairs": nbc._qc_entangle_pairs(blk.ws, a.topology),
            })
        if stage.downsample is not None:
            name = f"stages.{si}.downsample"
            layers.append({
                "id": f"s{si+1}merge", "stage": si + 1, "name": f"Patch merging (after stage {si+1})",
                "type": "_PatchMerging", "params": _nparams(stage.downsample),
                "hparams": {"layernorm_dim": int(stage.downsample.norm.normalized_shape[0]),
                            "reduction": [stage.downsample.reduction.in_features,
                                          stage.downsample.reduction.out_features]},
                "in": shapes[name]["in"], "out": shapes[name]["out"][0] if shapes[name]["out"] else None,
            })
    layers.append({"id": "norm", "name": "Final LayerNorm", "type": "LayerNorm",
                   "params": _nparams(net.norm), "in": shapes["norm"]["in"], "out": shapes["norm"]["out"]})
    layers.append({"id": "pool", "name": "Mean over tokens", "type": "tensor.mean(dim=1) (in forward)",
                   "params": 0, "in": shapes["norm"]["out"], "out": shapes["head"]["in"]})
    layers.append({"id": "head", "name": "Classifier head", "type": "Linear",
                   "params": _nparams(net.head),
                   "hparams": {"in": net.head.in_features, "out": net.head.out_features},
                   "in": shapes["head"]["in"], "out": shapes["head"]["out"]})
    return {"layers": layers, "total_params": meta["total_params"],
            "shape_trace": "forward hooks on a real forward pass with a zero image"}
