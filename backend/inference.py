"""
Runs the real pipeline for one image and reports what actually happens.

Instrumentation is done only with PyTorch forward pre-hooks / forward hooks,
which observe module inputs and outputs without changing them (verified in
tests/test_parity.py: hooked and un-hooked logits are bit-identical).

Quantum-attention internals (correlator C, C/tau, bias, logits, softmax
weights, encoding angles, circuit state) are recomputed on demand from the
exact window tokens the attention module received, using the module's own
parameters and the notebook's own helper functions — the same approach as the
notebook's CELL 20 capture_scores(). Each recomputation is checked against the
module's real output and the residual is reported to the UI.
"""
import collections
import copy
import math
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

import config
import notebook_code as nbc
import preprocessing as pp
import results as res
from model import get_model
from pipeline_events import RunCancelled, rnd, tensor_meta

_RUNS = collections.OrderedDict()     # run_id -> capture (kept for detail requests)
_RUNS_LOCK = threading.Lock()
_MAX_RUNS = 64                        # older captures are released (each is a few hundred KB)


def _sync():
    if config.DEVICE.type == "cuda":
        torch.cuda.synchronize()


def _store(run_id, cap):
    with _RUNS_LOCK:
        _RUNS[run_id] = cap
        while len(_RUNS) > _MAX_RUNS:
            _RUNS.popitem(last=False)


def get_capture(run_id):
    with _RUNS_LOCK:
        cap = _RUNS.get(run_id)
    if cap is None:
        raise KeyError(f"run {run_id} not found (only the last {_MAX_RUNS} runs are kept)")
    return cap


def token_norm_map(x, H, W):
    """(1, H*W, C) tokens -> (H, W) L2 norm per token."""
    return rnd(x[0].float().norm(dim=-1).view(H, W), 3)


# ======================================================================= RUN

def run_pipeline(ctl, dataset, variant, source, entangle=True):
    """
    source = {"type": "test", "index": int}  or  {"type": "upload", "image": dataURL}
    Emits events into ctl; returns nothing. Always ends with run_completed /
    run_failed / run_cancelled.
    """
    cap = {"dataset": dataset, "variant": variant, "blocks": {}}
    _store(ctl.run_id, cap)      # registered now so block details are available while the run is still going
    stage = "setup"
    try:
        ctl.emit("run", "run_started", info={"dataset": dataset, "variant": variant, "entangle": bool(entangle),
                                             "mode": ctl.mode, "source": source.get("type")})
        base_net, meta = get_model(dataset, variant)
        # Each run hooks its own copy (same weights, ~4 MB), so simultaneous visitors
        # never see each other's hooks or wait on each other's paused runs.
        net = copy.deepcopy(base_net).eval()
        cap["meta"] = {k: meta[k] for k in ("weights", "weights_note", "labels", "num_classes", "in_chans")}
        cap["entangle"] = bool(entangle)
        if not entangle:
            # Experiment: remove every CNOT in all quantum blocks of THIS run's copy
            # (_correlator loops over range(self.n_cnots)). Same as the notebook's
            # CELL 20 f9 ablation. The shared model is untouched.
            for st in net.stages:
                for blk in st.blocks:
                    blk.attn.n_cnots = 0
        labels = meta["labels"] or [f"class {i}" for i in range(meta["num_classes"])]
        C, S = meta["in_chans"], meta["image_size"]

        # ------------------------------------------------ 1. raw input
        stage = "raw_input"
        ctl.gate(stage)
        ctl.emit(stage, "started")
        t = time.perf_counter()
        label = None
        pil = None
        if source.get("type") == "test":
            idx = int(source["index"])
            raw, label = pp.load_test_sample(dataset, idx)
            desc = f"X_test[{idx}] from {config.DATASET_CONFIG[dataset][0]}"
        elif source.get("type") == "upload":
            pil = pp.decode_upload(source["image"])
            raw = np.asarray(pil)
            desc = f"uploaded file ({pil.format or 'image'}, {pil.width}x{pil.height}, mode {pil.mode})"
        else:
            raise ValueError("source.type must be 'test' or 'upload'")
        ctl.emit(stage, "completed", output=tensor_meta(np.asarray(raw)),
                 duration_ms=_ms(t),
                 viz={"description": desc, "thumb": pp.thumbnail_b64(raw, 4) if np.asarray(raw).ndim in (2, 3) else None,
                      "true_label": label, "true_label_name": labels[label] if label is not None else None})

        # ------------------------------------------------ 1b. upload adapter (app-only)
        if pil is not None:
            stage = "adapter"
            ctl.gate(stage)
            ctl.emit(stage, "started", input=tensor_meta(raw))
            t = time.perf_counter()
            raw, steps = pp.adapt_upload(pil, C, S)
            ctl.emit(stage, "completed", output=tensor_meta(raw), duration_ms=_ms(t),
                     viz={"steps": steps, "thumb": pp.thumbnail_b64(raw, 4),
                          "note": "App-only step: not part of the notebook pipeline."})
        else:
            ctl.emit("adapter", "skipped", viz={"note": "Test-split array is already in notebook format."})

        # ------------------------------------------------ 2. validation
        stage = "validation"
        ctl.gate(stage)
        ctl.emit(stage, "started", input=tensor_meta(raw))
        t = time.perf_counter()
        try:
            checks = pp.validate(raw, C, S)
        except pp.ValidationError as e:
            ctl.emit(stage, "failed", error={"type": "ValidationError", "message": str(e)},
                     viz={"checks": e.checks})
            raise _Handled()
        ctl.emit(stage, "completed", duration_ms=_ms(t), viz={"checks": checks})

        # ------------------------------------------------ 3. preprocessing (CELL 9 __getitem__)
        stage = "preprocess"
        ctl.gate(stage)
        ctl.emit(stage, "started", input=tensor_meta(raw))
        t = time.perf_counter()
        ds, img_t, _, trace = pp.preprocess(raw, label)
        ctl.emit(stage, "completed", input=tensor_meta(raw), output=tensor_meta(img_t), duration_ms=_ms(t),
                 viz={"trace": trace, "channels": rnd(img_t, 3),
                      "channel_stats": [{"min": float(c.min()), "max": float(c.max()), "mean": round(float(c.mean()), 4)}
                                        for c in img_t]})

        # ------------------------------------------------ 4. dataset
        stage = "dataset"
        ctl.gate(stage)
        ctl.emit(stage, "started")
        t = time.perf_counter()
        n = len(ds)
        ctl.emit(stage, "completed", output=tensor_meta(img_t), duration_ms=_ms(t),
                 viz={"class": "BiomedDataset", "len": n, "augment": ds.augment,
                      "item": "(image float32 CHW, label long)"})

        # ------------------------------------------------ 5. dataloader + device
        stage = "dataloader"
        ctl.gate(stage)
        ctl.emit(stage, "started")
        t = time.perf_counter()
        loader = pp.make_loader(ds)
        imgs, _lbls = next(iter(loader))
        imgs = imgs.to(config.DEVICE, non_blocking=True)    # CELL 15
        _sync()
        ctl.emit(stage, "completed", output=tensor_meta(imgs), duration_ms=_ms(t),
                 viz={"batch_size": loader.batch_size, "shuffle": False, "num_workers": loader.num_workers,
                      "pin_memory": loader.pin_memory, "device": str(config.DEVICE),
                      "notebook_batch_size": config.NOTEBOOK_TEST_BATCH})

        # ------------------------------------------------ 6. model (hooked)
        stage = "model"
        ctl.emit(stage, "started", input=tensor_meta(imgs))
        t_model = time.perf_counter()
        with torch.inference_mode():                     # CELL 15 uses no_grad; inference_mode is stricter
            handles, state = _install_hooks(net, ctl, cap)
            try:
                logits = net(imgs)
                _sync()
            finally:
                for h in handles:
                    h.remove()
        if state.get("error"):
            raise state["error"]
        ctl.emit(stage, "completed", output=tensor_meta(logits), duration_ms=_ms(t_model))

        # ------------------------------------------------ 7. softmax (CELL 15)
        stage = "softmax"
        ctl.gate(stage)
        ctl.emit(stage, "started", input=tensor_meta(logits))
        t = time.perf_counter()
        probs = F.softmax(logits, dim=1)
        ctl.emit(stage, "completed", output=tensor_meta(probs), duration_ms=_ms(t),
                 viz={"logits": rnd(logits[0], 5), "probs": rnd(probs[0], 6), "labels": labels})

        # ------------------------------------------------ 8. prediction (argmax)
        stage = "prediction"
        ctl.gate(stage)
        ctl.emit(stage, "started", input=tensor_meta(probs))
        t = time.perf_counter()
        pred = int(probs.argmax(dim=1).item())
        out = {"pred": pred, "pred_name": labels[pred], "confidence": round(float(probs[0, pred]), 6),
               "true_label": label, "true_label_name": labels[label] if label is not None else None,
               "correct": (pred == label) if label is not None else None,
               "weights": meta["weights"]}
        cap["prediction"] = out
        ctl.emit(stage, "completed", duration_ms=_ms(t), viz=out)

        # ------------------------------------------------ 9. evaluation context
        stage = "evaluation"
        ctl.gate(stage)
        ctl.emit(stage, "started")
        t = time.perf_counter()
        saved = res.saved_metrics(dataset, variant)
        ck = meta.get("checkpoint_meta")
        match, ident = res.same_run(dataset, variant, ck) if meta["weights"] != "random" else (None, None)
        if meta["weights"] == "random":
            note = ("Saved metrics belong to a trained model from the notebook, "
                    "not to the randomly initialised model executing now.")
        elif match:
            note = "Saved metrics of the checkpoint being executed (same best epoch and validation loss)."
        elif match is False:
            note = (f"These saved metrics come from a different training run ({ident['source']}: best epoch "
                    f"{ident['best_epoch']}, validation loss {ident['best_val_loss']}) than the checkpoint being "
                    f"executed (best epoch {ck.get('best_epoch')}, validation loss {round(float(ck['best_val_loss']), 6)}). "
                    "Put this checkpoint's own _results.json next to it to show its metrics.")
        else:
            note = ("Saved metrics from the notebook. Nothing records which training run they came from, so it "
                    "can't be confirmed that they belong to this checkpoint. Its own _results.json would settle it.")
        ctl.emit(stage, "completed", duration_ms=_ms(t), viz={
            "this_sample": {"correct": out["correct"], "true_label_name": out["true_label_name"]},
            "saved_metrics": saved, "same_run": match, "note": note})

        ctl.emit("run", "run_completed", viz={"prediction": out})
    except _Handled:
        ctl.emit("run", "run_failed", error={"stage": stage, "message": "stopped at failed stage"})
    except RunCancelled:
        ctl.emit("run", "run_cancelled")
    except Exception as e:  # report on the node where it happened
        ctl.emit(stage if stage != "model" else cap.get("_active_stage", "model"), "failed",
                 error={"type": type(e).__name__, "message": str(e)})
        ctl.emit("run", "run_failed", error={"stage": stage, "type": type(e).__name__, "message": str(e)})
    finally:
        ctl.done.set()


class _Handled(Exception):
    pass


def _ms(t):
    return round((time.perf_counter() - t) * 1000, 3)


# ======================================================================= HOOKS

def _install_hooks(net, ctl, cap):
    handles, state, stamps = [], {}, {}

    def guard(fn):
        def wrapped(*a, **k):
            try:
                return fn(*a, **k)
            except RunCancelled:
                raise
            except Exception as e:  # never let instrumentation hide behind the model
                state["error"] = e
                raise
        return wrapped

    def major_pre(sid, extra=None):
        @guard
        def hook(mod, args):
            ctl.gate(sid)
            cap["_active_stage"] = sid
            ctl.emit(sid, "started", input=tensor_meta(args[0]),
                     viz=extra(args) if extra else None)
            _sync()
            stamps[sid] = time.perf_counter()
        return hook

    def done(sid, mod_out, viz=None, inp=None):
        _sync()
        ctl.emit(sid, "completed", input=tensor_meta(inp) if inp is not None else None,
                 output=tensor_meta(mod_out), duration_ms=_ms(stamps.get(sid, time.perf_counter())), viz=viz)

    # patch embedding --------------------------------------------------------
    pe_conv = {}
    handles.append(net.patch_embed.register_forward_pre_hook(major_pre("patch_embed")))
    handles.append(net.patch_embed.proj.register_forward_hook(
        lambda m, a, o: pe_conv.__setitem__("out", o.detach())))

    @guard
    def pe_done(mod, args, out):
        tokens, H, W = out
        conv = pe_conv["out"][0]                              # (96, 7, 7)
        done("patch_embed", tokens, inp=args[0], viz={
            "H": H, "W": W, "patch": net.patch_embed.proj.kernel_size[0],
            "conv_out_shape": list(pe_conv["out"].shape),
            "feature_maps": rnd(conv[:16], 3), "token_norm": token_norm_map(tokens, H, W)})
    handles.append(net.patch_embed.register_forward_hook(pe_done))

    # blocks -----------------------------------------------------------------
    for si, stage in enumerate(net.stages):
        for bi, blk in enumerate(stage.blocks):
            sid = f"s{si+1}b{bi+1}"
            bstore = {"stage_idx": si, "block_idx": bi, "ws": blk.ws, "shift": blk.shift}
            cap["blocks"][sid] = bstore

            def blk_extra(args, bstore=bstore):
                bstore["H"], bstore["W"] = int(args[1]), int(args[2])
                return {"H": bstore["H"], "W": bstore["W"], "shift": bstore["shift"], "window": bstore["ws"]}
            handles.append(blk.register_forward_pre_hook(major_pre(sid, blk_extra)))

            @guard
            def blk_done(mod, args, out, sid=sid, bstore=bstore):
                x_in, H, W = args
                done(sid, out, viz={
                    "H": H, "W": W, "token_norm": token_norm_map(out, H, W),
                    "delta_norm": rnd((out - x_in)[0].float().norm(dim=-1).view(H, W), 3),
                    "n_windows": int(bstore["windows"].shape[0]) if "windows" in bstore else None})
            handles.append(blk.register_forward_hook(blk_done))

            # attention sub-stages (no gating: they are inside the block) -------
            a = blk.attn

            @guard
            def attn_pre(mod, args, kwargs, sid=sid, bstore=bstore):
                w = args[0]
                m = kwargs.get("mask", args[1] if len(args) > 1 else None)
                bstore["windows"] = w.detach().cpu()
                bstore["mask"] = None if m is None else m.detach().cpu()
                ctl.emit(sid + ".attn", "started", input=tensor_meta(w),
                         viz={"masked": m is not None})
                stamps[sid + ".attn"] = time.perf_counter()
            handles.append(a.register_forward_pre_hook(attn_pre, with_kwargs=True))

            @guard
            def angles_pre(mod, args, sid=sid):
                ctl.emit(sid + ".angles", "started", input=tensor_meta(args[0]))
                stamps[sid + ".angles"] = time.perf_counter()
            handles.append(a.to_theta.register_forward_pre_hook(angles_pre))

            @guard
            def theta_done(mod, args, out, bstore=bstore):
                bstore["_theta_lin"] = tensor_meta(out)
            handles.append(a.to_theta.register_forward_hook(theta_done))

            @guard
            def phi_done(mod, args, out, sid=sid, bstore=bstore):
                done(sid + ".angles", out, viz={"to_theta_out": bstore.pop("_theta_lin", None),
                                                "to_phi_out": tensor_meta(out),
                                                "mapping": "angle = π · tanh(Linear(x))"})
                ctl.emit(sid + ".circuit", "started")
                stamps[sid + ".circuit"] = time.perf_counter()
            handles.append(a.to_phi.register_forward_hook(phi_done))

            @guard
            def v_pre(mod, args, sid=sid, a=a):
                _sync()
                ctl.emit(sid + ".circuit", "completed",
                         duration_ms=_ms(stamps[sid + ".circuit"]),
                         viz={"circuits_simulated": int(args[0].shape[0]) * a.num_heads,
                              "qubits": a.n_qubits, "amplitudes": 2 ** a.n_qubits,
                              "covers": "state-vector simulation → C = ⟨ZZ⟩−⟨Z⟩⟨Z⟩ → C/τ → +bias → +mask → softmax"})
                ctl.emit(sid + ".value", "started", input=tensor_meta(args[0]))
                stamps[sid + ".value"] = time.perf_counter()
            handles.append(a.v.register_forward_pre_hook(v_pre))
            handles.append(a.v.register_forward_hook(guard(
                lambda m, ar, o, sid=sid: done(sid + ".value", o))))

            @guard
            def proj_pre(mod, args, sid=sid):
                ctl.emit(sid + ".aggregate", "started", input=tensor_meta(args[0]))
                stamps[sid + ".aggregate"] = time.perf_counter()
            handles.append(a.proj.register_forward_pre_hook(proj_pre))
            handles.append(a.proj.register_forward_hook(guard(
                lambda m, ar, o, sid=sid: done(sid + ".aggregate", o))))

            @guard
            def attn_done(mod, args, out, sid=sid, bstore=bstore):
                bstore["attn_out"] = out.detach().cpu()
                done(sid + ".attn", out)
            handles.append(a.register_forward_hook(attn_done))

        if stage.downsample is not None:
            mid = f"s{si+1}merge"
            handles.append(stage.downsample.register_forward_pre_hook(major_pre(mid)))

            @guard
            def merge_done(mod, args, out, mid=mid):
                x, H, W = out
                done(mid, x, inp=args[0], viz={"H": H, "W": W, "token_norm": token_norm_map(x, H, W),
                                               "in_hw": [int(args[1]), int(args[2])]})
            handles.append(stage.downsample.register_forward_hook(merge_done))

    # head -------------------------------------------------------------------
    handles.append(net.norm.register_forward_pre_hook(major_pre("norm")))

    @guard
    def norm_done(mod, args, out):
        done("norm", out)
        ctl.emit("pool", "started", input=tensor_meta(out))
        stamps["pool"] = time.perf_counter()
    handles.append(net.norm.register_forward_hook(norm_done))

    @guard
    def head_pre(mod, args):
        # the mean over tokens happens in forward() between norm and head:
        # its result is exactly the head's input.
        pooled = args[0]
        done("pool", pooled, viz={"vector": rnd(pooled[0], 4)})
        ctl.gate("head")
        cap["_active_stage"] = "head"
        ctl.emit("head", "started", input=tensor_meta(pooled))
        stamps["head"] = time.perf_counter()
    handles.append(net.head.register_forward_pre_hook(head_pre))
    handles.append(net.head.register_forward_hook(guard(
        lambda m, a, o: done("head", o, viz={"logits": rnd(o[0], 5)}))))
    return handles, state


# ======================================================================= DETAILS

def window_grid(bstore):
    """(window, token) -> (row, col) in the block's real token grid, or None for padding.
    Generalises CELL 20 _window_to_grid()."""
    H, W, ws, shift = bstore["H"], bstore["W"], bstore["ws"], bstore["shift"]
    Hp, Wp = H + (ws - H % ws) % ws, W + (ws - W % ws) % ws
    nwr, nwc = Hp // ws, Wp // ws
    grid = []
    for w in range(nwr * nwc):
        wr, wc = divmod(w, nwc)
        toks = []
        for tk in range(ws * ws):
            tr, tc = divmod(tk, ws)
            r, c = wr * ws + tr, wc * ws + tc
            R, Cc = (r + shift) % Hp, (c + shift) % Wp
            toks.append([R, Cc] if (R < H and Cc < W) else None)
        grid.append(toks)
    return {"H": H, "W": W, "Hp": Hp, "Wp": Wp, "windows_per_side": [nwr, nwc], "tokens": grid}


def _attn_module(net, bstore, entangle=True):
    a = net.stages[bstore["stage_idx"]].blocks[bstore["block_idx"]].attn
    if not entangle:              # the run had its CNOTs removed: recompute with the same circuit
        a = copy.deepcopy(a)
        a.n_cnots = 0
    return a


@torch.inference_mode()
def attention_internals(run_id, block_id):
    cap = get_capture(run_id)
    if block_id not in cap["blocks"] or "windows" not in cap["blocks"][block_id]:
        raise KeyError(f"no captured attention for block {block_id}")
    b = cap["blocks"][block_id]
    net, _ = get_model(cap["dataset"], cap["variant"])
    a = _attn_module(net, b, cap.get("entangle", True))
    w = b["windows"].to(config.DEVICE)
    B_, N, Cdim = w.shape
    H = a.num_heads

    # --- identical to the forward pass of _QuantumWindowAttention (CELL 12Q) ---
    theta = math.pi * torch.tanh(a.to_theta(w))
    phi = math.pi * torch.tanh(a.to_phi(w))
    theta_h = theta.permute(0, 2, 1).reshape(B_ * H, N)
    phi_h = phi.permute(0, 2, 1).reshape(B_ * H, N)
    ans = a.ansatz.unsqueeze(0).expand(B_, H, a.n_layers, a.n_qubits).reshape(B_ * H, a.n_layers, a.n_qubits)
    corr = a._correlator(theta_h, phi_h, ans).view(B_, H, N, N)
    tau = torch.exp(a.log_tau)
    scaled = corr / tau.view(1, H, 1, 1)
    bias = a.rel_pos_bias[a.rel_idx.view(-1)].view(N, N, -1).permute(2, 0, 1)
    logits = scaled + bias.unsqueeze(0)
    mask = b["mask"]
    if mask is not None:
        m = mask.to(config.DEVICE)
        nW = m.shape[0]
        logits_m = (logits.view(B_ // nW, nW, H, N, N) + m.unsqueeze(1).unsqueeze(0)).view(-1, H, N, N)
    else:
        logits_m = logits
    attn = F.softmax(logits_m, dim=-1)
    v = a.v(w).reshape(B_, N, H, Cdim // H).permute(0, 2, 1, 3)
    out = a.proj((attn @ v).transpose(1, 2).reshape(B_, N, Cdim))
    check = float((out.cpu() - b["attn_out"]).abs().max())

    ent = -(attn.clamp_min(1e-12).log() * attn).sum(-1).mean(-1)     # (B_, H) mean row entropy (nats)
    masked = None
    if mask is not None:
        nW = mask.shape[0]
        masked = (mask.view(1, nW, N, N).expand(B_ // nW, nW, N, N).reshape(B_, N, N) != 0).tolist()

    return {
        "block": block_id, "n_windows": B_, "heads": H, "tokens": N,
        "shift": b["shift"], "window_size": b["ws"], "grid": window_grid(b),
        "theta": rnd(theta.permute(0, 2, 1), 4),        # (B_, H, N)
        "phi": rnd(phi.permute(0, 2, 1), 4),
        "corr": rnd(corr, 5), "scaled": rnd(scaled, 4), "bias": rnd(bias, 4),
        "logits": rnd(logits, 4), "masked": masked, "attn": rnd(attn, 5),
        "tau": rnd(tau, 5), "entropy": rnd(ent, 4), "max_entropy": round(math.log(N), 4),
        "symmetry_max_abs": float((corr - corr.transpose(-1, -2)).abs().max()),
        "recompute_check_max_abs_diff": check,
        "method": "recomputed from captured window tokens with the module's own weights (CELL 20 capture_scores)",
    }


def _simulate(a, theta, phi, w, use_cnots=True):
    """Same gate sequence as _QuantumWindowAttention._correlator, returning the state."""
    n = a.n_qubits
    M = theta.shape[0]
    state = torch.zeros(M, 2 ** n, dtype=torch.complex64, device=theta.device)
    state[:, 0] = 1.0
    for q in range(n):
        state = nbc._qc_apply_1q(state, nbc._qc_ry(theta[:, q]), q, n)
        state = nbc._qc_apply_1q(state, nbc._qc_rz(phi[:, q]), q, n)
    for l in range(a.n_layers):
        for q in range(n):
            state = nbc._qc_apply_1q(state, nbc._qc_ry(w[:, l, q]), q, n)
        if use_cnots:
            for p in range(a.n_cnots):
                state = state[:, a.cnot_perms[p]]
    return state


def _corr_from_state(a, state):
    prob = state.real ** 2 + state.imag ** 2
    z = prob @ a.signs
    zz = (prob @ a.sign_pairs).view(-1, a.n_qubits, a.n_qubits)
    return prob, z, zz - z.unsqueeze(2) * z.unsqueeze(1)


def _qubit_entropy(state, q, n):
    s = state.view(2 ** (n - q - 1), 2, 2 ** q)
    rho = torch.einsum("hal,hbl->ab", s, s.conj())
    ev = torch.linalg.eigvalsh(rho).real.clamp(0, 1)
    ev = ev[ev > 1e-12]
    return float(-(ev * torch.log2(ev)).sum())


@torch.inference_mode()
def circuit_internals(run_id, block_id, window, head):
    cap = get_capture(run_id)
    b = cap["blocks"].get(block_id)
    if not b or "windows" not in b:
        raise KeyError(f"no captured attention for block {block_id}")
    net, _ = get_model(cap["dataset"], cap["variant"])
    ent = cap.get("entangle", True)
    a = _attn_module(net, b, ent)
    w = b["windows"].to(config.DEVICE)
    if not 0 <= window < w.shape[0]:
        raise IndexError(f"window {window} out of range 0..{w.shape[0]-1}")
    if not 0 <= head < a.num_heads:
        raise IndexError(f"head {head} out of range 0..{a.num_heads-1}")
    n = a.n_qubits

    xw = w[window:window + 1]
    theta = (math.pi * torch.tanh(a.to_theta(xw)))[0, :, head].unsqueeze(0)   # (1, n)
    phi = (math.pi * torch.tanh(a.to_phi(xw)))[0, :, head].unsqueeze(0)
    ans = a.ansatz[head].unsqueeze(0)                                          # (1, L, n)

    state = _simulate(a, theta, phi, ans)
    prob, z, corr = _corr_from_state(a, state)
    ref = a._correlator(theta, phi, ans)          # the module's own function
    check = float((ref - corr).abs().max())
    _, _, corr0 = _corr_from_state(a, _simulate(a, theta, phi, ans, use_cnots=False))

    p = prob[0]
    top = torch.topk(p, 12)
    st = state[0]
    tau = float(torch.exp(a.log_tau[head]))
    off = ~torch.eye(n, dtype=torch.bool, device=corr.device)
    return {
        "block": block_id, "window": window, "head": head, "n_qubits": n, "layers": a.n_layers,
        "topology": a.topology, "pairs": nbc._qc_entangle_pairs(b["ws"], a.topology) if ent else [],
        "entangle": ent, "all_pairs": nbc._qc_entangle_pairs(b["ws"], a.topology),
        "theta": rnd(theta[0], 5), "phi": rnd(phi[0], 5), "ansatz": rnd(ans[0], 5),
        "tau": round(tau, 6),
        "probs": rnd(p, 6), "z": rnd(z[0], 5), "corr": rnd(corr[0], 5), "scaled": rnd(corr[0] / tau, 4),
        "corr_without_cnots": rnd(corr0[0], 6),
        "max_offdiag_with_cnots": float(corr[0][off].abs().max()),
        "max_offdiag_without_cnots": float(corr0[0][off].abs().max()),
        "qubit_entropy_bits": [round(_qubit_entropy(st, q, n), 5) for q in range(n)],
        "top_states": [{"index": int(i), "bits": "".join(str((int(i) >> q) & 1) for q in range(n)),
                        "p": round(float(v), 6)} for v, i in zip(top.values, top.indices)],
        "grid": window_grid(b)["tokens"][window],
        "check_vs_module_correlator_max_abs_diff": check,
        "bit_order": "bits string lists qubit 1..9 left to right (qubit q = bit q of the basis index)",
    }
