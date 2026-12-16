"""
Raw input -> validation -> notebook preprocessing (BiomedDataset, verbatim) ->
DataLoader batch. Nothing here changes what the notebook does to an image; the
only extra step is the clearly-labelled *upload adapter*, which exists because
an uploaded file is not a MedMNIST array.
"""
import base64
import io
import threading

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import config
from notebook_code import BiomedDataset

_split_cache = {}
_split_lock = threading.Lock()


class ValidationError(Exception):
    def __init__(self, message, checks):
        super().__init__(message)
        self.checks = checks


# ---------------------------------------------------------------- raw sources

def _load_split(dataset):
    with _split_lock:
        if dataset not in _split_cache:
            d = np.load(config.split_path(dataset))
            # CELL 7: X_test as stored, y_test reshaped to 1-D
            _split_cache[dataset] = (d["X_test"], d["y_test"].reshape(-1))
        return _split_cache[dataset]


def test_split_size(dataset):
    X, _ = _load_split(dataset)
    return int(len(X))


def load_test_sample(dataset, index):
    X, y = _load_split(dataset)
    if not 0 <= index < len(X):
        raise IndexError(f"test index {index} out of range 0..{len(X)-1}")
    return X[index], int(y[index])


def thumbnail_b64(raw, scale=4):
    """PNG of a raw MedMNIST array, upscaled with nearest-neighbour for display only."""
    arr = np.asarray(raw)
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        if a.max() <= 1.0:
            a = a * 255.0
        arr = np.clip(a, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr.squeeze())
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def list_test_samples(dataset, offset=0, n=24, labels=None, cls=None):
    X, y = _load_split(dataset)
    idx = np.arange(len(X)) if cls is None else np.where(y == cls)[0]
    idx = idx[offset: offset + n]
    return {
        "total": int(len(X)),
        "samples": [{"index": int(i), "label": int(y[i]),
                     "label_name": labels[int(y[i])] if labels else None,
                     "thumb": thumbnail_b64(X[i], scale=3)} for i in idx],
    }


def decode_upload(data_url):
    b = data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url
    return Image.open(io.BytesIO(base64.b64decode(b)))


def adapt_upload(pil, channels, size):
    """
    APP-ONLY STEP (not in the notebook). Turns an arbitrary uploaded image into
    the array format the notebook's split files contain: uint8, size x size,
    HxWx3 for RGB datasets or HxW for grayscale ones.
    """
    steps = [f"decoded {pil.format or 'image'}  mode={pil.mode}  size={pil.width}x{pil.height}"]
    target_mode = "RGB" if channels == 3 else "L"
    if pil.mode != target_mode:
        pil = pil.convert(target_mode)
        steps.append(f"converted colour mode -> {target_mode}")
    if pil.size != (size, size):
        if pil.width != pil.height:
            s = min(pil.width, pil.height)
            l, t = (pil.width - s) // 2, (pil.height - s) // 2
            pil = pil.crop((l, t, l + s, t + s))
            steps.append(f"centre-cropped to square {s}x{s}")
        pil = pil.resize((size, size), Image.BICUBIC)
        steps.append(f"resized to {size}x{size} (bicubic)")
    arr = np.asarray(pil, dtype=np.uint8)
    steps.append(f"array {list(arr.shape)} uint8")
    return arr, steps


# ---------------------------------------------------------------- validation

def validate(raw, channels, size):
    arr = np.asarray(raw)
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        return ok

    chk("array dimensions", arr.ndim in (2, 3), f"ndim={arr.ndim} (expect 2 for grayscale or 3 for HWC)")
    if arr.ndim in (2, 3):
        chk("spatial size", arr.shape[0] == size and arr.shape[1] == size,
            f"{arr.shape[0]}x{arr.shape[1]} (model built for {size}x{size})")
        got_c = arr.shape[-1] if arr.ndim == 3 else 1   # CELL 7 channel rule
        chk("channels", got_c == channels, f"{got_c} (model expects {channels})")
    chk("numeric dtype", np.issubdtype(arr.dtype, np.number), str(arr.dtype))
    if np.issubdtype(arr.dtype, np.number):
        finite = bool(np.isfinite(arr).all())
        chk("finite values", finite, "all finite" if finite else "NaN/Inf present")
        mn, mx = float(arr.min()), float(arr.max())
        chk("value range", mn >= 0 and mx <= 255, f"[{mn:g}, {mx:g}] (expect within [0, 255])")
    failed = [c for c in checks if not c["ok"]]
    if failed:
        raise ValidationError("; ".join(f"{c['check']}: {c['detail']}" for c in failed), checks)
    return checks


# ---------------------------------------------------------------- notebook steps

def preprocess(raw, label):
    """
    Exactly CELL 9: BiomedDataset(images, labels, augment=False) for evaluation
    (test_dataset uses augment=False). Returns (dataset, image_tensor, label_tensor, trace).
    The trace re-states, for display, which branches __getitem__ took for this input.
    """
    images = np.asarray(raw)[None, ...]
    labels = np.asarray([label if label is not None else 0])
    ds = BiomedDataset(images, labels, augment=False)
    img_t, lbl_t = ds[0]

    as_float = images[0].astype(np.float32)
    trace = [
        {"op": "image.astype(np.float32)", "out": f"{list(as_float.shape)} float32  max={as_float.max():.4g}"},
        {"op": "if image.max() > 1.0: image = image / 255.0",
         "out": "applied (/255)" if as_float.max() > 1.0 else "skipped (already ≤ 1)"},
        {"op": "HW -> 1HW" if as_float.ndim == 2 else "np.transpose(image, (2, 0, 1))  HWC -> CHW",
         "out": f"{list(img_t.shape)}"},
        {"op": "torch.tensor(image, dtype=torch.float32)", "out": f"{list(img_t.shape)} {img_t.dtype}"},
        {"op": "augment=False (test set) -> no flips", "out": "unchanged"},
    ]
    return ds, img_t, lbl_t, trace


def make_loader(ds):
    """
    CELL 9 test_loader settings (shuffle=False, pin_memory if CUDA), but with
    batch_size=1 / num_workers=0 because one image is classified at a time.
    QSwin has no BatchNorm and runs in eval mode, so each sample's output does
    not depend on what else is in the batch.
    """
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                      pin_memory=torch.cuda.is_available())
