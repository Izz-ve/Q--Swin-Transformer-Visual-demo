"""
Execution events and run control.

Every event is produced by the backend at the moment the corresponding code
actually starts / finishes (around a function call, or from a PyTorch forward
pre-hook / forward hook). Event format (one JSON object per line, NDJSON):

  {
    "run_id":   "ab12cd34",
    "seq":      17,                    # monotonically increasing
    "t_ms":     12.41,                 # ms since run start (wall clock, incl. pauses)
    "stage":    "s1b1",                # node id in the frontend graph
    "event":    "started" | "completed" | "failed" | "waiting" | "incoming" | "skipped"
                | "run_started" | "run_completed" | "run_failed" | "run_cancelled",
    "input":    {tensor metadata} | null,
    "output":   {tensor metadata} | null,
    "duration_ms": 0.83,               # compute time of this stage only (completed)
    "viz":      {...small visualisation payload...} | null,
    "error":    {"type": ..., "message": ...} | null
  }

Large tensors are never streamed. Attention matrices / circuit internals are
fetched on demand from /api/runs/<id>/attention and /api/runs/<id>/circuit.
"""
import queue
import threading
import time
import uuid

import numpy as np
import torch


class RunCancelled(Exception):
    pass


def tensor_meta(t):
    if t is None:
        return None
    if isinstance(t, (tuple, list)):
        ts = [x for x in t if isinstance(x, torch.Tensor)]
        return tensor_meta(ts[0]) if ts else None
    if isinstance(t, np.ndarray):
        a = t
        return {"kind": "ndarray", "shape": list(a.shape), "dtype": str(a.dtype), "device": "cpu (numpy)",
                "min": _f(a.min()), "max": _f(a.max()), "mean": _f(a.astype(np.float64).mean()),
                "std": _f(a.astype(np.float64).std())}
    if not isinstance(t, torch.Tensor):
        return None
    d = t.detach()
    out = {"kind": "tensor", "shape": list(d.shape), "dtype": str(d.dtype).replace("torch.", ""),
           "device": str(d.device), "numel": int(d.numel())}
    if d.is_floating_point() and d.numel():
        f = d.float()
        out.update(min=_f(f.min()), max=_f(f.max()), mean=_f(f.mean()),
                   std=_f(f.std()) if d.numel() > 1 else 0.0)
    elif d.numel():
        out.update(min=_f(d.min()), max=_f(d.max()))
    return out


def _f(x):
    v = float(x)
    return round(v, 6) if np.isfinite(v) else None


def rnd(a, nd=4):
    """Round a tensor/array to nested python lists for compact JSON."""
    if isinstance(a, torch.Tensor):
        a = a.detach().float().cpu().numpy()
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


class RunController:
    """
    Holds the event queue and the pacing / step-through state for one run.

    mode = "realtime": no pauses.
           "paced"   : the backend sleeps `pace_ms` before each major stage
                       (a presentation delay; excluded from duration_ms).
           "step"    : the backend blocks before each major stage until the
                       client calls /api/runs/<id>/step.
    """

    def __init__(self, mode="realtime", pace_ms=400, pause_at=None):
        self.run_id = uuid.uuid4().hex[:12]
        self.client = ""
        self.mode = mode
        self.pace_ms = max(0, min(int(pace_ms), 5000))
        self.q = queue.Queue()
        self.seq = 0
        self.t0 = time.perf_counter()
        self._step = threading.Event()
        self.cancelled = threading.Event()
        # Stages the UI shows. Paced/step pauses happen only before these; the other
        # stages still run (and still emit events), just without a pause in front.
        self.pause_at = set(pause_at) if pause_at else None
        self.done = threading.Event()
        self._lock = threading.Lock()

    def emit(self, stage, event, **kw):
        with self._lock:
            self.seq += 1
            ev = {"run_id": self.run_id, "seq": self.seq,
                  "t_ms": round((time.perf_counter() - self.t0) * 1000, 3),
                  "stage": stage, "event": event}
            ev.update({k: v for k, v in kw.items() if v is not None})
            self.q.put(ev)

    def gate(self, next_stage):
        """Called before a major stage starts."""
        if self.cancelled.is_set():
            raise RunCancelled()
        if self.pause_at is not None and next_stage not in self.pause_at:
            return
        if self.mode == "paced" and self.pace_ms:
            # tell the UI data is on its way to this stage (its incoming arrow turns red)
            self.emit(next_stage, "incoming")
            if self.cancelled.wait(self.pace_ms / 1000):
                raise RunCancelled()
        elif self.mode == "step":
            self.emit(next_stage, "waiting")
            self._step.clear()
            while not self._step.wait(0.25):
                if self.cancelled.is_set():
                    raise RunCancelled()
            if self.cancelled.is_set():
                raise RunCancelled()

    def step(self):
        self._step.set()

    def cancel(self):
        self.cancelled.set()
        self._step.set()
