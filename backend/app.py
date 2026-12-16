"""
Flask API for the QSwin pipeline visualizer.

  GET  /api/config                       device, weights mode, datasets, availability
  GET  /api/architecture?dataset=&variant=
  GET  /api/samples?dataset=&offset=&n=&cls=
  POST /api/run                          streams NDJSON execution events
  POST /api/runs/<id>/step               release one stage (step mode)
  POST /api/runs/<id>/cancel
  GET  /api/runs/<id>/attention?block=
  GET  /api/runs/<id>/circuit?block=&window=&head=
  GET  /api/results                      saved comparison results
  GET  /api/figures/<file>               figures embedded in the notebook outputs
  GET  /                                 built frontend (frontend/dist), if present
"""
import json
import time
import os
import sys
import threading
import traceback

import torch
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config                      # noqa: E402
import inference                   # noqa: E402
import model as mdl                # noqa: E402
import preprocessing as pp         # noqa: E402
import results                     # noqa: E402
from pipeline_events import RunController  # noqa: E402

DIST = os.path.join(config.PROJECT_ROOT, "frontend", "dist")
app = Flask(__name__, static_folder=None)

_active = {}            # run_id -> RunController
_active_lock = threading.Lock()


def _err(msg, code=400):
    return jsonify({"error": msg}), code


@app.after_request
def cors(resp):          # handy when running the Vite dev server on another port
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.get("/api/config")
def api_config():
    nb = results._nb()
    ds = []
    for d in config.QSWIN_DATASETS:
        info = mdl.dataset_info(d)
        ds.append({**info, "variants": {v: mdl.weights_status(d, v) for v in config.QSWIN_VARIANTS}})
    return jsonify({
        "device": str(config.DEVICE), "cuda": torch.cuda.is_available(),
        "torch": torch.__version__, "base_dir": config.BASE_DIR,
        "use_random_weights": config.USE_RANDOM_WEIGHTS, "weights_mode": config.WEIGHTS_MODE,
        "datasets": ds, "variants": config.QSWIN_VARIANTS,
        "training_config": nb.get("training_config"),
        "qswin_printout": nb.get("qswin_printout"),
        "switch_instructions": "Copy the Drive folder QCNN_Thesis into model_artifacts/ (or set QSWIN_BASE_DIR) "
                               "and restart: each dataset with a checkpoint then uses it automatically. See backend/config.py.",
    })


@app.get("/api/architecture")
def api_architecture():
    d, v = request.args.get("dataset"), request.args.get("variant")
    try:
        net, meta = mdl.get_model(d, v)
        arch = mdl.describe_architecture(net, meta)
        return jsonify({**arch, "meta": {k: meta[k] for k in meta if k != "labels"}, "labels": meta["labels"]})
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}", 500)


@app.get("/api/samples")
def api_samples():
    d = request.args.get("dataset")
    if d not in config.QSWIN_DATASETS:
        return _err("unknown dataset")
    if not os.path.exists(config.split_path(d)):
        return jsonify({"available": False, "expected_path": config.split_path(d)})
    cls = request.args.get("cls")
    info = mdl.dataset_info(d)
    out = pp.list_test_samples(d, int(request.args.get("offset", 0)), min(int(request.args.get("n", 24)), 96),
                               info["labels"], int(cls) if cls not in (None, "") else None)
    return jsonify({"available": True, **out})


@app.post("/api/run")
def api_run():
    body = request.get_json(force=True)
    d, v = body.get("dataset"), body.get("variant")
    if d not in config.QSWIN_DATASETS or v not in config.QSWIN_VARIANTS:
        return _err("dataset / variant not supported")
    pause_at = body.get("pause_at")
    ctl = RunController(mode=body.get("mode", "realtime"), pace_ms=body.get("pace_ms", 400),
                        pause_at=[str(x) for x in pause_at] if isinstance(pause_at, list) else None)
    ctl.client = str(body.get("client", ""))[:64]

    # a new run from the same browser tab supersedes that tab's previous run; other visitors are untouched
    with _active_lock:
        for other in list(_active.values()):
            if ctl.client and other.client == ctl.client:
                other.cancel()
        _active[ctl.run_id] = ctl

    th = threading.Thread(target=inference.run_pipeline,
                          args=(ctl, d, v, body.get("source", {}), body.get("entangle", True) is not False), daemon=True)
    th.start()

    def gen():
        last = time.monotonic()
        try:
            while True:
                try:
                    ev = ctl.q.get(timeout=0.5)
                except Exception:
                    if ctl.done.is_set() and ctl.q.empty():
                        break
                    # keep-alive while step mode waits: hosting proxies close streams that stay silent
                    # (the client ignores blank lines)
                    if time.monotonic() - last > 15:
                        last = time.monotonic()
                        yield "\n"
                    continue
                last = time.monotonic()
                yield json.dumps(ev) + "\n"
        except GeneratorExit:      # client went away
            ctl.cancel()
            raise
        finally:
            with _active_lock:
                _active.pop(ctl.run_id, None)

    return Response(stream_with_context(gen()), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/runs/<run_id>/step")
def api_step(run_id):
    ctl = _active.get(run_id)
    if not ctl:
        return _err("run not active", 404)
    ctl.step()
    return jsonify({"ok": True})


@app.post("/api/runs/<run_id>/cancel")
def api_cancel(run_id):
    ctl = _active.get(run_id)
    if ctl:
        ctl.cancel()
    return jsonify({"ok": True})


@app.get("/api/runs/<run_id>/attention")
def api_attention(run_id):
    try:
        return jsonify(inference.attention_internals(run_id, request.args.get("block")))
    except KeyError as e:
        return _err(str(e), 404)
    except Exception as e:
        traceback.print_exc()
        return _err(f"{type(e).__name__}: {e}", 500)


@app.get("/api/runs/<run_id>/circuit")
def api_circuit(run_id):
    try:
        return jsonify(inference.circuit_internals(
            run_id, request.args.get("block"), int(request.args.get("window", 0)), int(request.args.get("head", 0))))
    except (KeyError, IndexError) as e:
        return _err(str(e), 404)
    except Exception as e:
        traceback.print_exc()
        return _err(f"{type(e).__name__}: {e}", 500)


@app.get("/api/results")
def api_results():
    return jsonify(results.comparison())


@app.get("/api/figures/<path:fname>")
def api_figure(fname):
    return send_from_directory(results.FIG_DIR, fname)


@app.get("/")
@app.get("/<path:path>")
def frontend(path="index.html"):
    if not os.path.isdir(DIST):
        return ("Frontend not built. Run `npm install && npm run build` in frontend/, "
                "or use `npm run dev` (http://localhost:5173)."), 200
    if path and os.path.exists(os.path.join(DIST, path)):
        return send_from_directory(DIST, path)
    return send_from_directory(DIST, "index.html")


def _warm_up():
    """Build every QSwin variant once at startup so the first visitor doesn't wait."""
    for d in config.QSWIN_DATASETS:
        for v in config.QSWIN_VARIANTS:
            try:
                net, meta = mdl.get_model(d, v)
                with torch.inference_mode():
                    net(torch.zeros(1, meta["in_chans"], meta["image_size"], meta["image_size"], device=config.DEVICE))
            except Exception as e:   # e.g. a checkpoint missing for one pair: reported when it is used
                print(f"warm-up skipped {d}/{v}: {e}")


threading.Thread(target=_warm_up, daemon=True).start()


def _lan_ip():
    """This computer's address on the local network (no traffic is sent)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


if __name__ == "__main__":
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", 5000))
    print(f"Device: {config.DEVICE} | weights: {config.WEIGHTS_MODE} | BASE_DIR: {config.BASE_DIR}")
    if host == "0.0.0.0":
        ip = _lan_ip()
        line = f"http://{ip}:{port}" if ip else f"http://<this computer's IP address>:{port}"
        print("\n" + "=" * 64)
        print("  Sharing on the local network. Others on the same Wi-Fi open:")
        print(f"      {line}")
        print("  On this computer:  http://127.0.0.1:%d" % port)
        print("=" * 64 + "\n", flush=True)
    app.run(host=host, port=port, threaded=True, debug=False)
