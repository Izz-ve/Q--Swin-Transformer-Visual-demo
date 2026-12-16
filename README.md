# QuGEN

*IIT (ISM) Dhanbad · IIT (BHU) Varanasi · IIT Roorkee*

An interactive pipeline visualizer (QSwin Explorer) for the **Quantum Swin Transformer (QSwin)** in
`original_notebook.ipynb`, with a results-only comparison against the notebook's classical models
(U-Net, Attention U-Net, ViT, Swin).

- **Pipeline:** written for a general audience (e.g. school students). Image → QSwin (split into patches →
  quantum blocks 1–4 → decision) → probabilities → prediction → how good is it? Every highlight, shape, timing
  and value comes from a backend event raised while the code actually runs. The preparation steps (checks,
  ÷255, batching), patch merging, the final LayerNorm and the token average still run; they are shown inside the
  node they belong to (image, the arrow from block 2 to block 3, decision) rather than as separate boxes, and Paced/Step mode
  only pauses at the visible boxes.
- **Picture boxes:** each box in the pipeline shows what it does to the image instead of text: the image
  cut into 7 × 7 patches (with the first feature maps of the real run), each quantum block's windows drawn on
  the image (shifted for blocks 2 and 4, coarser for blocks 3 and 4, exactly as `_SwinBlock.forward` pads and
  rolls them) next to the 9 qubits and their CNOT links (ring or grid, animated while the block runs, crossed
  out when entanglement is off), the patches averaged into scores, the probability bars, the answer, and
  right/wrong plus the saved test accuracy. After a run, each block's image is tinted by its real token map.
  Hover a box for a one-line description; click it for the full explanation (`components/NodeVisual.jsx`).
- **Quantum attention:** for each block, window and head you can see the encoding angles, the simulated
  9-qubit circuit, basis-state probabilities, ⟨Z⟩, per-qubit entanglement, the correlator C, C/τ, the
  position bias, the logits (with the shift mask) and the softmax weights.
- **Interactive quantum, inside the pipeline:**
  - *Quantum entanglement On / Off* (Execution panel): an Off run really executes the model with every CNOT
    removed in all four quantum blocks (on that run's own copy; the notebook's CELL 20 f9 ablation). The
    quantum blocks are tagged "CNOTs off", and the prediction panels compare the same image with and without.
- **Figures from the project slides:** the side panels explain each step with figures cropped from
  `Quantum_CNN-Based_Biomedical_Image_Classification.pptx` (methodology, patches, windows, shifted windows,
  angle encoding, ring / grid entanglement, measurement, attention, merging). They live in
  `frontend/public/explain/`; click one to enlarge it.
- **High-resolution uploads:** upload e.g. a 224 × 224 image. The model receives it shrunk to 28 × 28 (shown
  small in the Image panel), while the Image box, the Image panel and the Prediction panel show the original.
- **Header:** the QuGEN title, an animated strip of 7 qubits in layered glass cubes (a pulse travels from left
  to right and lights each qubit; still when the system asks for reduced motion), and the institute logos.
  Static layer: `tools/make_strip.py`; animation: `components/QubitStrip.jsx`. Decorative only.
- **Architecture:** a layer table read from the PyTorch modules, plus a diagram of how a token moves through
  a quantum block.
- **Model comparison:** model size first (QSwin has 15% fewer parameters than classical Swin, and its quantum
  circuits score patch pairs with 6,138 parameters instead of 185,472), then the saved test metrics for all six
  models. Parameter counts are computed from the notebook's own model definitions. Nothing on that page is executed.

---

## Trained weights

Trained checkpoints for **all five datasets × both variants** (QSwin-ring and QSwin-grid) are included, in the
layout CELL 13 writes, e.g.:

```
model_artifacts/BloodMNIST/QSwin-ring_Classifier/bloodmnist_qswin-ring_best.pth
model_artifacts/PneumoniaMNIST/QSwin-grid_Classifier/pneumoniamnist_qswin-grid_best.pth
```

Each one is loaded strictly into the CELL 12Q constructor with the class count and channel count stored in the file
(Blood 8 classes RGB, Breast 2 grey, Derma 7 RGB, Pneumonia 2 grey, Retina 5 RGB).

Weights are chosen per dataset and variant (`WEIGHTS_MODE` in `backend/config.py`, or `QSWIN_WEIGHTS`):

- **auto** (default): the checkpoint when its file exists, otherwise random weights (`torch.manual_seed(42)`).
  The weights badge, banner and prediction panels say which one is running. With the included files every
  dataset and variant runs trained.
- **trained** (`run.bat --trained` / `./run.sh --trained`): checkpoints only; a missing file is an error.
- **random** (`--random`): random weights everywhere.

To add more, drop files into the same layout (the one CELL 13 writes) and restart; nothing needs renaming.
These files from your Drive folder `MyDrive/QCNN_Thesis` complete each dataset (BloodMNIST shown):

| File | Put it in | What it adds |
|---|---|---|
| `bloodmnist_70_30_split.npz` | `model_artifacts/BloodMNIST/` | the test-set image picker (with the correct answer for each image) |
| `bloodmnist_qswin-ring_results.json` / `..._grid_results.json` | next to each checkpoint | that checkpoint's own test metrics |
| `bloodmnist_qswin-ring_predictions.npz` / `..._history.csv` | next to each checkpoint | confusion matrix, training curve, and the parity test |

**Which run the saved metrics belong to.** The notebook's saved outputs record the training run (best epoch and
validation loss) only for QSwin-ring on BloodMNIST, and the included checkpoint is from a different run (checkpoint:
best epoch 28, validation loss 0.397201; notebook log: best epoch 29, validation loss 0.403052). For the other nine
checkpoints the notebook has only an accuracy figure, with nothing to tie it to a run. So the app compares best epoch
and validation loss and, when they differ or can't be checked, says so and greys out the accuracy ring instead of
presenting the notebook's accuracy as the checkpoint's score. Each checkpoint's own `_results.json` fixes that. Then check the app against the notebook:

```bash
cd backend
python verify_against_notebook.py BloodMNIST QSwin-ring    # needs the split .npz and predictions.npz
python -m pytest -q tests                                  # the 10 checkpoint parity tests run when those files exist
```

Checkpoints are loaded with `load_state_dict(strict=True)` into the exact constructor call from CELL 12Q /
CELL 20, so any architecture mismatch fails loudly instead of being silently patched.
`model_artifacts/README.md` lists every optional file and what it enables.

---

## Run it on your computer

Needs **Python 3.10+** only. The frontend is prebuilt in `frontend/dist`.

| | First time | After that |
|---|---|---|
| **Windows** | extract the zip, then double-click `run.bat` | same |
| **macOS** | double-click `run.command` (first time: right-click › Open › Open) | same |
| **Linux** | `./run.sh` | same |

The first launch creates a `.venv` and installs Flask and PyTorch (a few minutes). The browser then opens
**http://127.0.0.1:5000** (on a Mac **http://127.0.0.1:5050**, because macOS keeps port 5000 for AirPlay).
Keep the terminal window open while using the app; close it to stop.

On a Mac:
- **Python:** install Python 3.12 from https://www.python.org/downloads/ if `python3` isn't there (or is older than 3.9).
- **Apple Silicon (M1–M4):** nothing else to do.
- **Intel Mac:** PyTorch's last release for Intel Macs is 2.2.2, and it needs Python 3.12 or older. The launcher
  installs that version (with NumPy 1.x) automatically and tells you if your Python is too new.
- If macOS says `run.command` "can't be opened", right-click it › **Open** › **Open** once. Or, in Terminal:
  `cd` into the folder and run `bash run.sh`.

On Windows the launcher finds Python from python.org, the `py` launcher, or Anaconda / Miniconda in their usual
folders. If it can't, it says so and keeps the window open: open **Anaconda Prompt**, `cd` into the project
folder and run `run.bat` there.

Options (both scripts): `--trained` / `--random` force the weights (see above), and `--lan` makes the app
reachable from other devices on the same Wi-Fi at `http://<your-laptop-ip>:5000` (`:5050` on a Mac) (the address is printed at
startup; allow it through the firewall if asked).

Manual equivalent:

```bash
cd backend
pip install -r requirements.txt
python app.py                         # HOST=0.0.0.0 / PORT=8080 env vars change the address
```

Frontend development (only needed to change the UI): `cd frontend && npm install && npm run dev`
(http://localhost:5173, proxies `/api` to :5000), then `npm run build` to refresh `frontend/dist`.

## Host it

### Share it from one computer to everyone on the same Wi-Fi

- **Mac:** double-click `run-lan.command`. **Windows:** double-click `run-lan.bat`. **Linux:** `./run.sh --lan`.
- The terminal prints the address to give out, e.g. `http://192.168.1.23:5050`. Anyone on the same network
  opens it in a browser (phones and tablets too); nothing to install on their side.
- When macOS asks whether Python may accept incoming connections, click **Allow**; when Windows Firewall asks,
  allow it on **Private networks**.
- On a Mac the launcher keeps the computer awake while it serves (`caffeinate`). Keep it plugged in with the
  lid open.
- **Campus, hotel and guest Wi-Fi often block devices from reaching each other** ("client isolation"). If
  others can't open the address, put everyone on a network you control: a phone hotspot or a small travel router.
- Tested with 40 simultaneous visitors each running the pipeline: all completed (slowest 8 s instead of 3 s,
  on a 2-core machine). Each visitor's run is independent.

**For a live event, run it on the presenting laptop** (`run.bat` / `./run.sh`). Nothing depends on venue
Wi-Fi, and the model is small: a full forward pass takes well under a second on CPU, so no GPU is needed.
Add `--lan` if the audience should open it on their own devices over the same network.

To give it a public URL, use the included `Dockerfile` (CPU PyTorch). Give it **at least 1 GB of RAM**: with all ten
checkpoints loaded the server peaks at about 600 MB. CPU hardly matters (one full run takes well under 0.1 s on a
single core).

```bash
docker build -t qugen .                                  # checkpoints where present, random elsewhere
docker build -t qugen --build-arg WEIGHTS=random .       # random weights everywhere
docker run -p 7860:7860 qugen                            # http://localhost:7860
```

**Recommended always-on host: Fly.io** (about $6–9 a month for one always-on machine with 1 GB; a card is
required). `fly.toml` is included and keeps exactly one machine running at all times. No Docker needed on your
computer; Fly.io builds the image on its side.

1. Install flyctl. Windows (PowerShell): `iwr https://fly.io/install.ps1 -useb | iex`;
   macOS / Linux: `curl -L https://fly.io/install.sh | sh`.
2. `fly auth signup` (or `fly auth login`).
3. In the project folder: `fly apps create qugen-yourname` and put that name on the `app = ...` line of `fly.toml`
   (change `primary_region` too if your visitors aren't near Mumbai).
4. `fly deploy --ha=false` (`--ha=false` = one machine; the app keeps runs in that machine's memory).
5. Your link: **https://qugen-yourname.fly.dev**. Redeploy after changes with the same command.
   `fly logs` shows the server output; `fly scale count 1` fixes it if a second machine ever appears.

**Not Vercel (or other serverless functions).** The app needs one long-running server process: a run streams its
events for as long as it lasts, step mode waits between clicks, and the attention/circuit panels read data the run
left in memory. Serverless functions start a fresh, short-lived instance per request, so those features would break.
Flask vs FastAPI makes no difference here; the hosting model is what matters.

**Temporary public link from your laptop:** with the app running, `cloudflared tunnel --url http://localhost:5000`
(`:5050` on a Mac)
(Cloudflare's free quick tunnel) prints an https address anyone can open while the laptop stays on.

**Hugging Face Spaces** runs this image as a Docker Space (Docker Spaces now need a paid plan):

1. Create a Space → SDK **Docker**.
2. Push this project to the Space's git repo, and put this header at the very top of `README.md`:
   ```yaml
   ---
   title: QuGEN
   sdk: docker
   app_port: 7860
   ---
   ```
3. Track binary files with Git LFS before committing them: `git lfs track "*.pth" "*.npz" "*.png"`.

The same image runs on Render (a paid instance with 1 GB+; the free and Starter instances have 512 MB), Railway, Fly.io,
Google Cloud Run (set minimum and maximum instances to 1) or any VM. Keep these settings:

- **Exactly one worker process** (already set in the Dockerfile). Runs, step-mode pauses and captured
  attention live in that process's memory; threads handle several visitors at once.
- **No request timeout on `/api/run`.** Events are streamed, and step mode keeps the stream open while you
  pause. Behind your own nginx, turn off proxy buffering (the app already sends `X-Accel-Buffering: no`).
- Several visitors can run the pipeline at the same time. Each run hooks its own copy of the model, and a new
  run only cancels the previous run from the same browser tab.
- The app has no login. Anyone with the URL can run the model and see the figures and results. The
  checkpoints and test images in `model_artifacts/` are not served for download.

## Using it

1. Pick a dataset and variant (`QSwin-grid` / `QSwin-ring`) in the top bar. The five datasets are the ones
   QSwin was run on in the notebook.
2. Choose a test image (requires the split `.npz`) or upload one.
3. Choose how to run:
   - **Paced:** the backend waits before each stage so people can follow along. Waits are excluded from timings.
   - **Step:** the backend stops before each stage until you click **Run next stage**.
   - **Full speed:** no waits.
4. Click any node. Quantum blocks open the window/head explorer; **Widen panel** gives the matrices and the
   circuit more room.

---

## How it works

```
 React (Vite)                                  Flask                                PyTorch
 ─────────────                                 ─────                                ───────
 InputPanel ── POST /api/run ───────────────▶  RunController (thread) ──────────▶  notebook preprocessing
                                                 │                                  QSwinTransformerClassifier
 PipelineGraph ◀── NDJSON event stream ◀──────── │◀── forward pre-hooks / hooks ◀── (verbatim notebook code)
 NodeDetails  ── GET /api/runs/<id>/attention ─▶ recompute from captured window tokens
              ── GET /api/runs/<id>/circuit ───▶ re-simulate one window × head circuit
 ComparisonView ─ GET /api/results ────────────▶ results.json / notebook outputs (read only)
```

**Faithful by construction.**

- `tools/extract_from_notebook.py` copies `BiomedDataset` (CELL 9), the model classes (CELL 10) and the QSwin
  code (CELL 12Q) **verbatim** into `backend/notebook_code.py` using Python's AST. A test checks the copy
  against the notebook. The same script parses the notebook's saved outputs (accuracy table, final metrics,
  classification report, training log, label names, training setup) into
  `backend/notebook_artifacts/notebook_results.json`, and exports the notebook's figures.
- Instrumentation is done only with PyTorch forward hooks. A test confirms hooked and un-hooked logits are
  bit-identical.
- Quantum internals are recomputed from the exact window tokens each attention module received, using the
  module's own weights and helper functions (the method of the notebook's CELL 20 `capture_scores`). Each
  response reports the residual against the module's real output, currently **0**.
- Events are emitted when stages actually start and finish. The *paced* and *step* modes pause the real
  execution; they don't replay a recording.

**Event format** (one JSON object per line):

```json
{"run_id": "8b1ac631", "seq": 17, "t_ms": 12.41, "stage": "s1b1", "event": "completed",
 "input":  {"shape": [1, 49, 96], "dtype": "float32", "device": "cpu", "min": -1.8, "max": 2.0, "mean": -0.1, "std": 0.55},
 "output": {"shape": [1, 49, 96], "...": "..."},
 "duration_ms": 27.6, "viz": {"token_norm": [[...]], "delta_norm": [[...]]}}
```

`event` is one of `started`, `completed`, `failed`, `waiting` (step mode), `incoming` (paced mode: the backend is
pausing before this stage), `skipped`, plus `run_started`, `run_completed`,
`run_failed` and `run_cancelled`. Sub-stage ids such as `s1b1.angles`, `s1b1.circuit`, `s1b1.value` and
`s1b1.aggregate` track progress inside the attention module. Large tensors are never streamed.

### Where the app differs from the notebook, and why

| Difference | Why | Effect on results |
|---|---|---|
| **Upload adapter** (crop, resize, colour mode) | An uploaded file isn't a MedMNIST array | Only for uploads; part of the Image step, and the Image panel says what was resized. Test-split images skip it. |
| Batch size 1 instead of 128 | One image is classified at a time | None: QSwin has no BatchNorm and runs in `eval()`. A test checks the batch-1 path against the batch-128 path. |
| `torch.inference_mode()` instead of `no_grad()` | Recommended for inference | None |
| The "Circuit → softmax" sub-stage spans several operations | The correlator, τ, bias, mask and softmax are not separate modules, so they can't be hooked without editing the model | Timing granularity only |

### Comparison data

The notebook's saved outputs contain test **accuracy** for all six models on all eight datasets, and the full
metric set, per-class report and training log for **QSwin-ring on BloodMNIST** (the run saved in the notebook).
Everything else shows as **N/A** until the `*_results.json` / `*_predictions.npz` / `*_history.csv` files are
in `model_artifacts/`. They are picked up automatically, and each value's tooltip shows its source file.

---

## Project layout

```
backend/
  app.py                     Flask API and static hosting
  config.py                  paths, device, ★ WEIGHTS_MODE (auto / trained / random) ★
  model.py                   builds and loads QSwin once; architecture description
  preprocessing.py           raw sources, upload adapter, validation, BiomedDataset + DataLoader
  inference.py               instrumented run, hooks, attention/circuit internals
  pipeline_events.py         event format, run control (paced / step / cancel)
  results.py                 saved results for the comparison view
  notebook_code.py           AUTO-GENERATED verbatim notebook code
  notebook_artifacts/        values and figures extracted from the notebook outputs
  verify_against_notebook.py full test-split comparison with predictions.npz
  tests/test_parity.py
frontend/src/
  App.jsx, useRun.js, api.js, stages.js, theme.css
  components/ PipelineGraph, PipelineNode, NodeDetails, BlockInspector, CircuitView,
              InputPanel, PredictionPanel, ArchitectureView, ComparisonView, Explain (slide figures), NodeVisual (box pictures), QubitStrip (header),
              EntangleCompare, InflowParticles + inflowRender + inflowWorker (decorative data-inflow layer, drawn in a Web Worker), common
frontend/public/explain/     figures cropped from the project slides
tools/extract_from_notebook.py, tools/make_strip.py
model_artifacts/             put the Drive folder contents here
run.sh / run.command / run.bat  one-click local launch (Linux / macOS / Windows)
run-lan.command / run-lan.bat  macOS / Windows: start and share on the local network
fly.toml                     Fly.io deployment (one always-on machine)
frontend/public/iit_logos.png  institute logos for the banner
Dockerfile                   container for hosting
original_notebook.ipynb      unchanged
```

If the notebook changes, regenerate with `python tools/extract_from_notebook.py original_notebook.ipynb`.
