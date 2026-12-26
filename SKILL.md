---
name: lung-ct-classifier
description: >-
  Classify lung CT scan slices (PNG/JPEG/BMP) into the cancer-type classes of a locally
  trained model (custom CNN, EfficientNetB0, ResNet50), compare models side by side, review
  prediction history, curate labelled scans and retrain new model versions through the
  PulmoScan API. Use when the user asks to analyze, classify or batch-score lung CT images,
  compare lung-cancer classifiers, check model test metrics, label contributed scans, or
  train/prune lung CT models. Research and education only - never a diagnosis.
compatibility: >-
  Needs Python 3.11 or 3.12 with the repo requirements (TensorFlow >= 2.16) for the backend;
  the client script uses only the Python standard library. Node 22 is optional (web UI).
  Network access is needed only to install packages and download ImageNet weights on first training.
metadata:
  version: "1.1.0"
  author: Ujjwal Singh
  repository: https://github.com/Ujjwalsi2/Lung-Cancer-Detection
  category: Research & Analysis
---

# Lung CT Classifier (PulmoScan)

Run, compare and retrain lung CT image classifiers from your agent. The skill drives a local
FastAPI backend (`backend/main.py`) through a dependency-free CLI (`scripts/lungscan.py`) and
returns ranked class scores per model, with a full audit trail.

> **Safety first.** This is a research prototype, not a medical device. Every answer you give
> the user that includes model output MUST say that the scores are not a diagnosis and that a
> qualified clinician must interpret real scans. Never phrase a result as "the patient has ...".

## When to use

- "Classify these CT slices" / "What does the model say about `scan.png`?"
- "Compare EfficientNet and ResNet on this folder of images"
- "Which lung model is installed and how good is it on the test split?"
- "Label the pending uploads as adenocarcinoma" / "Retrain the models"
- "Show the last 20 predictions" / "Prune old model versions"

Do **not** use it for: non-lung or non-CT images (the model will still output a class - it
cannot say "unknown"), patient triage, or anything presented to a patient as a result.

## Quick reference

| Goal | Command (run from the repo root) |
|------|----------------------------------|
| Backend up? | `python scripts/lungscan.py health` |
| Get model weights (one-time) | `python scripts/lungscan.py setup-weights` |
| Installed models + test accuracy | `python scripts/lungscan.py models` |
| Classify images | `python scripts/lungscan.py predict a.png b.jpg` |
| Compare all models | `python scripts/lungscan.py predict a.png --model all` |
| Machine-readable output | add `--json` before the subcommand: `lungscan.py --json predict a.png` |
| Recent predictions | `python scripts/lungscan.py history --limit 20` |
| Dataset counts (admin) | `python scripts/lungscan.py stats` |
| Train and wait (admin) | `python scripts/lungscan.py train --wait` |
| Training status/log (admin) | `python scripts/lungscan.py status --log` |

Exit codes: `0` ok, `1` API error (message on stderr, JSON body with `--json`), `2` bad usage,
`3` backend unreachable.

## Workflow

### 1. Make sure the backend is running

```bash
python scripts/lungscan.py health
```

- Exit code `3` -> start it (one-time setup first if `.venv` is missing):
  ```bash
  python3.12 -m venv .venv && . .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  python -m uvicorn backend.main:app --env-file .env.example   # leave running in background
  ```
  Then re-run `health`. Docker alternative: `docker compose up --build -d` (API :8000, UI :5173).
- Different host/port -> `export LUNGSCAN_API=http://host:8000` or pass `--api`.

### 2. Check that a model is installed

```bash
python scripts/lungscan.py models
```

If none are installed, first try the published weights (one command, ~125 MB):

```bash
python scripts/lungscan.py setup-weights   # downloads .keras + .json pairs into models/
```

Then re-run `models`. If the release has no weights yet, either copy a trained pair
`models/<id>.keras` + `models/<id>.json` into `models/`, or train your own (step 5).
Report the model's `test_images` and `test_accuracy` to the user so they can judge how
much to trust it. Note the weights are trained on public research data (e.g. LC25000) -
tell the user their own scans may differ.

### 3. Classify

```bash
python scripts/lungscan.py --json predict path/to/slice1.png path/to/slice2.png --model all
```

- Inputs: PNG, JPEG or BMP, <= 10 MB, <= 25 MP, not blank, aspect ratio <= 20:1. Images are
  resized to 224x224 RGB server-side; you do not need to preprocess.
- For a folder, expand it yourself (e.g. `predict data/inbox/*.png`).
- Each result has `predicted_class`, `scores` (softmax, sums to ~1) and a `ranked` list.
- Every prediction is logged to `data/app.db` with the image SHA-256 only (no pixels stored).

### 4. Report results

Present a compact table per image: model, top class, top score, runner-up. Then add:

- When models disagree, say so explicitly instead of picking a winner.
- A top score below ~60%, or a near tie between the top two, is low confidence - say that.
- Always end with: *"Research use only - these are model scores, not a diagnosis."*

### 5. Curate data and retrain (admin)

Admin endpoints work from localhost; remotely they need `ADMIN_TOKEN` on the server and
`LUNGSCAN_ADMIN_TOKEN` in the agent's environment.

1. Base dataset lives in `data/base/<class>/*.png` (at least two classes, e.g. `normal`,
   `adenocarcinoma`, `squamous_cell_carcinoma`, `large_cell_carcinoma`).
2. Users contribute scans from the web UI ("Save this scan for future training"); they land in
   `data/pending/`. Only label scans with a **confirmed** diagnosis (e.g. pathology report) -
   never copy the model's own prediction back as a label. Labelling is done in the UI
   (Model training tab) or via `POST /api/admin/pending/{id}?label=<class>`.
3. `python scripts/lungscan.py train --wait` trains every architecture (or run
   `python train.py --models efficientnetb0 --epochs 15` directly for one model). Each run writes
   versioned artifacts `models/<arch>-<YYYYmmdd-HHMMSS>.keras/.json` with test metrics and a
   dataset digest.
4. Keep the store tidy: `POST /api/admin/models/prune?keep=5`.

See [references/API.md](references/API.md) for every endpoint, payload and error code.

## Error handling

| Error code | Meaning | What to do |
|------------|---------|------------|
| `model_unavailable` | No/unknown model id | Run `models`; train or install one |
| `invalid_image` | Unreadable, blank or absurd aspect ratio | Ask for a real CT slice (PNG/JPEG/BMP) |
| `too_large` / `too_many_pixels` | Over 10 MB / 25 MP | Downscale or export the slice again |
| `model_incompatible` | Model failed to run | TensorFlow version mismatch between training and serving; check the server log |
| `forbidden` | Admin call refused | Run on the server machine or set `LUNGSCAN_ADMIN_TOKEN` |
| `busy` | Training already running | Poll `status` |
| exit code 3 | Backend not reachable | Start it (step 1) |

## Limits you must tell the user about

- Train/val/test split is per image, not per patient, so reported metrics may be optimistic.
- No external or clinical validation. Dataset provenance is whatever the operator supplied.
- Out-of-distribution images (X-rays, MRI, photos) still receive a class with a confident score.
- Single 2D slices only; no DICOM series, volumes or nodule localisation.

## Files

- `scripts/lungscan.py` - stdlib-only CLI used by this skill (`setup-weights` pulls the
  published `.keras`/`.json` pairs from the repo's GitHub Release into `models/`)
- `references/API.md` - full REST reference
- `backend/main.py` - FastAPI service (OpenAPI docs at `/api/docs`)
- `train.py`, `ml/core.py` - training pipeline and shared preprocessing
- `frontend/` - React + Tailwind web UI
