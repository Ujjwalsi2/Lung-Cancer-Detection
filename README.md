# PulmoScan — Lung CT Research Classifier

Classify lung CT slices with versioned deep-learning models (custom CNN, EfficientNetB0, ResNet50),
compare them side by side, keep an audit trail of every prediction, and curate labelled scans to
retrain new model versions. It ships as a FastAPI backend, a React + Tailwind web UI, and an
AI-agent skill ([`SKILL.md`](SKILL.md)).

> **Research and education only.** Not a medical device. Outputs are model scores, not diagnoses.

## Features

- **Multi-model inference.** Run one model or compare every installed model on the same scan.
- **Versioned models.** Each training run writes `models/<arch>-<timestamp>.keras/.json` with test
  metrics, split sizes and a dataset digest. You can roll back, compare or prune old versions.
- **Audit trail.** Every prediction is stored in SQLite with the image's SHA-256 hash. The pixels
  are never stored.
- **Data curation.** Contributed scans go into a labelling queue, and `data/manifest.csv` records
  where each one came from.
- **Safe uploads.** The backend enforces size, pixel-count, format, aspect-ratio and blank-image checks.
- **Optional Google sign-in** gives each user their own history. Admin routes are limited to
  localhost or require an `ADMIN_TOKEN`.
- **Agent-ready.** `scripts/lungscan.py` is a standard-library-only CLI with JSON output, used by
  the bundled skill.

## Architecture

```
frontend/ (React 19 + Vite + Tailwind 4) ──/api──▶ backend/main.py (FastAPI)
                                                     ├─ models/*.keras + *.json   (registry)
scripts/lungscan.py (agent CLI) ──HTTP──────────────▶├─ data/app.db                (history, users)
                                                     ├─ data/{base,new,pending}/  (datasets)
train.py ◀── POST /api/admin/train (subprocess) ─────┘
ml/core.py — preprocessing shared by training and serving
```

## Quick start

### Docker

```bash
cp .env.example .env          # set ADMIN_TOKEN before exposing beyond localhost
docker compose up --build     # API :8000 · UI :5173 · API docs :5173/api/docs
```

### Local (Python 3.11/3.12, Node 22)

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn backend.main:app --env-file .env.example      # terminal 1
cd frontend && npm install && npm run dev                       # terminal 2
```

Open http://localhost:5173. Interactive API docs are at http://localhost:8000/api/docs.

## Data and training

```
data/base/<class>/*.png    your labelled dataset (at least two classes, e.g. normal, adenocarcinoma)
data/new/<class>/*.png     scans labelled through the UI (always go to the training split)
data/pending/              unlabelled uploads and their .thumb.png previews
data/manifest.csv          provenance: hash, filename, label, timestamps
```

Train from the **Model training** tab, or from the command line:

```bash
python train.py                                   # all architectures, 10 epochs
python train.py --models efficientnetb0 --epochs 15
```

Splits are assigned by hashing each image, so an image keeps its split as the dataset grows. The
split is per image, not per patient, so the scores may be optimistic.

To prune old versions, call `POST /api/admin/models/prune?keep=5`. To delete one version, call
`DELETE /api/admin/models/<id>`.

## Use it from an AI agent

The repo is a ready-to-use agent skill. See [`SKILL.md`](SKILL.md) for the workflow and
[`references/API.md`](references/API.md) for the full API reference.

```bash
python scripts/lungscan.py health
python scripts/lungscan.py models
python scripts/lungscan.py --json predict scan.png --model all
python scripts/lungscan.py train --wait          # admin
```

Set `LUNGSCAN_API` to point at a remote backend. Set `LUNGSCAN_ADMIN_TOKEN` when the server uses
`ADMIN_TOKEN`.

## Configuration

All settings are environment variables. See `.env.example` and the table in
[`references/API.md`](references/API.md#configuration-env). The main ones are `MODEL_DIR`,
`DATA_DIR`, `DB_PATH`, `MAX_UPLOAD_BYTES`, `CORS_ORIGINS`, `ADMIN_TOKEN` and `GOOGLE_CLIENT_ID`.

## Security

- Admin endpoints are limited to localhost unless `ADMIN_TOKEN` is set. Always set it for Docker
  or remote use.
- Do not expose the service publicly without real authentication and TLS in front of it.
- Only contribute scans you are allowed to share, and remove all patient identifiers first.

## Testing

```bash
python -m pytest               # API and CLI tests (TensorFlow is not needed, models are stubbed)
cd frontend && npm run build   # type check and production build
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| "No model is installed" | `models/` needs both `<name>.keras` and `<name>.json` |
| "Model could not run" | Train and serve with the same TensorFlow version, then check the server log |
| Status "interrupted" | The backend restarted during training. Check `data/train.log` |
| `lungscan.py` exits with code 3 | The backend is not running, or `LUNGSCAN_API` is wrong |

## Legacy script

`lung_cancer_detection.py` is the original Tkinter and matplotlib prototype for binary
classification. It is kept for reference. `train.py` replaces it.

## License

[MIT](LICENSE) for the code. Pretrained weights are provided as-is for research and educational
use only via GitHub Releases — not a medical device, not for diagnosis.
