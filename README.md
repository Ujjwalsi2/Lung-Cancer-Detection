# Lung image classifier (research only, not for diagnosis)

## Setup (Windows PowerShell, Python 3.11 or 3.12, Node 22)
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    cd frontend; npm install; cd ..

## Data
    data\base\<cancer type>\*.png    your labelled dataset, including a `normal` folder
    data\new\<cancer type>\*.png     filled when you label uploads
    data\manifest.csv                provenance log: every upload's hash, filename, label, timestamps
    data\pending\                    unlabeled uploads (+ .thumb.png previews for the labeling UI)

Train from the Model training tab, or run `python train.py`. New scans go to the training split only,
so they never enter the test set. The split is per image, not per patient, so scores may be optimistic.

Each training run writes versioned artifacts (`<model>-<timestamp>.keras/.json`) into `models/`, so old
versions stay available for comparison and rollback. Prune old versions from the admin API
(`POST /api/admin/models/prune?keep=5`) or delete one with `DELETE /api/admin/models/<id>`.

Every prediction is recorded in `data/app.db` (SQLite) and shown on the History tab — the image itself
is not stored, only a SHA-256 hash of the upload. `data/manifest.csv` tracks each contributed scan
through pending → labeled/discarded.

The training tab is restricted to localhost by default. For Docker or remote use, set `ADMIN_TOKEN`
in `.env`; the UI will then ask for the token once and send it as `X-Admin-Token`.
Do not expose this service publicly without putting it behind real auth and TLS.

## Docker
    docker compose up --build      # API on :8000, web on :5173
    # set ADMIN_TOKEN in .env before deploying anywhere reachable

## Run locally (two terminals)
    python -m uvicorn backend.main:app --env-file .env.example
    cd frontend; npm run dev
Open http://localhost:5173

## Test
    python -m pytest
    cd frontend; npm run build

## Troubleshooting
- "No model is installed": `models` needs both `<name>.keras` and `<name>.json`.
- "Model could not run": use the same TensorFlow version for training and serving; see the server log.
- Status "interrupted": the backend restarted while training was running; check `data\train.log`.
