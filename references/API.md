# PulmoScan REST API reference

Base URL: `http://127.0.0.1:8000` (override with `LUNGSCAN_API`). Interactive docs are served by
the backend at `/api/docs` (Swagger UI) and `/api/redoc`; the schema is at `/api/openapi.json`.

All errors share one shape:

```json
{ "detail": { "code": "invalid_image", "message": "Upload a readable PNG, JPEG or BMP image." } }
```

## Inference

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/health` | `{status, version, inference_available, models_installed, admin_token_required}` |
| GET | `/api/models` | Installed models (see *Model metadata*) |
| POST | `/api/predict?model_id=<id>` | Multipart field `file`; returns a *Prediction* |
| GET | `/api/history?limit=100` | Latest predictions (1-500), newest first; per signed-in user when `Authorization: Bearer` is sent |
| POST | `/api/uploads` | Multipart field `file`; stores the scan in `data/pending/` for labelling, returns `{id}` |

### Prediction

```json
{
  "model_id": "efficientnetb0-20250301-101500",
  "version": "20250301-101500",
  "predicted_class": "adenocarcinoma",
  "scores": { "adenocarcinoma": 0.81, "large_cell_carcinoma": 0.06, "normal": 0.04, "squamous_cell_carcinoma": 0.09 }
}
```

### Model metadata (`models/<id>.json`)

```json
{
  "version": "20250301-101500",
  "classes": ["adenocarcinoma", "large_cell_carcinoma", "normal", "squamous_cell_carcinoma"],
  "preprocessing": "raw | unit | resnet50",
  "dataset_digest": "sha256 of all training image hashes",
  "split_sizes": { "train": 700, "val": 150, "test": 150 },
  "test_metrics": { "per_class": { "...sklearn classification_report...": {} }, "confusion_matrix": [[0]] }
}
```

A model is listed only when both `<id>.keras` and `<id>.json` exist, there are at least two
classes, and `preprocessing` is one of the known modes.

### Upload validation

| Check | Error |
|-------|-------|
| > `MAX_UPLOAD_BYTES` (10 MB) | 413 `too_large` |
| > `MAX_PIXELS` (25 MP) | 413 `too_many_pixels` |
| Not PNG/JPEG/BMP or corrupt | 400 `invalid_image` |
| Aspect ratio > 20:1 or no visible content | 400 `invalid_image` |

## Auth (optional)

Enabled when `GOOGLE_CLIENT_ID` is set.

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/auth/config` | `{google_client_id}` |
| POST | `/api/auth/google` | Body `{credential}` (Google ID token) -> `{token, user}` (30-day session) |
| GET | `/api/auth/me` | Current user, 401 `unauthenticated` otherwise |
| POST | `/api/auth/logout` | Revokes the bearer session |

## Admin

Allowed from `127.0.0.1`/`::1` only, unless `ADMIN_TOKEN` is set on the server - then every call
needs header `X-Admin-Token: <token>` (403 `forbidden` otherwise).

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/state` | `{classes, pending[], status, started_at, log}`; status is `idle`, `running`, `finished`, `failed` or `interrupted` |
| GET | `/api/admin/stats` | Per-class counts `{base, new}`, manifest status counts, pending count |
| GET | `/api/admin/manifest` | Provenance rows: `id, sha256, original_name, uploaded_at, status, label, labeled_at, user` |
| GET | `/api/admin/pending/{id}` | PNG thumbnail of a pending upload |
| POST | `/api/admin/pending/{id}?label=<class>` | Move to `data/new/<class>/` (400 `bad_label` if not a base class) |
| DELETE | `/api/admin/pending/{id}` | Discard an upload |
| POST | `/api/admin/train` | Start `train.py` in the background -> `{status, started_at}`; 409 `busy` if running |
| DELETE | `/api/admin/models/{id}` | Delete one model version |
| POST | `/api/admin/models/prune?keep=5` | Keep the newest N versions per architecture -> `{deleted[], kept}` |

## Configuration (`.env`)

| Variable | Default | Notes |
|----------|---------|-------|
| `MODEL_DIR` | `models` | Where `.keras` + `.json` pairs live |
| `DATA_DIR` | `data` | `base/`, `new/`, `pending/`, `manifest.csv`, `train.log` |
| `DB_PATH` | `data/app.db` | SQLite prediction history, users, sessions |
| `MAX_UPLOAD_BYTES` | `10485760` | |
| `MAX_PIXELS` | `25000000` | |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated |
| `KEEP_MODEL_VERSIONS` | `5` | Default for prune |
| `ADMIN_TOKEN` | empty | Required for Docker/remote admin use |
| `GOOGLE_CLIENT_ID` | empty | Enables Google sign-in |
