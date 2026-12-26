import csv, hashlib, io, json, logging, os, re, secrets, sqlite3, subprocess, sys, threading, uuid, warnings
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from backend import __version__
from backend.config import get_settings
from ml.core import to_array, preprocess

S = get_settings()
MODEL_DIR = Path(S.model_dir)
DATA_DIR = Path(S.data_dir)
MAX_BYTES = S.max_upload_bytes
MAX_PIXELS = S.max_pixels
KEEP_VERSIONS = S.keep_model_versions
DB_PATH = Path(S.db_path)
MANIFEST = DATA_DIR / "manifest.csv"
STATE_FILE = DATA_DIR / "train_state.json"
IMAGE_ID = re.compile(r"[0-9a-f]{32}")
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
log = logging.getLogger("api")
app = FastAPI(
    title="PulmoScan API",
    version=__version__,
    summary="Lung CT image classification for research and education. Not a medical device.",
    description="Classify lung CT slices with versioned Keras models (custom CNN, EfficientNetB0, ResNet50), "
                "keep an audit trail of predictions, and curate labelled scans for retraining.\n\n"
                "**Research use only. Outputs are model scores, not diagnoses.**",
    docs_url="/api/docs", redoc_url="/api/redoc", openapi_url="/api/openapi.json",
    openapi_tags=[{"name": "inference", "description": "Models, predictions and history"},
                  {"name": "auth", "description": "Optional Google sign-in"},
                  {"name": "admin", "description": "Labelling, dataset stats, training and model lifecycle "
                                                   "(localhost or X-Admin-Token)"}],
)
app.add_middleware(CORSMiddleware, allow_origins=S.cors_origin_list,
                   allow_methods=["GET", "POST", "DELETE"])

@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("X-Frame-Options", "DENY")
    return response
_cache, _lock = {}, threading.Lock()

class ModelInfo(BaseModel):
    id: str
    version: str
    classes: list[str]
    split_sizes: dict[str, int] | None = None
    dataset_digest: str | None = None
    test_metrics: dict | None = None

class Prediction(BaseModel):
    model_id: str
    version: str
    predicted_class: str
    scores: dict[str, float]

def fail(status, code, message):
    raise HTTPException(status, {"code": code, "message": message})

def registry():
    found = {}
    for f in MODEL_DIR.glob("*.json"):
        try:
            m = json.loads(f.read_text())
            if f.with_suffix(".keras").is_file() and len(m["classes"]) >= 2 and m["preprocessing"] in ("raw", "unit", "resnet50"):
                ModelInfo(**{**m, "id": f.stem})
                found[f.stem] = {**m, "id": f.stem}
        except (ValueError, KeyError, TypeError):
            log.warning("Bad metadata: %s", f.name)
    return found

def load(model_id):
    path = MODEL_DIR / f"{model_id}.keras"
    with _lock:  # also serializes first load
        key = (model_id, path.stat().st_mtime)
        if key not in _cache:
            from tensorflow import keras
            _cache[key] = keras.models.load_model(path, compile=False)
        return _cache[key]

# ---------- dataset provenance manifest ----------

MANIFEST_FIELDS = ["id", "sha256", "original_name", "uploaded_at", "status", "label", "labeled_at", "user"]

def manifest_rows():
    if not MANIFEST.is_file():
        return []
    with MANIFEST.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

def manifest_write(rows):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)

def manifest_add(image_id, sha, original_name, user=""):
    rows = manifest_rows()
    rows.append({"id": image_id, "sha256": sha, "original_name": original_name,
                 "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "status": "pending", "label": "", "labeled_at": "", "user": user})
    manifest_write(rows)

def manifest_set(image_id, **fields):
    rows = manifest_rows()
    for row in rows:
        if row["id"] == image_id:
            row.update(fields)
            break
    manifest_write(rows)

# ---------- prediction history ----------

@contextmanager
def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            model_id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            scores TEXT NOT NULL,
            image_sha256 TEXT NOT NULL,
            user_id INTEGER)""")
        cols = {r[1] for r in conn.execute("PRAGMA table_info(predictions)")}
        if "user_id" not in cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")
        conn.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            google_sub TEXT UNIQUE NOT NULL,
            email TEXT NOT NULL,
            name TEXT NOT NULL,
            picture TEXT,
            created_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS sessions(
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            expires_at TEXT NOT NULL)""")
        yield conn
        conn.commit()
    finally:
        conn.close()

def record_prediction(model_id, version, predicted, scores, image_sha, user_id=None):
    try:
        with db() as conn:
            conn.execute("INSERT INTO predictions(created_at, model_id, model_version, predicted_class, scores, image_sha256, user_id)"
                         " VALUES (?,?,?,?,?,?,?)",
                         (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          model_id, version, predicted, json.dumps(scores), image_sha, user_id))
    except sqlite3.Error:
        log.warning("Could not record prediction", exc_info=True)

# ---------- auth (optional Google sign-in) ----------

SESSION_DAYS = 30

def utcnow():
    return datetime.now(timezone.utc)

def current_user(request: Request):
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        return None
    token_hash = hashlib.sha256(auth[7:].encode()).hexdigest()
    with db() as conn:
        row = conn.execute(
            "SELECT u.id, u.email, u.name, u.picture FROM sessions s"
            " JOIN users u ON u.id = s.user_id"
            " WHERE s.token_hash = ? AND s.expires_at > ?",
            (token_hash, utcnow().isoformat(timespec="seconds"))).fetchone()
    if not row:
        return None
    return {"id": row[0], "email": row[1], "name": row[2], "picture": row[3]}

def optional_user(request: Request):
    try:
        return current_user(request)
    except sqlite3.Error:
        return None

class GoogleCredential(BaseModel):
    credential: str

def public_user(u):
    return {"id": u["id"], "email": u["email"], "name": u["name"], "picture": u["picture"]}

@app.get("/api/auth/config", tags=["auth"])
def auth_config():
    return {"google_client_id": S.google_client_id or None}

@app.post("/api/auth/google", tags=["auth"])
def google_signin(body: GoogleCredential):
    if not S.google_client_id:
        fail(503, "auth_disabled", "Google sign-in is not configured on this server.")
    try:
        from google.auth.transport import requests as grequests
        from google.oauth2 import id_token
        claims = id_token.verify_oauth2_token(body.credential, grequests.Request(), S.google_client_id)
        if not claims.get("email_verified", True):
            fail(401, "unverified_email", "This Google account's email is not verified.")
    except HTTPException:
        raise
    except Exception:
        fail(401, "bad_credential", "Google sign-in failed. Try again.")
    now = utcnow().isoformat(timespec="seconds")
    with db() as conn:
        conn.execute(
            "INSERT INTO users(google_sub, email, name, picture, created_at) VALUES (?,?,?,?,?)"
            " ON CONFLICT(google_sub) DO UPDATE SET email=excluded.email, name=excluded.name, picture=excluded.picture",
            (claims["sub"], claims.get("email", ""), claims.get("name", claims.get("email", "")),
             claims.get("picture"), now))
        user_id = conn.execute("SELECT id FROM users WHERE google_sub = ?", (claims["sub"],)).fetchone()[0]
        token = secrets.token_urlsafe(32)
        conn.execute("INSERT INTO sessions(token_hash, user_id, expires_at) VALUES (?,?,?)",
                     (hashlib.sha256(token.encode()).hexdigest(), user_id,
                      (utcnow() + timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")))
    return {"token": token, "user": {"id": user_id, "email": claims.get("email", ""),
                                     "name": claims.get("name", claims.get("email", "")),
                                     "picture": claims.get("picture")}}

@app.post("/api/auth/logout", tags=["auth"])
def logout(request: Request):
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        with db() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?",
                         (hashlib.sha256(auth[7:].encode()).hexdigest(),))
    return {"ok": True}

@app.get("/api/auth/me", tags=["auth"])
def me(request: Request):
    user = current_user(request)
    if not user:
        fail(401, "unauthenticated", "Sign in first.")
    return public_user(user)

# ---------- training job state ----------

def write_state(**fields):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state = {}
    if STATE_FILE.is_file():
        try:
            state = json.loads(STATE_FILE.read_text())
        except ValueError:
            pass
    state.update(fields)
    STATE_FILE.write_text(json.dumps(state, indent=2))

def job_status():
    """Reconcile the persisted state file with the live subprocess, if any."""
    if job and job.poll() is None:
        return "running"
    if STATE_FILE.is_file():
        try:
            status = json.loads(STATE_FILE.read_text()).get("status")
        except ValueError:
            status = None
        if status == "running":
            return "interrupted"  # backend restarted while training ran
        if status in ("finished", "failed"):
            return status
    return "idle"

# ---------- endpoints ----------

@app.get("/api/health", tags=["inference"])
def health():
    installed = registry()
    return {"status": "ok", "version": __version__, "inference_available": bool(installed),
            "models_installed": len(installed), "admin_token_required": bool(S.admin_token)}

@app.get("/api/models", response_model=list[ModelInfo], tags=["inference"])
def models():
    return list(registry().values())

def read_image(file):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        fail(413, "too_large", "The file is larger than the upload limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "BMP"])
            if img.width * img.height > MAX_PIXELS:
                fail(413, "too_many_pixels", "The image dimensions are too large.")
            w, h = max(img.width, img.height), min(img.width, img.height)
            if w / h > 20:
                fail(400, "invalid_image", "The image aspect ratio is not plausible for a scan.")
            img.load()
            probe = img.copy()
            probe.thumbnail((64, 64))
            if float(np.asarray(probe.convert("L")).std()) == 0.0:
                fail(400, "invalid_image", "The image has no visible content.")
            return img, data
    except HTTPException:
        raise
    except Exception:
        fail(400, "invalid_image", "Upload a readable PNG, JPEG or BMP image.")

@app.get("/api/history", tags=["inference"])
def history(request: Request, limit: int = 100):
    limit = max(1, min(limit, 500))
    if not DB_PATH.is_file():
        return []
    user = optional_user(request)
    uid = user["id"] if user else None
    with db() as conn:
        rows = conn.execute(
            "SELECT created_at, model_id, model_version, predicted_class, scores, image_sha256"
            " FROM predictions WHERE user_id IS ? ORDER BY id DESC LIMIT ?", (uid, limit)).fetchall()
    return [{"created_at": r[0], "model_id": r[1], "version": r[2], "predicted_class": r[3],
             "scores": json.loads(r[4]), "image_sha256": r[5]} for r in rows]

@app.post("/api/predict", response_model=Prediction, tags=["inference"])
def predict(request: Request, model_id: str, file: UploadFile = File(...)):
    meta = registry().get(model_id)
    if not meta:
        fail(503, "model_unavailable", "This model is not installed.")
    img, data = read_image(file)
    x = to_array(img)
    try:
        out = load(model_id)(preprocess(x[None], meta["preprocessing"]), training=False)[0]
        scores = {c: float(v) for c, v in zip(meta["classes"], out, strict=True)}
    except Exception:
        log.exception("Inference failed for %s", model_id)
        fail(503, "model_incompatible", "The model could not run. Check the server log.")
    predicted = max(scores, key=scores.get)
    user = optional_user(request)
    record_prediction(model_id, meta["version"], predicted, scores,
                      hashlib.sha256(data).hexdigest(), user["id"] if user else None)
    return Prediction(model_id=model_id, version=meta["version"], scores=scores,
                      predicted_class=predicted)

@app.post("/api/uploads", tags=["inference"])
def contribute(request: Request, file: UploadFile = File(...)):
    img, data = read_image(file)
    folder = DATA_DIR / "pending"
    folder.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex
    rgb = img.convert("RGB")
    rgb.save(folder / f"{name}.png")  # re-encoding drops file metadata
    thumb = rgb.copy()
    thumb.thumbnail((256, 256))
    thumb.save(folder / f"{name}.thumb.png")
    user = optional_user(request)
    manifest_add(name, hashlib.sha256(data).hexdigest(), file.filename or "",
                 user["email"] if user else "")
    return {"id": name}

def local_only(request: Request):
    if S.admin_token:
        token = request.headers.get("x-admin-token", "")
        if not secrets.compare_digest(token, S.admin_token):
            fail(403, "forbidden", "A valid admin token is required.")
    elif request.client.host not in ("127.0.0.1", "::1"):
        fail(403, "forbidden", "Training is only available on the server machine.")

admin = [Depends(local_only)]

def classes():
    base = DATA_DIR / "base"
    return sorted(p.name for p in base.iterdir() if p.is_dir()) if base.is_dir() else []

def pending_file(name):
    if not IMAGE_ID.fullmatch(name):
        fail(404, "not_found", "That upload no longer exists.")
    f = DATA_DIR / "pending" / f"{name}.png"
    if not f.is_file():
        fail(404, "not_found", "That upload no longer exists.")
    return f

@app.get("/api/admin/state", dependencies=admin, tags=["admin"])
def state():
    logfile = DATA_DIR / "train.log"
    if job and job.poll() is not None:
        code = job.poll()
        write_state(status="finished" if code == 0 else "failed",
                    finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    returncode=code)
    status = job_status()
    saved = {}
    if STATE_FILE.is_file():
        try:
            saved = json.loads(STATE_FILE.read_text())
        except ValueError:
            pass
    return {"classes": classes(), "pending": [f.stem for f in (DATA_DIR / "pending").glob("*.png")
                                              if not f.stem.endswith(".thumb")],
            "status": status, "started_at": saved.get("started_at"),
            "log": logfile.read_text(errors="replace")[-3000:] if logfile.is_file() else ""}

@app.get("/api/admin/pending/{name}", dependencies=admin, tags=["admin"])
def preview(name: str):
    pending_file(name)  # validates
    thumb = DATA_DIR / "pending" / f"{name}.thumb.png"
    return FileResponse(thumb if thumb.is_file() else pending_file(name))

@app.post("/api/admin/pending/{name}", dependencies=admin, tags=["admin"])
def label(name: str, label: str):
    f = pending_file(name)
    if label not in classes():
        fail(400, "bad_label", "Choose one of the training classes.")
    (DATA_DIR / "new" / label).mkdir(parents=True, exist_ok=True)
    f.rename(DATA_DIR / "new" / label / f.name)
    thumb = DATA_DIR / "pending" / f"{name}.thumb.png"
    if thumb.is_file():
        thumb.unlink()
    manifest_set(name, status="labeled", label=label,
                 labeled_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))

@app.delete("/api/admin/pending/{name}", dependencies=admin, tags=["admin"])
def discard(name: str):
    f = pending_file(name)
    f.unlink()
    thumb = DATA_DIR / "pending" / f"{name}.thumb.png"
    if thumb.is_file():
        thumb.unlink()
    manifest_set(name, status="discarded")

@app.get("/api/admin/manifest", dependencies=admin, tags=["admin"])
def manifest():
    return manifest_rows()

@app.get("/api/admin/stats", dependencies=admin, tags=["admin"])
def stats():
    counts = {c: {"base": 0, "new": 0} for c in classes()}
    for source in ("base", "new"):
        d = DATA_DIR / source
        if not d.is_dir():
            continue
        for c in counts:
            folder = d / c
            if folder.is_dir():
                counts[c][source] = sum(1 for f in folder.iterdir()
                                        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    status_counts = {}
    for row in manifest_rows():
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    pending_dir = DATA_DIR / "pending"
    pending = sum(1 for f in pending_dir.glob("*.png") if not f.stem.endswith(".thumb")) \
        if pending_dir.is_dir() else 0
    return {"classes": counts, "uploads": status_counts, "pending": pending}

_VERSION_SUFFIX = re.compile(r"-\d{8}-\d{6}$")

def family(model_id):
    return _VERSION_SUFFIX.sub("", model_id)

def model_files(model_id):
    return MODEL_DIR / f"{model_id}.keras", MODEL_DIR / f"{model_id}.json"

@app.delete("/api/admin/models/{model_id}", dependencies=admin, tags=["admin"])
def delete_model(model_id: str):
    if not MODEL_ID.fullmatch(model_id) or model_id not in registry():
        fail(404, "not_found", "That model is not installed.")
    keras_path, json_path = model_files(model_id)
    keras_path.unlink()
    json_path.unlink()
    return {"deleted": model_id}

@app.post("/api/admin/models/prune", dependencies=admin, tags=["admin"])
def prune_models(keep: int | None = None):
    """Delete older versions, keeping the newest `keep` per model family."""
    keep = keep or KEEP_VERSIONS
    groups = {}
    for model_id in registry():
        groups.setdefault(family(model_id), []).append(model_id)
    deleted = []
    for ids in groups.values():
        ids.sort(reverse=True)  # timestamp suffix sorts chronologically
        for old in ids[keep:]:
            keras_path, json_path = model_files(old)
            keras_path.unlink(missing_ok=True)
            json_path.unlink(missing_ok=True)
            deleted.append(old)
    return {"deleted": deleted, "kept": sum(min(len(v), keep) for v in groups.values())}

job = None

@app.post("/api/admin/train", dependencies=admin, tags=["admin"])
def train():
    global job
    with _lock:
        if job and job.poll() is None:
            fail(409, "busy", "Training is already running.")
        DATA_DIR.mkdir(exist_ok=True)
        with open(DATA_DIR / "train.log", "w") as out:
            job = subprocess.Popen([sys.executable, "train.py"], stdout=out, stderr=subprocess.STDOUT)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        write_state(status="running", pid=job.pid, started_at=started)
    return {"status": "running", "started_at": started}
