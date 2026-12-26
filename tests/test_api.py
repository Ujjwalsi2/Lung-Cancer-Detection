import io, json
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from backend import main

client = TestClient(main.app)

def png(size=(8, 8), blank=False):
    img = Image.new("RGB", size, (0, 0, 0) if blank else (64, 64, 64))
    if not blank:
        px = img.load()
        for y in range(size[1]):
            for x in range(size[0]):
                px[x, y] = ((x * 30) % 256, (y * 30) % 256, 128)
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()

def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "app.db")
    (tmp_path / "t.keras").write_bytes(b"fixture")
    (tmp_path / "t.json").write_text(json.dumps({"version": "test", "classes": ["neg", "pos"], "preprocessing": "unit"}))

def post(data, model="t"):
    return client.post(f"/api/predict?model_id={model}", files={"file": ("a.png", data, "image/png")})

def admin():
    main.app.dependency_overrides[main.local_only] = lambda: None

def teardown_function():
    main.app.dependency_overrides.clear()

def test_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_DIR", tmp_path)
    assert client.get("/api/models").json() == []
    assert post(png()).status_code == 503

def test_invalid_and_oversize(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    assert post(b"nope").status_code == 400
    monkeypatch.setattr(main, "MAX_BYTES", 3)
    assert post(png()).status_code == 413

def test_degenerate_and_absurd_aspect(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    assert post(png(blank=True)).status_code == 400  # no visible content
    assert post(png(size=(400, 8))).status_code == 400   # implausible aspect ratio

def test_response_with_stub_model(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "load", lambda _: lambda x, training: np.array([[0.2, 0.8]]))
    body = post(png()).json()
    assert body["predicted_class"] == "pos" and body["scores"]["pos"] == 0.8
    hist = client.get("/api/history").json()
    assert len(hist) == 1 and hist[0]["predicted_class"] == "pos" and hist[0]["model_id"] == "t"
    assert set(hist[0]["scores"]) == {"neg", "pos"}

def test_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "MANIFEST", tmp_path / "manifest.csv")
    (tmp_path / "base" / "normal").mkdir(parents=True)
    (tmp_path / "base" / "normal" / "a.png").write_bytes(png())
    (tmp_path / "new" / "normal").mkdir(parents=True)
    (tmp_path / "new" / "normal" / "b.png").write_bytes(png())
    admin()
    name = client.post("/api/uploads", files={"file": ("a.png", png(), "image/png")}).json()["id"]
    s = client.get("/api/admin/stats").json()
    assert s["classes"]["normal"] == {"base": 1, "new": 1}
    assert s["uploads"] == {"pending": 1} and s["pending"] == 1
    client.post(f"/api/admin/pending/{name}?label=normal")
    s = client.get("/api/admin/stats").json()
    assert s["uploads"] == {"labeled": 1} and s["pending"] == 0

def test_contribution_needs_a_label(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    (tmp_path / "base" / "normal").mkdir(parents=True)
    admin()
    up = client.post("/api/uploads", files={"file": ("a.png", png(), "image/png")})
    name = up.json()["id"]
    assert not (tmp_path / "new").exists()
    assert client.post(f"/api/admin/pending/{name}?label=nope").status_code == 400
    assert client.post(f"/api/admin/pending/{name}?label=normal").status_code == 200
    assert (tmp_path / "new" / "normal" / f"{name}.png").is_file()

def test_manifest_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "MANIFEST", tmp_path / "manifest.csv")
    (tmp_path / "base" / "normal").mkdir(parents=True)
    admin()
    name = client.post("/api/uploads", files={"file": ("scan.png", png(), "image/png")}).json()["id"]
    rows = main.manifest_rows()
    assert rows[0]["status"] == "pending" and rows[0]["original_name"] == "scan.png"
    assert rows[0]["sha256"]
    client.post(f"/api/admin/pending/{name}?label=normal")
    rows = main.manifest_rows()
    assert rows[0]["status"] == "labeled" and rows[0]["label"] == "normal" and rows[0]["labeled_at"]
    # thumbnail was generated for labeling and removed after labeling
    assert not (tmp_path / "pending" / f"{name}.thumb.png").exists()

def test_pending_thumbnails_and_discard(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "MANIFEST", tmp_path / "manifest.csv")
    admin()
    name = client.post("/api/uploads", files={"file": ("a.png", png(), "image/png")}).json()["id"]
    assert (tmp_path / "pending" / f"{name}.thumb.png").is_file()
    r = client.get(f"/api/admin/pending/{name}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    state = client.get("/api/admin/state").json()
    assert name in state["pending"] and not any(p.endswith(".thumb") for p in state["pending"])
    assert client.delete(f"/api/admin/pending/{name}").status_code == 200
    assert main.manifest_rows()[0]["status"] == "discarded"

def test_delete_and_prune_models(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_DIR", tmp_path)
    admin()
    for mid in ("cnn-20250101-000000", "cnn-20250102-000000", "cnn-20250103-000000",
                "resnet50-20250101-000000"):
        (tmp_path / f"{mid}.keras").write_bytes(b"x")
        (tmp_path / f"{mid}.json").write_text(json.dumps(
            {"version": "v", "classes": ["a", "b"], "preprocessing": "unit"}))
    assert client.delete("/api/admin/models/nope").status_code == 404
    assert client.delete("/api/admin/models/cnn-20250101-000000").status_code == 200
    assert not (tmp_path / "cnn-20250101-000000.keras").exists()
    out = client.post("/api/admin/models/prune?keep=1").json()
    assert out["deleted"] == ["cnn-20250102-000000"]
    remaining = {m["id"] for m in client.get("/api/models").json()}
    assert remaining == {"cnn-20250103-000000", "resnet50-20250101-000000"}

def test_job_state_interrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "STATE_FILE", tmp_path / "train_state.json")
    monkeypatch.setattr(main, "job", None)
    (tmp_path / "train_state.json").write_text(json.dumps({"status": "running", "pid": 1}))
    admin()
    assert client.get("/api/admin/state").json()["status"] == "interrupted"

def test_health_reports_version_and_model_count(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    r = client.get("/api/health")
    body = r.json()
    assert body["version"] == main.__version__ and body["models_installed"] == 1
    assert r.headers["x-content-type-options"] == "nosniff"

def test_docs_served_under_api_prefix():
    assert client.get("/api/openapi.json").json()["info"]["title"] == "PulmoScan API"
    assert client.get("/api/docs").status_code == 200
