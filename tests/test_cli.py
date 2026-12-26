import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lungscan
from tests.test_api import client, fixture, png
from backend import main


class TestClientAdapter(lungscan.Client):
    """Routes CLI calls through FastAPI's TestClient instead of the network."""
    def call(self, method, path, params=None, file=None, admin=False):
        files = {"file": (file.name, file.read_bytes(), "image/png")} if file else None
        r = client.request(method, path, params=params, files=files)
        if r.status_code >= 400:
            d = r.json()["detail"]
            raise lungscan.ApiError(r.status_code, d["code"], d["message"])
        return r.json()


def run(monkeypatch, capsys, *argv):
    monkeypatch.setattr(lungscan, "Client", TestClientAdapter)
    code = lungscan.main(list(argv))
    return code, capsys.readouterr()


def test_cli_predict_json(tmp_path, monkeypatch, capsys):
    fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "load", lambda _: lambda x, training: np.array([[0.3, 0.7]]))
    img = tmp_path / "scan.png"
    img.write_bytes(png())
    code, out = run(monkeypatch, capsys, "--json", "predict", str(img), "--model", "all")
    assert code == 0
    body = json.loads(out.out)
    assert body["results"][0]["ranked"][0] == {"class": "pos", "score": 0.7}
    assert "not a diagnosis" in body["disclaimer"]


def test_cli_unknown_model_and_bad_file(tmp_path, monkeypatch, capsys):
    fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(main, "load", lambda _: lambda x, training: np.array([[0.9, 0.1]]))
    img = tmp_path / "scan.png"
    img.write_bytes(png())
    code, out = run(monkeypatch, capsys, "predict", str(img), "--model", "nope")
    assert code == 1 and "model_unavailable" in out.err
    code, out = run(monkeypatch, capsys, "predict", str(img))
    assert code == 0 and "-> " in out.out
    bad = tmp_path / "x.png"
    bad.write_bytes(b"nope")
    code, out = run(monkeypatch, capsys, "predict", str(bad))
    assert code == 1 and "invalid_image" in out.err


def test_cli_unreachable(capsys):
    assert lungscan.main(["--api", "http://127.0.0.1:9", "health"]) == 3


def test_setup_weights(tmp_path, monkeypatch, capsys):
    assets = [
        {"name": "m-1.keras", "size": 100, "browser_download_url": "https://x/m-1.keras"},
        {"name": "m-1.json", "size": 10, "browser_download_url": "https://x/m-1.json"},
        {"name": "notes.txt", "size": 5, "browser_download_url": "https://x/notes.txt"},
    ]
    monkeypatch.setattr(lungscan, "gh_api", lambda path: {"tag_name": "weights-v1", "assets": assets})
    monkeypatch.setattr(lungscan, "download",
                        lambda url, dest: Path(dest).write_bytes(b"x"))
    code, out = run(monkeypatch, capsys, "setup-weights", "--models-dir", str(tmp_path))
    assert code == 0
    assert (tmp_path / "m-1.keras").is_file() and (tmp_path / "m-1.json").is_file()
    assert not (tmp_path / "notes.txt").exists()
    assert "1 model(s) installed" in out.out
    # second run skips existing files
    code, out = run(monkeypatch, capsys, "setup-weights", "--models-dir", str(tmp_path))
    assert code == 0 and "skip m-1.keras" in out.out


def test_setup_weights_no_release(tmp_path, monkeypatch, capsys):
    def boom(path):
        raise lungscan.ApiError(404, "Not Found", "nf")
    monkeypatch.setattr(lungscan, "gh_api", boom)
    code, out = run(monkeypatch, capsys, "setup-weights", "--models-dir", str(tmp_path))
    assert code == 1 and "no_release" in out.err
