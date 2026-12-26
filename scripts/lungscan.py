#!/usr/bin/env python3
"""Command-line client for the PulmoScan API, built for AI agents and scripts.

Standard library only. Talks to a running backend (default http://127.0.0.1:8000).

    python scripts/lungscan.py health
    python scripts/lungscan.py models
    python scripts/lungscan.py setup-weights        # one-time: download published model weights
    python scripts/lungscan.py predict scan1.png scan2.jpg --model all
    python scripts/lungscan.py history --limit 20
    python scripts/lungscan.py stats            # admin
    python scripts/lungscan.py train --wait     # admin

Environment:
    LUNGSCAN_API          base URL of the backend (default http://127.0.0.1:8000)
    LUNGSCAN_ADMIN_TOKEN  sent as X-Admin-Token for admin commands when the server sets ADMIN_TOKEN
    LUNGSCAN_REPO         GitHub repo for setup-weights (default Ujjwalsi2/Lung-Cancer-Detection)

Exit codes: 0 success, 1 request/server error, 2 usage error, 3 backend unreachable.
Research use only: outputs are model scores, not diagnoses.
"""
import argparse
import json
import mimetypes
import os
import sys
import time
import uuid
from pathlib import Path
from urllib import error, parse, request

DISCLAIMER = "Research use only. These are model scores, not a diagnosis."
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".bmp": "image/bmp"}
DEFAULT_REPO = os.getenv("LUNGSCAN_REPO", "Ujjwalsi2/Lung-Cancer-Detection")


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class Unreachable(Exception):
    pass


class Client:
    def __init__(self, base, admin_token="", timeout=120):
        self.base, self.admin_token, self.timeout = base.rstrip("/"), admin_token, timeout

    def call(self, method, path, params=None, file=None, admin=False):
        url = self.base + path + ("?" + parse.urlencode(params) if params else "")
        headers, body = {"Accept": "application/json"}, None
        if admin and self.admin_token:
            headers["X-Admin-Token"] = self.admin_token
        if file is not None:
            boundary = uuid.uuid4().hex
            ctype = IMAGE_TYPES.get(file.suffix.lower()) or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{file.name}"\r\n'
                    f"Content-Type: {ctype}\r\n\r\n").encode() + file.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        req = request.Request(url, data=body, headers=headers, method=method)
        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else None
        except error.HTTPError as e:
            try:
                detail = json.loads(e.read()).get("detail")
            except ValueError:
                detail = None
            if isinstance(detail, dict):
                raise ApiError(e.code, detail.get("code", "error"), detail.get("message", str(e)))
            raise ApiError(e.code, "http_error", str(detail or e.reason))
        except (error.URLError, ConnectionError, TimeoutError) as e:
            raise Unreachable(f"Cannot reach the PulmoScan API at {self.base} ({getattr(e, 'reason', e)}). "
                              "Start it with: python -m uvicorn backend.main:app")


def emit(data, as_json):
    if as_json:
        print(json.dumps(data, indent=2))
        return True
    return False


def cmd_health(c, a):
    h = c.call("GET", "/api/health")
    if not emit(h, a.json):
        print(f"API {h['status']} · version {h.get('version', '?')} · "
              f"{h.get('models_installed', int(h['inference_available']))} model(s) installed · "
              f"admin token {'required' if h['admin_token_required'] else 'not required (localhost only)'}")


def cmd_models(c, a):
    models = c.call("GET", "/api/models")
    if emit(models, a.json):
        return
    if not models:
        print("No models installed. Train one with: python scripts/lungscan.py train --wait")
        return
    for m in models:
        acc = ((m.get("test_metrics") or {}).get("per_class") or {}).get("accuracy")
        test = (m.get("split_sizes") or {}).get("test", "?")
        print(f"{m['id']}  classes={','.join(m['classes'])}  test_images={test}"
              + (f"  test_accuracy={acc:.3f}" if isinstance(acc, (int, float)) else ""))


def cmd_predict(c, a):
    files = [Path(f) for f in a.images]
    for f in files:
        if not f.is_file():
            raise SystemExit(f"error: no such file: {f}")
        if f.suffix.lower() not in IMAGE_TYPES:
            raise SystemExit(f"error: {f} is not a PNG, JPEG or BMP image")
    models = [m["id"] for m in c.call("GET", "/api/models")]
    if not models:
        raise ApiError(503, "model_unavailable", "No models installed. Train one first.")
    if a.model == "all":
        chosen = models
    elif a.model:
        if a.model not in models:
            raise ApiError(404, "model_unavailable", f"Model '{a.model}' is not installed. Installed: {', '.join(models)}")
        chosen = [a.model]
    else:
        chosen = [models[0]]
    results = []
    for f in files:
        for mid in chosen:
            r = c.call("POST", "/api/predict", {"model_id": mid}, file=f)
            ranked = sorted(r["scores"].items(), key=lambda kv: kv[1], reverse=True)
            results.append({"image": str(f), **r, "ranked": [{"class": k, "score": v} for k, v in ranked]})
    if emit({"results": results, "disclaimer": DISCLAIMER}, a.json):
        return
    for r in results:
        top = r["ranked"][0]
        print(f"{r['image']}  [{r['model_id']}]  -> {top['class']} ({top['score'] * 100:.1f}%)")
        for item in r["ranked"][1:a.top]:
            print(f"    {item['class']:<24} {item['score'] * 100:5.1f}%")
    print(DISCLAIMER)


def cmd_history(c, a):
    rows = c.call("GET", "/api/history", {"limit": a.limit})
    if emit(rows, a.json):
        return
    for h in rows:
        print(f"{h['created_at']}  {h['model_id']}  {h['predicted_class']}  "
              f"{max(h['scores'].values()) * 100:.1f}%  sha256={h['image_sha256'][:12]}")
    if not rows:
        print("No predictions recorded yet.")


def cmd_stats(c, a):
    s = c.call("GET", "/api/admin/stats", admin=True)
    if emit(s, a.json):
        return
    for name, n in s["classes"].items():
        print(f"{name:<24} base={n['base']:<6} labeled={n['new']}")
    print(f"pending uploads: {s['pending']}  manifest: {s['uploads'] or 'empty'}")


def cmd_status(c, a):
    s = c.call("GET", "/api/admin/state", admin=True)
    if emit(s, a.json):
        return
    print(f"training: {s['status']}" + (f" (started {s['started_at']})" if s.get("started_at") else ""))
    if a.log and s.get("log"):
        print(s["log"])


def gh_api(path):
    req = request.Request(f"https://api.github.com{path}",
                          headers={"User-Agent": "lungscan-skill", "Accept": "application/vnd.github+json"})
    try:
        with request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except error.HTTPError as e:
        raise ApiError(e.code, "github_error", f"GitHub API returned {e.code} for {path}")
    except (error.URLError, ConnectionError, TimeoutError) as e:
        raise Unreachable(f"Cannot reach github.com ({getattr(e, 'reason', e)})")

def download(url, dest, timeout=300):
    req = request.Request(url, headers={"User-Agent": "lungscan-skill"})
    with request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)

def cmd_setup_weights(c, a):
    rel_path = "/releases/latest" if a.release == "latest" else f"/releases/tags/{a.release}"
    try:
        rel = gh_api(f"/repos/{a.repo}{rel_path}")
    except ApiError as e:
        raise ApiError(e.status, "no_release", f"No published weights found ({e.message}). "
                       "The maintainer may not have cut a weights release yet.")
    assets = [x for x in rel.get("assets", []) if x["name"].endswith((".keras", ".json"))]
    if not assets:
        raise ApiError(404, "no_weights", f"Release '{rel.get('tag_name')}' has no .keras/.json assets.")
    out = Path(a.models_dir)
    out.mkdir(parents=True, exist_ok=True)
    fetched = []
    for x in assets:
        dest = out / x["name"]
        if dest.exists() and not a.force:
            print(f"skip {x['name']} (already exists; use --force to overwrite)")
            continue
        download(x["browser_download_url"], dest)
        fetched.append(x["name"])
        print(f"downloaded {x['name']} ({x['size'] / 1e6:.1f} MB)")
    if a.json:
        print(json.dumps({"release": rel.get("tag_name"), "models_dir": str(out),
                          "downloaded": fetched, "release_url": rel.get("html_url")}))
        return
    stems = {p.stem for p in out.glob("*.keras")}
    missing = [s for s in stems if not (out / f"{s}.json").is_file()]
    print(f"{len(fetched)} file(s) fetched into {out}. {len(stems)} model(s) installed.")
    for s in missing:
        print(f"warning: {s}.keras has no matching .json - the backend will not list it", file=sys.stderr)


def cmd_train(c, a):
    r = c.call("POST", "/api/admin/train", admin=True)
    if not a.wait:
        if not emit(r, a.json):
            print(f"training started at {r and r.get('started_at')}; check with: lungscan.py status")
        return
    while True:
        time.sleep(a.poll)
        s = c.call("GET", "/api/admin/state", admin=True)
        if s["status"] != "running":
            break
    if not emit(s, a.json):
        print(s["log"][-1500:])
        print(f"training {s['status']}")
    if s["status"] != "finished":
        raise ApiError(500, "training_" + s["status"], "Training did not finish successfully; see the log above.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lungscan", description="PulmoScan API client (research use only).")
    p.add_argument("--api", default=os.getenv("LUNGSCAN_API", "http://127.0.0.1:8000"), help="backend base URL")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health", help="check the backend").set_defaults(fn=cmd_health)
    sub.add_parser("models", help="list installed models").set_defaults(fn=cmd_models)
    sw = sub.add_parser("setup-weights", help="download published model weights into models/")
    sw.add_argument("--models-dir", default="models", help="where to put the weights (default: models/)")
    sw.add_argument("--release", default="latest", help="release tag to use, or 'latest' (default)")
    sw.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repo owner/name")
    sw.add_argument("--force", action="store_true", help="re-download files that already exist")
    sw.set_defaults(fn=cmd_setup_weights)
    pr = sub.add_parser("predict", help="classify one or more images")
    pr.add_argument("images", nargs="+")
    pr.add_argument("--model", help="model id, or 'all' to compare every installed model (default: first)")
    pr.add_argument("--top", type=int, default=3, help="classes to show per result")
    pr.set_defaults(fn=cmd_predict)
    hi = sub.add_parser("history", help="recent predictions")
    hi.add_argument("--limit", type=int, default=20)
    hi.set_defaults(fn=cmd_history)
    sub.add_parser("stats", help="dataset counts (admin)").set_defaults(fn=cmd_stats)
    st = sub.add_parser("status", help="training job status (admin)")
    st.add_argument("--log", action="store_true", help="include the tail of the training log")
    st.set_defaults(fn=cmd_status)
    tr = sub.add_parser("train", help="start a training run (admin)")
    tr.add_argument("--wait", action="store_true", help="block until training ends")
    tr.add_argument("--poll", type=float, default=10.0, help="seconds between status checks with --wait")
    tr.set_defaults(fn=cmd_train)
    a = p.parse_args(argv)
    client = Client(a.api, os.getenv("LUNGSCAN_ADMIN_TOKEN", ""))
    try:
        a.fn(client, a)
    except Unreachable as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except ApiError as e:
        if a.json:
            print(json.dumps({"error": {"status": e.status, "code": e.code, "message": e.message}}))
        print(f"error [{e.code}]: {e.message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
