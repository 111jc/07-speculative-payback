"""Fetch immutable model files and check the Hub's Large File Storage SHA-256."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".private"
MODELS = {"70m": "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
          "410m": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"}
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "model.safetensors"]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and (expected is None or digest(path) == expected):
        return path
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "speculative-payback/0.1"})
            with urllib.request.urlopen(req, timeout=120) as src, partial.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
                if src.headers.get("Content-Length") and dst.tell() != int(src.headers["Content-Length"]):
                    raise OSError("incomplete download")
            if expected and digest(partial) != expected:
                raise ValueError("SHA-256 mismatch: " + path.name)
            os.replace(partial, path)
            return path
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def model(item):
    size, revision = item
    repo = "EleutherAI/pythia-" + size
    meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/{revision}"))
    files = {x["path"]: x for x in meta}
    result = {}
    for name in FILES:
        reported = files[name].get("lfs", {}).get("oid")
        path = fetch(f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true",
                     PRIVATE / size / name, reported)
        result[name] = {"sha256": digest(path), "bytes": path.stat().st_size}
        print(size, name, result[name]["bytes"], flush=True)
    return {"repo": repo, "revision": revision, "files": result}


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(model, MODELS.items()))
    lock = ROOT / "data" / "models.lock.json"
    lock.parent.mkdir(exist_ok=True)
    encoded = json.dumps(records, indent=2) + "\n"
    if lock.exists() and json.loads(lock.read_text()) != records:
        raise ValueError("model manifest differs from lock")
    if not lock.exists():
        lock.write_text(encoded, encoding="utf-8")

