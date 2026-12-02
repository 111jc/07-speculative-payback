"""Build disjoint document manifests and local request IDs from immutable inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import product
import hashlib
import json
import random
import re
import urllib.request
from tokenizers import Tokenizer
from fetch_models import ROOT, PRIVATE, fetch, digest


def stable_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def load_text(row):
    local = PRIVATE / "corpus" / (row["doc"].replace("/", "_") + ".txt")
    fetch(row["url"], local, row.get("source_sha256"))
    text = local.read_text(encoding="utf-8-sig")
    # Start at a paragraph boundary in the body; keep tutorial examples and indentation.
    parts = list(re.finditer(r"(?:\A|\n\s*\n)([^\n].*?)(?=\n\s*\n|\Z)", text, re.S))
    starts = [m.start(1) for m in parts if len(m[1].strip()) >= 80 and
              not m[1].lstrip().startswith(("..", ":", "=", "-")) and
              len(text) * .15 < m.start(1) < len(text) * .72]
    if not starts:
        starts = [m.start(1) for m in parts if len(m[1].strip()) >= 50] or [0]
    idx = int(hashlib.sha256(row["doc"].encode()).hexdigest()[:12], 16) % len(starts)
    start = starts[idx]
    return row, digest(local), start, text[start:start + 16000]


def main():
    config = json.loads((ROOT / "config/sources.json").read_text())
    policy = json.loads((ROOT / "config/study.json").read_text())
    rng = random.Random(policy["seed"])
    lock = ROOT / "data/split.jsonl"
    old = {r["doc"]: r for r in map(json.loads, lock.read_text().splitlines())} if lock.exists() else {}
    if not old:
        bucket = "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o?prefix=test%2F&maxResults=200"
        pg = {r["name"]: r["generation"] for r in json.load(urllib.request.urlopen(bucket))["items"]}
    rows = []
    for split in ("dev", "cal", "test", "extra_cal"):
        pools = {dom: list(docs) for dom, docs in config[split].items()}
        for docs in pools.values():
            rng.shuffle(docs)
        for block in range(len(pools["pg"]) // 4):
            cells = list(product(("pg", "py"), policy["context_lengths"], policy["output_caps"]))
            rng.shuffle(cells)
            for dom, length, cap in cells:
                source = pools[dom].pop()
                doc = f"{dom}/{source}"
                if doc in old:
                    url = old[doc]["url"]
                elif dom == "pg":
                    obj = f"test/{source}.txt"
                    url = f"https://storage.googleapis.com/deepmind-gutenberg/{obj}?generation={pg[obj]}"
                else:
                    url = f"https://raw.githubusercontent.com/python/cpython/{config['cpython']}/Doc/{source}.rst"
                row = dict(split=split, doc=doc, domain=dom, context=length, cap=cap, url=url)
                if doc in old:
                    row["source_sha256"] = old[doc]["source_sha256"]
                rows.append(row)
    if len({r["doc"] for r in rows}) != len(rows):
        raise ValueError("document overlap")
    tok = Tokenizer.from_file(str(PRIVATE / "70m/tokenizer.json"))
    manifest, requests = [], []
    with ThreadPoolExecutor(6) as pool:
        for row, sha, start, text in pool.map(load_text, rows):
            ids = tok.encode(text, add_special_tokens=False).ids[:row["context"]]
            if len(ids) != row["context"]:
                raise ValueError(f"short prompt {row['doc']}")
            row.update(source_sha256=sha, char_start=start, input_sha256=stable_ids(ids))
            if row["doc"] in old and row != old[row["doc"]]:
                raise ValueError(f"source or prompt drift {row['doc']}")
            manifest.append(row)
            requests.append(dict(row, ids=ids))
    if len({r["input_sha256"] for r in manifest}) != len(manifest):
        raise ValueError("duplicated tokenized prompt")
    lock.parent.mkdir(exist_ok=True)
    for path, data in [(lock, manifest), (PRIVATE / "requests.jsonl", requests)]:
        payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in data)
        if path == lock and old and lock.read_text() != payload:
            raise ValueError("split order drift")
        path.write_text(payload, encoding="utf-8", newline="\n")
    print("Documents:", len(rows), "manifest SHA-256:", digest(lock))


if __name__ == "__main__":
    main()
