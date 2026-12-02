"""Verify the published artifacts and frozen run fingerprint with the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify_design():
    env=json.loads((ROOT/"runs/ryzen8845hs/environment.json").read_text())
    for name,expected in env["hashes"].items():
        if sha(ROOT/name)!=expected:
            raise ValueError("frozen experiment file has changed: "+name)
    split=[json.loads(s) for s in (ROOT/"data/split.jsonl").read_text().splitlines()]
    assert len(split)==len({r["doc"] for r in split})==len({r["input_sha256"] for r in split})==72
    for name,n in [("dev",8),("cal",8),("test",32),("extra_cal",24)]:
        selected=[r for r in split if r["split"]==name]
        assert len(selected)==n
        for i in range(0,n,8):
            assert len({(r["domain"],r["context"],r["cap"]) for r in selected[i:i+8]})==8
    print("Frozen files and 72 independent source documents verified.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true",help="make a release manifest from tracked files")
    a=p.parse_args()
    verify_design()
    if a.write:
        files=subprocess.check_output(["git","ls-files","-z"],cwd=ROOT).decode().strip("\0").split("\0")
        records=[sha(ROOT/name)+"  "+name for name in sorted(files) if name!=MANIFEST.name]
        MANIFEST.write_text("\n".join(records)+"\n",encoding="utf-8",newline="\n")
    rows=MANIFEST.read_text(encoding="utf-8").splitlines()
    for row in rows:
        expected,name=row.split("  ",1)
        if sha(ROOT/name)!=expected:
            raise ValueError("release integrity error: "+name)
    print(f"{len(rows)} published files verified.")


if __name__=="__main__":
    main()
