"""Run from repository root with uv run --frozen python scripts/reproduce.py."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys


ROOT=Path(__file__).resolve().parents[1]


def run(*args,cwd=ROOT,env=None):
    subprocess.run(list(map(str,args)),cwd=cwd,env=env,check=True)


def script(name,*args):
    run(sys.executable,ROOT/"scripts"/name,*args)


def lean():
    env=os.environ.copy()
    local=ROOT/".private/lean/lean-4.19.0-windows/bin"
    if local.is_dir():
        env["PATH"]=str(local)+os.pathsep+env.get("PATH","")
    exe=shutil.which("lake",path=env["PATH"])
    if not exe:
        raise SystemExit("Install elan or Lean 4.19.0 to execute the formal proof; see README.")
    run(exe,"build",cwd=ROOT/"lean",env=env)
    run(exe,"env","lean","Payback.lean",cwd=ROOT/"lean",env=env)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["report","check","run","lean"],nargs="?",default="report")
    p.add_argument("--out",type=Path)
    p.add_argument("--cal",type=int,choices=[8,32],default=8)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    if a.stage=="report":
        script("analyze.py","--run",ROOT/"runs/ryzen8845hs","--out",a.out or ROOT/"results")
        if a.out is None:
            script("paper_tables.py")
    elif a.stage=="check":
        script("check_small.py")
        run(sys.executable,"-m","unittest","discover","-s","tests","-v")
        lean()
    elif a.stage=="lean":
        lean()
    else:
        if a.device=="cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        dest=a.out or ROOT/"runs/local-replication"
        if dest.exists():
            raise SystemExit("Choose a new --out directory to preserve earlier measurements.")
        script("fetch_models.py")
        script("prepare_data.py")
        script("bench.py","--out",dest,"--cal",a.cal,"--device",a.device)
        script("analyze.py","--run",dest,"--out",dest/"results")
        script("precision_audit.py","--run",dest,"--out",dest/"precision")
