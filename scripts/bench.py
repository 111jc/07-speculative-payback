"""Paired physical-device benchmark. A completed run directory is never overwritten."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import psutil
import torch
import transformers
from check_small import main as check_small
from engine import decode, diagnose, load_pair, reference, synchronize
from fetch_models import ROOT, PRIVATE, digest
from policy import action, fit


METHODS = ["greedy", "fixed_dev", "confidence_dev", "lookup", "shrink", "fixed_local", "confidence_local"]
WARM = dict(doc="synthetic/warm", domain="synthetic", context=32, cap=9, ids=[34, 80, 327, 331] * 8)
CLOCK = time.perf_counter_ns


def stamp():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def append(path, rows):
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def snapshot():
    frequency = psutil.cpu_freq()
    return dict(utc=stamp(), cpu_percent=psutil.cpu_percent(interval=None),
                process_rss_bytes=psutil.Process().memory_info().rss,
                available_bytes=psutil.virtual_memory().available,
                freq_mhz=frequency.current if frequency else None)


@contextmanager
def load_condition(count):
    program = "import hashlib\nx=b'z'*262144\nwhile True: hashlib.sha256(x).digest()"
    children = []
    try:
        for _ in range(count):
            children.append(subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
        if count:
            time.sleep(1)
            assert all(p.poll() is None for p in children)
        yield
    finally:
        for p in children:
            p.terminate()
        for p in children:
            p.wait()


class Study:
    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, out
        self.device = torch.device(cfg["device"])
        torch.set_num_threads(cfg["torch_threads"])
        torch.set_num_interop_threads(cfg["interop_threads"])
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(cfg["seed"])
        self.draft, self.target, report = load_pair(self.device)
        dump(out / "tokenizer.json", report)
        self.inputs = [json.loads(line) for line in (PRIVATE / "requests.jsonl").read_text().splitlines()]
        self.policies = {}
        self.costs = {}
        self.offline_costs = {}
        self.primary_refs = {}
        self.deadline = None

    def timed(self, req, k, threshold=None, cache=True):
        synchronize(self.device)
        start = CLOCK()
        ids, stop, trace = decode(self.draft, self.target, req["ids"], req["cap"], k, threshold, cache)
        synchronize(self.device)
        return dict(doc=req["doc"], domain=req["domain"], context=req["context"], cap=req["cap"],
                    ns=CLOCK()-start, ids=ids, stop=stop, rounds=trace)

    def synthetic(self):
        rows = []
        for cache in [True, False]:
            for prompt, cap in [([34,80,327,331,80,70,24,16],8), ([0],1), ([0,42],0)]:
                ref = reference(self.target, prompt, cap, cache)
                for k in self.cfg["ks"]:
                    row = self.timed(dict(WARM, ids=prompt, context=len(prompt), cap=cap), k, cache=cache)
                    row.update(k=k, cache=cache, prompt=prompt, ok=(row["ids"],row["stop"]) == ref)
                    rows.append(row)
        append(self.out / "synthetic.jsonl", rows)
        if not all(r["ok"] for r in rows):
            raise RuntimeError("synthetic backend differential failed")

    def profile(self, tag, docs, confidence):
        values = self.cfg["thresholds"] if confidence else self.cfg["ks"]
        rows = []
        def params(v):
            return (max(self.cfg["ks"]), v) if confidence else (v, None)
        start = CLOCK()
        warm = [self.timed(WARM, *params(v)) for v in values]
        warm_ns = CLOCK()-start
        start = CLOCK()
        for i, req in enumerate(docs):
            for j in range(len(values)):
                val = values[(i + j) % len(values)]
                row = self.timed(req, *params(val))
                row.update(candidate=val, order=j)
                rows.append(row)
        elapsed = CLOCK()-start
        for val, row in zip(values, warm):
            row["candidate"] = val
        append(self.out / "profile.jsonl", [dict(r, phase=tag) for r in rows])
        append(self.out / "warm.jsonl", [dict(r, phase=tag) for r in warm])
        append(self.out / "profile_wall.jsonl", [dict(phase=tag, warm_ns=warm_ns, profile_ns=elapsed,
                                                    requests=len(docs), evaluations=len(rows), **snapshot())])
        print(tag, len(rows), "evaluations", round(elapsed/1e9,2), "s", flush=True)
        return rows, warm_ns, elapsed

    def learn(self):
        dev = [r for r in self.inputs if r["split"] == "dev"]
        cal = [r for r in self.inputs if r["split"] == "cal"]
        if self.cfg["cal_prompts"] == 32:
            cal += [r for r in self.inputs if r["split"] == "extra_cal"]
        assert len(cal) == self.cfg["cal_prompts"] and len(dev) == self.cfg["dev_prompts"]
        for phase, docs in [("dev", dev), ("cal", cal)]:
            expected = {}
            for conf in (False, True):
                rows, warm, sweep = self.profile(phase + ("_confidence" if conf else "_k"), docs, conf)
                if not conf:
                    expected = {r["doc"]: (r["ids"], r["stop"]) for r in rows if r["candidate"] == 0}
                for r in rows:
                    if (r["ids"], r["stop"]) != expected[r["doc"]]:
                        req = next(q for q in docs if q["doc"] == r["doc"])
                        info = diagnose(self.target, req["ids"], expected[r["doc"]][0], r["ids"])
                        append(self.out / "profile_disagreement.jsonl",
                               [dict(phase=phase, doc=r["doc"], candidate=r["candidate"], **info)])
                        raise ValueError("profiling produced divergent greedy outputs")
                if phase == "dev":
                    methods = ["confidence_dev" if conf else "fixed_dev"]
                else:
                    methods = ["confidence_local"] if conf else ["lookup", "shrink", "fixed_local"]
                for method in methods:
                    start = CLOCK()
                    self.policies[method] = fit(rows, self.cfg["thresholds"] if conf else self.cfg["ks"],
                        self.cfg["context_lengths"], self.cfg["prior_requests"] if method == "shrink" else 0,
                        grouped=method in ("shrink", "lookup"))
                    fit_ns = CLOCK()-start
                    cost = dict(warm_ns=warm, sweep_ns=sweep, fit_ns=fit_ns)
                    if phase == "dev":
                        self.offline_costs[method] = cost
                    else:
                        self.costs[method] = cost
        for method in ("greedy", "fixed_dev", "confidence_dev"):
            k, threshold = action(method, WARM["context"], self.policies, max(self.cfg["ks"]))
            start = CLOCK()
            row = self.timed(WARM, k, threshold)
            self.costs[method] = dict(warm_ns=CLOCK()-start, sweep_ns=0, fit_ns=0)
            append(self.out / "warm.jsonl", [dict(row, phase=method)])
        dump(self.out / "policies.json", self.policies)
        dump(self.out / "costs.json", dict(deployment=self.costs, development=self.offline_costs))
        print("Policies frozen", {m:r["choices"] for m,r in self.policies.items()},flush=True)

    def get_action(self, method, req):
        return action(method, req["context"], self.policies, max(self.cfg["ks"]))

    def verify(self, condition, docs, cache):
        refs = {}
        for req in docs:
            doc = req["doc"]
            ref = reference(self.target, req["ids"], req["cap"], cache)
            if condition == self.cfg["primary"]:
                self.primary_refs[doc] = ref
            canonical = self.primary_refs[doc]
            refs[doc] = canonical
            actions = {}
            for method in METHODS:
                actions.setdefault(self.get_action(method, req), []).append(method)
            checks = []
            for (k, threshold), names in actions.items():
                ids, stop, _ = decode(self.draft,self.target,req["ids"],req["cap"],k,threshold,cache)
                ok = (ids,stop) == canonical == ref
                check = dict(condition=condition, doc=doc, k=k, threshold=threshold, methods=names, ok=ok,
                             reference=canonical[0], ref_stop=canonical[1], local_reference=ref[0],
                             local_stop=ref[1], actual=ids, stop=stop)
                if not ok:
                    check["diagnostic"] = diagnose(self.target, req["ids"], canonical[0], ids)
                checks.append(check)
            append(self.out / "checks.jsonl", checks)
            if time.perf_counter() > self.deadline:
                raise TimeoutError("condition quality gate exceeded the preregistered wall budget")
        return refs

    def serve(self, condition, docs, cache, refs):
        bs = self.cfg["block_size"]
        for i in range(0,len(docs),bs):
            block = i//bs
            order = METHODS[block%len(METHODS):] + METHODS[:block%len(METHODS)]
            # Rotate the starting method both across blocks and across conditions.
            shift = (0 if condition == "kv" else 2 if condition == "recompute" else 4)
            order = order[shift:] + order[:shift]
            for j,method in enumerate(order):
                entries = []
                synchronize(self.device)
                start = prev = CLOCK()
                for req in docs[i:i+bs]:
                    k, threshold = self.get_action(method, req)
                    ids, stop, trace = decode(self.draft,self.target,req["ids"],req["cap"],k,threshold,cache)
                    synchronize(self.device)
                    end = CLOCK()
                    entries.append((req,k,threshold,ids,stop,trace,end-prev))
                    prev = end
                elapsed = prev-start
                rows = []
                for req,k,threshold,ids,stop,trace,ns in entries:
                    ref = refs[req["doc"]]
                    row = dict(condition=condition,block=block,order=j,method=method,doc=req["doc"],
                               domain=req["domain"], context=req["context"],cap=req["cap"], k=k,
                               threshold=threshold, ns=ns, ids=ids, stop=stop, rounds=trace, ok=(ids,stop)==ref)
                    if not row["ok"]:
                        row["diagnostic"] = diagnose(self.target, req["ids"], ref[0], ids)
                    rows.append(row)
                assert sum(r["ns"] for r in rows) == elapsed
                append(self.out / "service.jsonl", rows)
                append(self.out / "blocks.jsonl", [dict(condition=condition,block=block,order=j,method=method,
                                                       ns=elapsed, docs=len(rows), **snapshot())])
            print(condition,"paired block",block+1,"complete",flush=True)
            if time.perf_counter() > self.deadline:
                raise TimeoutError("condition exceeded the preregistered wall budget")

    def execute(self):
        dump(self.out / "small.json", check_small())
        self.synthetic()
        self.learn()
        docs = [r for r in self.inputs if r["split"] == "test"][:self.cfg["test_prompts"]]
        for c in [self.cfg["primary"], *self.cfg["sensitivity"]]:
            active = docs if c==self.cfg["primary"] else docs[:self.cfg["sensitivity_count"]]
            with load_condition(self.cfg["load_workers"] if c=="contended" else 0):
                self.deadline = time.perf_counter()+3*3600
                cache = c!="recompute"
                print(c,"checking",len(active),"documents before timing",flush=True)
                refs = self.verify(c, active, cache)
                self.serve(c, active, cache, refs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/study.json")
    p.add_argument("--out", required=True)
    p.add_argument("--cal", type=int, choices=[8,32])
    p.add_argument("--device", choices=["cpu","cuda"])
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.cal:
        cfg["cal_prompts"] = args.cal
    if args.device:
        cfg["device"] = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    dump(out/"config.json",cfg)
    sources = [ROOT/y for y in ("PREREGISTRATION.md","config/study.json","config/sources.json","data/split.jsonl",
              "data/models.lock.json","uv.lock")] + sorted((ROOT/"scripts").glob("*.py"))
    hashes = {f.relative_to(ROOT).as_posix():digest(f) for f in sources}
    env = dict(start=stamp(),platform=platform.platform(),cpu=platform.processor(),python=sys.version,
               torch=torch.__version__,transformers=transformers.__version__,cuda=torch.cuda.is_available(),
               logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
               memory_bytes=psutil.virtual_memory().total, hashes=hashes, **snapshot())
    dump(out/"environment.json",env)
    try:
        Study(cfg,out).execute()
    except BaseException as exc:
        dump(out/"status.json",dict(state="incomplete",reason=repr(exc),utc=stamp()))
        raise
    dump(out/"status.json",dict(state="complete",utc=stamp()))


if __name__ == "__main__":
    main()
