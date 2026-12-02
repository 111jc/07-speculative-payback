"""Optional, separately registered 512-request finite-catalog replay on the source device."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time
from fetch_models import ROOT, PRIVATE
from policy import action


def schedule(docs,cfg):
    rng=random.Random(cfg["seed"])
    by_cell={}
    for q in docs:
        cell=(q["domain"],q["context"],q["cap"])
        by_cell.setdefault(cell,[]).append(q)
    assert len(docs)==cfg["documents_per_epoch"] and len(by_cell)==8
    assert all(len(v)==len(docs)//8 for v in by_cell.values())
    stream=[]
    for _ in range(cfg["epochs"]):
        cells={k:list(v) for k,v in by_cell.items()}
        for values in cells.values():
            rng.shuffle(values)
        for _ in range(len(docs)//8):
            keys=list(cells)
            rng.shuffle(keys)
            stream.extend(cells[k].pop() for k in keys)
    return stream


def summarize(out,requests,cfg,charged):
    import numpy as np
    from analyze import ci, draws, lines, save_table
    from bench import dump
    rows=lines(out/"service.jsonl")
    curve=[]
    for n in cfg["grid"]:
        epochs=n//len(requests)
        by_method={}
        for m in cfg["methods"]:
            per_doc={r["doc"]:0. for r in requests}
            seen={doc:0 for doc in per_doc}
            for r in rows:
                if r["method"]==m and r["index"]<n:
                    if not r["ok"]:
                        raise ValueError("divergent stream")
                    per_doc[r["doc"]]+=r["ns"]/1e9
                    seen[r["doc"]]+=1
            if set(seen.values())!={epochs}:
                raise ValueError("partial or unbalanced document reuse")
            by_method[m]=np.array([per_doc[r["doc"]] for r in requests])
        idx=draws(requests,cfg["bootstrap"],cfg["seed"]+n)
        x=by_method["greedy"]
        base=charged["greedy"]+x.sum()
        for m,y in by_method.items():
            total=charged[m]+y.sum()
            ds=charged[m]-charged["greedy"]+(y-x)[idx].sum(axis=1)
            lo,hi=ci(ds,.05/len(cfg["grid"]))
            curve.append(dict(n=n,unique_docs=len(requests),method=m,base_s=float(base),method_s=float(total),
                              delta_s=float(total-base),lo_s=lo,hi_s=hi))
    save_table(out,"curve",curve)
    eligible=[r for r in curve if r["method"]=="shrink" and r["hi_s"]<0]
    grid=cfg["grid"]
    upper=eligible[0]["n"] if eligible else None
    prev=grid[grid.index(upper)-1] if upper and grid.index(upper)>0 else 0
    dump(out/"status.json",dict(state="complete",first_supported=[prev,upper] if upper else None))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("runs/ryzen8845hs"))
    p.add_argument("--config",type=Path,default=Path("protocols/volume512.json"))
    p.add_argument("--out",type=Path)
    p.add_argument("--plan-only",action="store_true")
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    manifest=(ROOT/"data/split.jsonl").read_text().splitlines()
    docs=[r for r in map(json.loads,manifest) if r["split"]=="test"]
    stream=schedule(docs,cfg)
    sh=hashlib.sha256("\n".join(q["doc"] for q in stream).encode()).hexdigest()
    if args.plan_only:
        print(json.dumps(dict(requests=len(stream),documents=len(docs),order_sha256=sh)))
        return
    out=args.out
    if out is None:
        p.error("--out is required to measure a new workload")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from analyze import costs, lines, read_json
    from bench import append, dump
    from engine import decode, load_pair, reference, synchronize
    base=read_json(args.source/"config.json")
    env=read_json(args.source/"environment.json")
    assert read_json(args.source/"status.json")["state"]=="complete"
    if env["platform"]!=platform.platform() or env["cpu"]!=platform.processor():
        raise ValueError("use the calibration run acquired on this physical device")
    pol=read_json(args.source/"policies.json")
    charged=costs(read_json(args.source/"costs.json")["deployment"])
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"setup.json",dict(source=str(args.source),charges_s=charged,order_sha256=sh,config=cfg))
    torch.set_num_threads(base["torch_threads"])
    torch.set_num_interop_threads(base["interop_threads"])
    torch.use_deterministic_algorithms(True)
    device=torch.device(base["device"])
    draft,target,_=load_pair(device)
    req={r["doc"]:r for r in lines(PRIVATE/"requests.jsonl") if r["split"]=="test"}
    refs={}
    for q in req.values():
        gold=reference(target,q["ids"],q["cap"],True)
        refs[q["doc"]]=gold
        for k,th in set(action(m,q["context"],pol,max(base["ks"])) for m in cfg["methods"]):
            ids,end,_=decode(draft,target,q["ids"],q["cap"],k,th,True)
            if (ids,end)!=gold:
                raise ValueError("divergence before the extension timer")
    for i in range(0,len(stream),cfg["block"]):
        b=i//cfg["block"]
        for order in range(len(cfg["methods"])):
            method=cfg["methods"][(b+order)%len(cfg["methods"])]
            traces=[]
            synchronize(device)
            start=prev=time.perf_counter_ns()
            for j,entry in enumerate(stream[i:i+cfg["block"]]):
                q=req[entry["doc"]]
                k,th=action(method,q["context"],pol,max(base["ks"]))
                ids,end,_=decode(draft,target,q["ids"],q["cap"],k,th,True)
                synchronize(device)
                now=time.perf_counter_ns()
                traces.append(dict(doc=q["doc"],domain=q["domain"],method=method,block=b,order=order,
                                   index=i+j,ns=now-prev,ids=ids,stop=end,ok=(ids,end)==refs[q["doc"]]))
                prev=now
            append(out/"service.jsonl",traces)
            append(out/"blocks.jsonl",[dict(block=b,order=order,method=method,ns=prev-start)])
        if (i+cfg["block"])%32==0:
            print("paired requests",i+cfg["block"],flush=True)
    summarize(out,docs,cfg,charged)


if __name__=="__main__":
    main()
