"""Verify a complete primary experiment directly from its raw records, independently of analyze.py."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def check_rebuilt_inputs(requests, manifest):
    rows = lines(requests)
    assert len(rows) == len(manifest)
    seen = {}
    cross_split = set()
    for row, expected in zip(rows, manifest):
        ids = row["ids"]
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        assert {k:v for k,v in row.items() if k!="ids"} == expected
        assert digest == expected["input_sha256"] and len(ids) == expected["context"]
        for i in range(len(ids)-15):
            span = tuple(ids[i:i+16])
            previous = seen.setdefault(span, {})
            for split, documents in previous.items():
                if split != row["split"]:
                    cross_split.update((d, row["doc"]) for d in documents)
            previous.setdefault(row["split"], set()).add(row["doc"])
    return dict(rebuilt_inputs=len(rows), identical_cross_split_16_token_spans=len(cross_split))


def audit(run, requests=None):
    cfg, policy = read(run/"config.json"), read(run/"policies.json")
    costs = read(run/"costs.json")
    assert read(run/"status.json")["state"] == "complete"
    manifest = lines(ROOT/"data/split.jsonl")
    for key in ("doc", "source_sha256", "input_sha256"):
        assert len({x[key] for x in manifest}) == len(manifest) == 72
    docs = {x["doc"]: x for x in manifest}
    test = [x["doc"] for x in manifest if x["split"] == "test"]
    assert dict(Counter(r["split"] for r in manifest)) == {"dev":8,"cal":8,"test":32,"extra_cal":24}
    assert all(len({(docs[d]["domain"],docs[d]["context"],docs[d]["cap"]) for d in test[i:i+8]})==8
               for i in range(0,32,8))
    profile = lines(run/"profile.jsonl")
    walls = {r["phase"]:r for r in lines(run/"profile_wall.jsonl")}
    assert len(profile)==160 and set(walls)=={"dev_k","dev_confidence","cal_k","cal_confidence"}
    phases = {}
    for phase, wall in walls.items():
        part = [r for r in profile if r["phase"] == phase]
        split = "cal" if phase.startswith("cal") else "dev"
        candidates = cfg["ks"] if phase.endswith("_k") else cfg["thresholds"]
        pairs={(r["doc"],r["candidate"]) for r in part}
        expected={(r["doc"],c) for r in manifest if r["split"]==split for c in candidates}
        assert len(part)==len(pairs)==40 and pairs==expected and wall["evaluations"]==40
        assert sum(r["ns"] for r in part)<=wall["profile_ns"]
        for r in part:
            ref=next(x for x in profile if x["phase"]==split+"_k" and x["doc"]==r["doc"] and x["candidate"]==0)
            assert (r["ids"],r["stop"])==(ref["ids"],ref["stop"])
        phases[phase]=part
    spec={"fixed_dev":"dev_k","confidence_dev":"dev_confidence","fixed_local":"cal_k",
          "confidence_local":"cal_confidence","shrink":"cal_k","lookup":"cal_k"}
    for method, phase in spec.items():
        for key,winner in policy[method]["choices"].items():
            scores={}
            for cand in sorted({r["candidate"] for r in phases[phase]}):
                all_rows=[r for r in phases[phase] if r["candidate"]==cand]
                local=[r for r in all_rows if key=="all" or r["context"]==int(key)]
                prior=cfg["prior_requests"] if method=="shrink" else 0
                numerator=sum(len(r["ids"]) for r in local)+prior*sum(len(r["ids"]) for r in all_rows)/len(all_rows)
                denom=sum(r["ns"] for r in local)+prior*sum(r["ns"] for r in all_rows)/len(all_rows)
                scores[cand]=numerator/denom
            assert winner==min(scores,key=lambda k:(-scores[k],k))
        ledger=costs["development" if phase.startswith("dev") else "deployment"][method]
        assert ledger["sweep_ns"]==walls[phase]["profile_ns"] and ledger["warm_ns"]==walls[phase]["warm_ns"]
    checks,service,blocks=map(lambda f:lines(run/f),["checks.jsonl","service.jsonl","blocks.jsonl"])
    ref={}
    actions={}
    for r in checks:
        gold=(r["reference"],r["ref_stop"])
        assert gold==(r["actual"],r["stop"])==(r["local_reference"],r["local_stop"]) and r["ok"]
        assert r["doc"] not in ref or ref[r["doc"]]==gold
        ref[r["doc"]]=gold
        for m in r["methods"]:
            key=(r["condition"],r["doc"],m)
            assert key not in actions
            actions[key]=(r["k"],r["threshold"])
    methods=["greedy","fixed_dev","confidence_dev","lookup","shrink","fixed_local","confidence_local"]
    for cond in ["kv",*cfg["sensitivity"]]:
        active=test if cond=="kv" else test[:cfg["sensitivity_count"]]
        for method in methods:
            rows=[r for r in service if r["condition"]==cond and r["method"]==method]
            assert [r["doc"] for r in rows]==active
            for r in rows:
                assert (r["ids"],r["stop"])==ref[r["doc"]] and r["ok"]
                assert r["cap"]==docs[r["doc"]]["cap"] and r["context"]==docs[r["doc"]]["context"]
                assert len(r["ids"])==sum(t[2] for t in r["rounds"])<=r["cap"]
                recorded=actions.pop((cond,r["doc"],method))
                if method=="greedy":
                    expected=(0,None)
                else:
                    values=policy[method]["choices"]
                    selected=values[str(r["context"])] if "all" not in values else values["all"]
                    expected=(max(cfg["ks"]),selected) if method.startswith("confidence") else (selected,None)
                assert (r["k"],r["threshold"])==recorded==expected and r["ns"]>0
            for b in {r["block"] for r in rows}:
                pieces=[r for r in rows if r["block"]==b]
                matched=[z for z in blocks if (z["condition"],z["block"],z["method"])==(cond,b,method)]
                assert len(matched)==1 and len(pieces)==cfg["block_size"]==matched[0]["docs"]
                assert sum(r["ns"] for r in pieces)==matched[0]["ns"]
        for b in range(len(active)//cfg["block_size"]):
            rotation=(b+{"kv":0,"recompute":2,"contended":4}[cond])%len(methods)
            actual=[z["method"] for z in sorted((z for z in blocks if z["condition"]==cond and z["block"]==b),
                                                key=lambda z:z["order"])]
            assert actual==methods[rotation:]+methods[:rotation]
    assert not actions
    cost={m:sum(s.values())/1e9 for m,s in costs["deployment"].items()}
    def times(m,n):
        return np.array([r["ns"] for r in service if r["condition"]=="kv" and r["method"]==m][:n])/1e9
    primary=[]
    contrasts={}
    for n in cfg["grid"]:
        g,s=times("greedy",n),times("shrink",n)
        rg=np.random.default_rng(cfg["seed"]+n)
        # Same deterministic resampling stream, independently expressed as a sum of per-domain paired differences.
        sims=np.full(cfg["bootstrap"],cost["shrink"]-cost["greedy"])
        for dom in sorted({docs[k]["domain"] for k in test[:n]}):
            ids=np.array([i for i,k in enumerate(test[:n]) if docs[k]["domain"]==dom])
            sel=rg.choice(ids,(cfg["bootstrap"],len(ids)),replace=True)
            sims+=(s-g)[sel].sum(axis=1)
        tails=.05/(2*len(cfg["grid"]))
        lo,hi=np.quantile(sims,[tails,1-tails])
        g_tot=cost["greedy"]+g.sum(); s_tot=cost["shrink"]+s.sum()
        primary.append(dict(n=n,greedy_s=float(g_tot),shrink_s=float(s_tot),delta_s=float(s_tot-g_tot),
                            delta_pct=float(100*(s_tot/g_tot-1)),simul_lo_s=float(lo),simul_hi_s=float(hi)))
    n=cfg["grid"][-1]
    domains=[[i for i,d in enumerate(test[:n]) if docs[d]["domain"]==dom]
             for dom in sorted({docs[d]["domain"] for d in test[:n]})]
    rg=np.random.default_rng(cfg["seed"]+n)
    picks=np.concatenate([rg.choice(group,(cfg["bootstrap"],len(group)),replace=True) for group in domains],axis=1)
    for method in methods:
        delta=times("shrink",n)-times(method,n)
        one_time=cost["shrink"]-cost[method]
        lo,hi=np.quantile(one_time+delta[picks].sum(axis=1),[.025,.975])
        contrasts[method]=dict(service_difference_s=float(delta.sum()),total_difference_s=float(one_time+delta.sum()),
                               lo_s=float(lo),hi_s=float(hi))
    result=dict(config=cfg,primary=primary,contrasts_at_max_n=contrasts,costs_s=cost,
                selected={k:v["choices"] for k,v in policy.items()},
                service_s={m:float(times(m,32).sum()) for m in methods},
                steady_tps={m:sum(len(ref[d][0]) for d in test)/float(times(m,32).sum()) for m in methods},
                p95_s={m:float(np.quantile(times(m,32),.95)) for m in methods},
                development_s={m:sum(x.values())/1e9 for m,x in costs["development"].items()},
                profiles=len(profile),prechecks=len(checks),timed=len(service),blocks=len(blocks),
                timed_id_or_stop_differences=0,unique_test_docs=len(test),actual_eos=sum(ref[d][1]=="eos" for d in test))
    if requests is not None:
        result["input_checks"]=check_rebuilt_inputs(requests,manifest)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--requests",type=Path,help="optionally check lengths, digests and shared 16-grams in reconstructed private prompts")
    args=p.parse_args()
    out=audit(args.run,args.requests)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    print(args.output, out["timed"],"timed exact checks;",out["primary"][-1])
