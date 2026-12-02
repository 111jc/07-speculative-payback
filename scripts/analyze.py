"""Validate complete paired windows, bootstrap by source document, and draw figures."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABEL = {"greedy":"Target greedy", "fixed_dev":"Fixed (dev)", "confidence_dev":"Confidence (dev)",
         "lookup":"Lookup", "shrink":"Shrinkage", "fixed_local":"Fixed (local)", "confidence_local":"Confidence (local)"}
COLORS = dict(zip(LABEL, ["#252a34","#3768a4","#228067","#b16b0a","#a43153","#74629b","#65852b"]))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def save_table(out, name, rows):
    with (out / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ci(values, alpha=.05):
    return [float(v) for v in np.quantile(values, [alpha/2, 1-alpha/2])]


def draws(docs, count, seed):
    rng = np.random.default_rng(seed)
    domain = np.array([r["domain"] for r in docs])
    index = [np.flatnonzero(domain == s) for s in sorted(set(domain))]
    return np.concatenate([rng.choice(ix,(count,len(ix)), replace=True) for ix in index], axis=1)


def costs(record):
    return {m:sum(c.values())/1e9 for m,c in record.items()}


def compare(base, alt, c0, c1, picks, alpha=.05):
    x = np.array([r["ns"]/1e9 for r in base])
    y = np.array([r["ns"]/1e9 for r in alt])
    a, b = c0+x.sum(), c1+y.sum()
    sim_a, sim_b = c0+x[picks].sum(axis=1), c1+y[picks].sum(axis=1)
    sim_d = sim_b-sim_a
    lo,hi = ci(sim_d,alpha)
    rl,rh = ci(100*sim_d/sim_a,alpha)
    return dict(base_s=float(a),method_s=float(b),delta_s=float(b-a),lo_s=lo,hi_s=hi,
                delta_pct=float((b/a-1)*100),lo_pct=rl,hi_pct=rh,
                base_setup_s=c0,method_setup_s=c1)


def load_streams(run, cfg, methods):
    all_rows = lines(run/"service.jsonl")
    blocks = lines(run/"blocks.jsonl")
    checks = lines(run/"checks.jsonl")
    manifest = lines(Path(__file__).resolve().parents[1]/"data/split.jsonl")
    tests = [r for r in manifest if r["split"] == "test"]
    streams, good = {}, {}
    for condition in [cfg["primary"], *cfg["sensitivity"]]:
        n = cfg["test_prompts"] if condition == cfg["primary"] else cfg["sensitivity_count"]
        expected = [r["doc"] for r in tests[:n]]
        streams[condition] = {}
        good[condition] = {}
        for method in methods:
            rows = [r for r in all_rows if r["condition"]==condition and r["method"]==method]
            if [r["doc"] for r in rows] != expected:
                raise ValueError(f"missing or reordered pairs: {condition} {method}")
            gates = [c for c in checks if c["condition"]==condition and method in c["methods"]]
            if [c["doc"] for c in gates] != expected:
                raise ValueError("incomplete pre-timing quality gate")
            stream_blocks = [r for r in blocks if r["condition"]==condition and r["method"]==method]
            for block in stream_blocks:
                group = [r for r in rows if r["block"]==block["block"]]
                if sum(r["ns"] for r in group)!=block["ns"] or len(group)!=block["docs"]:
                    raise ValueError("block wall and request boundaries disagree")
            if sum(b["docs"] for b in stream_blocks)!=len(rows):
                raise ValueError("missing timing blocks")
            for r in rows:
                assert sum(t[2] for t in r["rounds"]) == len(r["ids"]) <= r["cap"]
                assert r["ns"] > 0 and all(t[0]>=t[1] and t[2]>=1 for t in r["rounds"])
            good[condition][method] = all(r["ok"] for r in rows+gates)
            streams[condition][method] = rows
    return streams,good


def figures(out, curve, strata, grid):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.2,"axes.axisbelow":True,"figure.dpi":150})
    fig, (ax,bx) = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for m in LABEL:
        rows=[r for r in curve if r["method"]==m and r["eligible"]]
        if not rows:
            continue
        xs=[r["n"] for r in rows]
        ls="--" if m.endswith("_local") else "-"
        ax.plot([0]+xs,[rows[0]["method_setup_s"]]+[r["method_s"] for r in rows],
                color=COLORS[m],linestyle=ls,marker=".",label=LABEL[m])
    rows=[r for r in curve if r["method"]=="shrink" and r["eligible"]]
    xs=[r["n"] for r in rows]
    bx.fill_between(xs,[r["lo_s"] for r in rows],[r["hi_s"] for r in rows],color=COLORS["shrink"],alpha=.19,
                    label="Simultaneous 95% interval")
    bx.plot(xs,[r["delta_s"] for r in rows],color=COLORS["shrink"],marker="o",label="Shrinkage minus greedy")
    bx.axhline(0,color="#252a34",lw=1)
    if not rows:
        bx.text(.5,.6,"Token equivalence check failed",transform=bx.transAxes,ha="center")
    for a in (ax,bx):
        a.set_xlabel("Completed requests")
        a.set_xticks([0]+grid if a is ax else grid)
        a.set_ylabel("Wall time (s)" if a is ax else "Paired difference (s)")
    ax.set_title("Total time including one setup",loc="left",fontweight="bold")
    bx.set_title("Does calibration pay back?",loc="left",fontweight="bold")
    ax.legend(fontsize=8,ncol=2,frameon=False)
    bx.legend(fontsize=8,frameon=False)
    fig.savefig(out/"payback.png",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(8.5,5.7),layout="constrained",sharey=True)
    specs=[("context",32),("context",128),("cap",8),("cap",24)]
    for a,(key,val) in zip(axes.flat,specs):
        rows=[r for r in strata if r["field"]==key and r["value"]==val and r["eligible"]]
        if not rows:
            a.text(.5,.6,"Token equivalence check failed",transform=a.transAxes,ha="center")
        xs=[r["n"] for r in rows]
        a.fill_between(xs,[r["lo_s"] for r in rows],[r["hi_s"] for r in rows],color="#a43153",alpha=.2)
        a.plot(xs,[r["delta_s"] for r in rows],color="#a43153",marker=".")
        a.axhline(0,color="#252a34",lw=.8)
        a.set_xticks(xs)
        a.set_xlabel("Requests from this group")
        a.set_title(("Input length" if key=="context" else "Output cap")+f" = {val}",loc="left")
    for a in axes[:,0]:
        a.set_ylabel("Shrinkage minus greedy (s)")
    fig.suptitle("Length-specific payback with full setup cost · pointwise 95% intervals",fontsize=11)
    fig.savefig(out/"by_length.png",dpi=170)
    plt.close(fig)


def main(run,out):
    if read_json(run/"status.json")["state"] != "complete":
        raise ValueError("incomplete run cannot produce a complete-study report")
    cfg = read_json(run/"config.json")
    cf = read_json(run/"costs.json")
    c = costs(cf["deployment"])
    dev = costs(cf["development"])
    pol = read_json(run/"policies.json")
    streams,good = load_streams(run,cfg,LABEL)
    primary = cfg["primary"]
    p = streams[primary]
    grid = cfg["grid"]
    B = cfg["bootstrap"]
    out.mkdir(parents=True,exist_ok=True)
    core,curve,strata,steady,sens,devcost = [],[],[],[],[],[]
    block_check=[]
    for n in grid:
        base = p["greedy"][:n]
        picks = draws(base,B,cfg["seed"]+n)
        for m in LABEL:
            record=compare(base,p[m][:n],c["greedy"],c[m],picks,.05/len(grid))
            curve.append(dict(n=n,method=m,eligible=good[primary]["greedy"] and good[primary][m],**record))
        block_size=cfg["block_size"]
        def block_totals(rows):
            return [dict(ns=sum(r["ns"] for r in rows[i:i+block_size])) for i in range(0,len(rows),block_size)]
        xb,yb=block_totals(base),block_totals(p["shrink"][:n])
        block_idx=np.random.default_rng(cfg["seed"]+n).integers(0,len(xb),size=(B,len(xb)))
        check=compare(xb,yb,c["greedy"],c["shrink"],block_idx,.05/len(grid))
        block_check.append(dict(n=n,blocks=len(xb),eligible=good[primary]["greedy"] and good[primary]["shrink"],**check))
        for key in ("context","cap"):
            for v in sorted({r[key] for r in base}):
                x=[r for r in base if r[key]==v]
                y=[r for r in p["shrink"][:n] if r[key]==v]
                idx=draws(x,B,cfg["seed"]+n+v)
                rec=compare(x,y,c["greedy"],c["shrink"],idx)
                strata.append(dict(field=key,value=v,global_prefix=n,n=len(x),eligible=good[primary]["shrink"] and good[primary]["greedy"],**rec))
    for m in LABEL:
        idx=draws(p[m],B,cfg["seed"]+grid[-1])
        rec=compare(p[m],p["shrink"],c[m],c["shrink"],idx)
        core.append(dict(baseline=m,method="shrink",n=len(p[m]),eligible=good[primary][m] and good[primary]["shrink"],**rec))
        if m in dev:
            rec=compare(p[m],p["shrink"],c[m]+dev[m],c["shrink"],idx)
            devcost.append(dict(baseline=m,n=len(p[m]),dev_search_s=dev[m],**rec))
    matched_sensitivity=[]
    for condition, by_method in streams.items():
        n=len(by_method["greedy"])
        idx=draws(by_method["greedy"],B,cfg["seed"]+n)
        sensitivity_n=cfg["sensitivity_count"]
        shared_base=by_method["greedy"][:sensitivity_n]
        shared_idx=draws(shared_base,B,cfg["seed"]+sensitivity_n)
        for m,rows in by_method.items():
            ns=np.array([r["ns"] for r in rows])/1e9
            tokens=np.array([len(r["ids"]) for r in rows])
            tps=tokens.sum()/ns.sum()
            tl,th=ci(tokens[idx].sum(axis=1)/ns[idx].sum(axis=1))
            p95=np.quantile(ns,.95)
            pl,ph=ci(np.quantile(ns[idx],.95,axis=1))
            steady.append(dict(condition=condition,method=m,requests=n,eligible=good[condition][m],
                               tokens=int(tokens.sum()),service_s=float(ns.sum()),tokens_s=float(tps),tps_lo=tl,tps_hi=th,
                               p95_s=float(p95),p95_lo=pl,p95_hi=ph))
            rec=compare(by_method["greedy"],rows,0,0,idx)
            sens.append(dict(condition=condition,method=m,n=n,eligible=good[condition]["greedy"] and good[condition][m],**rec))
            rec=compare(shared_base,rows[:sensitivity_n],0,0,shared_idx)
            matched_sensitivity.append(dict(condition=condition,method=m,n=sensitivity_n,
                        eligible=good[condition]["greedy"] and good[condition][m],**rec))
    estim=[dict(method=m,**r) for m,policy in pol.items() for r in policy["estimates"]]
    shape=[]
    for context in cfg["context_lengths"]:
        for cap in cfg["output_caps"]:
            base=[r for r in p["greedy"] if r["context"]==context and r["cap"]==cap]
            alt=[r for r in p["shrink"] if r["context"]==context and r["cap"]==cap]
            idx=draws(base,B,cfg["seed"]+context+cap)
            rec=compare(base,alt,c["greedy"],c["shrink"],idx)
            shape.append(dict(context=context,cap=cap,n=len(base),eligible=good[primary]["greedy"] and good[primary]["shrink"],**rec))
    costtable=[dict(method=m,**{k:v/1e9 for k,v in q.items()},total_s=c[m],offline_dev_s=dev.get(m,0)) for m,q in cf["deployment"].items()]
    for row in costtable:
        for k in ("warm","sweep","fit"):
            row[k+"_s"]=row.pop(k+"_ns")
    for name,data in [("core",core),("curve",curve),("by_length",strata),("steady",steady),
                      ("service_contrasts",sens),("local_dev_costs",devcost),("calibration_estimates",estim),
                      ("costs",costtable),("by_shape",shape),("matched_sensitivity",matched_sensitivity),
                      ("block_sensitivity",block_check)]:
        save_table(out,name,data)
    verdict = [r for r in curve if r["method"]=="shrink"]
    def first(metric, margin):
        for j,row in enumerate(verdict):
            if row["eligible"] and row[metric]<margin:
                return [0 if j==0 else grid[j-1],row["n"]]
        return None
    checks=lines(run/"checks.jsonl")
    synthetic=lines(run/"synthetic.jsonl")
    service=lines(run/"service.jsonl")
    padded=set(read_json(run/"tokenizer.json")["unmapped_columns"])
    result=dict(grid=grid,first_supported=first("hi_s",0),first_meaningful=first("hi_pct",-5),
                eligible=good,small=read_json(run/"small.json"),synthetic_cases=len(synthetic),
                prechecks=len(checks),precheck_failures=sum(not r["ok"] for r in checks),
                timed_requests=len(service),timed_failures=sum(not r["ok"] for r in service),
                unmapped_generated=sum(token in padded for r in service for token in r["ids"]),
                primary_unique_eos=sum(r["stop"]=="eos" for r in p["greedy"]),
                selected={m:q["choices"] for m,q in pol.items()})
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
    figures(out,curve,strata,grid)
    print(json.dumps({k:result[k] for k in ("grid","first_supported","first_meaningful","timed_requests","timed_failures")}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,default=Path("runs/ryzen8845hs"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    main(args.run,args.out)
