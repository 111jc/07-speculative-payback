"""Emit the language-neutral IEEE results from the original tables and independent audit."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"paper/generated"


def table(name):
    with (ROOT/"results"/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def num(v):
    return format(float(v),".2f")


def ci(r,lo="lo_s",hi="hi_s"):
    return "$["+num(r[lo])+r",\, "+num(r[hi])+"]$"


def write(name,lines):
    macros={"grid-rows":"GridRows","core-rows":"CoreRows","length-rows":"LengthRows"}
    if name in macros:
        lines=["\\newcommand{\\"+macros[name]+"}{%",*lines,"}"]
    (OUT/(name+".tex")).write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")


def main(layout=False):
    OUT.mkdir(parents=True,exist_ok=True)
    baselines={"greedy":("Target greedy","纯目标贪心"),"fixed_dev":("Fixed, development","开发固定"),
               "confidence_dev":("Confidence, development","开发置信度"),"lookup":("Local lookup","普通本地表"),
               "shrink":("Local shrinkage","收缩本地表"),"fixed_local":("Fixed, local","本地全局固定"),
               "confidence_local":("Confidence, local","本地置信度")}
    core={r["baseline"]:r for r in table("core")}
    steady={r["method"]:r for r in table("steady") if r["condition"]=="kv"}
    curves=[r for r in table("curve") if r["method"]=="shrink"]
    c={r["method"]:r for r in table("costs")}
    sens={r["condition"]:r for r in table("matched_sensitivity") if r["method"]=="shrink"}
    pure=next(r for r in table("service_contrasts") if r["condition"]=="kv" and r["method"]=="shrink")
    dev={r["baseline"]:r for r in table("local_dev_costs")}
    summ=load("results/summary.json")
    prec=load("evidence/precision_summary.json")
    tok=load("runs/ryzen8845hs/tokenizer.json")
    last=curves[-1]
    vals=dict(ServiceG=num(steady["greedy"]["service_s"]),ServiceS=num(steady["shrink"]["service_s"]),
              SetupS=num(c["shrink"]["total_s"]),TotalS=num(last["method_s"]),TotalG=num(last["base_s"]),
              DeltaMain=num(last["delta_s"]),CIMain=ci(last),ServiceDiff=num(pure["delta_s"]),ServiceCI=ci(pure),
              CalWarm=num(c["shrink"]["warm_s"]),CalSweep=num(c["shrink"]["sweep_s"]),
              ExcessSetup=num(float(c["shrink"]["total_s"])-float(last["base_s"])),
              BlockCI=ci(table("block_sensitivity")[-1]),DevFixedCharged=num(dev["fixed_dev"]["base_s"]),
              DevConfCharged=num(dev["confidence_dev"]["base_s"]),OutputN=steady["greedy"]["tokens"],
              RoundCount=f"{summ['small']['round_checks']:,}",GenCount=f"{summ['small']['adaptive_generations']:,}",
              VocabN=f"{tok['vocab_size']:,}",HeadN=f"{tok['head_width']:,}",TimedChecks=summ["timed_requests"],
              PreChecks=summ["prechecks"],NumPos=prec["positions"],ForcedChecks=prec["forced_stop_cases"],
              SensKV=num(sens["kv"]["delta_s"]),SensOff=num(sens["recompute"]["delta_s"]),
              SensLoad=num(sens["contended"]["delta_s"]),LoadCI=ci(sens["contended"]))
    write("values",[f"\\newcommand{{\\{k}}}{{{v}}}" for k,v in vals.items()])
    write("grid-rows",[" & ".join([r["n"],num(r["base_s"]),num(r["method_s"]),num(r["delta_s"]),ci(r)])+r"\\"
                       for r in curves])
    core_rows=[]
    for key,(en,zh) in baselines.items():
        x=core[key];s=steady[key]
        core_rows.append(" & ".join([r"\B{"+en+"}{"+zh+"}",num(x["base_setup_s"]),num(x["base_s"]),
          num(x["delta_s"]),ci(x),num(x["delta_pct"]),num(s["tokens_s"]),num(s["p95_s"])])+r"\\")
    write("core-rows",core_rows)
    bylen=[]
    for r in table("by_length"):
        if r["global_prefix"]!="32": continue
        label=r"\B{Input}{输入}" if r["field"]=="context" else r"\B{Output cap}{输出上限}"
        bylen.append(" & ".join([label+" "+r["value"],num(r["base_s"]),num(r["method_s"]),ci(r)])+r"\\")
    write("length-rows",bylen)
    path=ROOT/"audit/repeat-summary.json"
    if not path.exists():
        if not layout: raise FileNotFoundError(path)
        write("replication",[r"\B{The verification run is in progress.}{独立复跑进行中。}"])
        return
    q=json.loads(path.read_text())
    p=q["primary"][-1];choice=q["selected"]["shrink"]
    pos=[str(r["n"]) for r in q["primary"] if r["simul_hi_s"]<0]
    verdict=("The first supported grid point was "+pos[0]+".","首次回本获得支持的网格点为 "+pos[0]+"。") if pos else (
        "None of its four grid points supported payback.","复跑的四个网格点也均未支持回本。")
    a,b,g,s,d,lo,hi=map(num,[q["costs_s"]["shrink"],q["service_s"]["shrink"],
                p["greedy_s"],p["shrink_s"],p["delta_s"],p["simul_lo_s"],p["simul_hi_s"]])
    raw=q["selected"]["lookup"]
    ab=q["contrasts_at_max_n"]["lookup"]
    en=(f"A fresh locked environment reran development search, eight-prompt calibration and all seven policies "
        f"on the original 32 documents with KV caching. The new table chose $k={choice['32']},{choice['128']}$ "
        f"for short and long inputs. Its setup was {a} s and its service time was {b} s. "
        f"At 32 requests the totals were {s} s for shrinkage and {g} s for greedy, a difference of {d} s "
        f"(simultaneous 95\\% interval $[{lo},\\,{hi}]$). {verdict[0]} All {q['timed']} timed outputs "
        "matched the reference. This is a new timing session on the same documents and machine.")
    zh=(f"在新的锁定环境中重新执行开发搜索、八提示校准，并在原 32 篇文档上开启 KV 缓存实跑七种策略。"
        f"新表为短、长输入选 $k={choice['32']},{choice['128']}$，一次费用为 {a} 秒，服务时间为 {b} 秒。"
        f"在 32 条请求处，收缩表与纯贪心总时间分别为 {s} 与 {g} 秒，差 {d} 秒"
        f"（同时 95\\% 区间 $[{lo},\\,{hi}]$）。{verdict[1]}全部 {q['timed']} 次计时输出与参考一致。"
        "这是同一机器与文档上的新计时时段。")
    en+=(f" Ordinary lookup chose $k={raw['32']},{raw['128']}$ in the rerun; its contrast with shrinkage "
         f"was {num(ab['total_difference_s'])} s (shrinkage minus lookup, pointwise 95\\% interval {ci(ab)}). "
         "The policy change and interval describe this second timing session.")
    zh+=(f"复跑的普通表选择 $k={raw['32']},{raw['128']}$。收缩表减普通表的总耗时差为 "
         rf"{num(ab['total_difference_s'])} 秒（点态 95\% 区间 {ci(ab)}）。"
         "策略变化和区间只描述第二个计时时段。")
    write("replication",[r"\B{"+en+"}{"+zh+"}"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--layout-only",action="store_true")
    main(p.parse_args().layout_only)
