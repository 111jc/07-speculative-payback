"""Fill the empirical sections of the Chinese manuscript using archived measurements."""
from pathlib import Path
import csv
import json
import re
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/"results"
RUN=ROOT/"runs/ryzen8845hs"
NAMES={"greedy":"纯目标贪心","fixed_dev":"开发固定 k","confidence_dev":"开发置信度",
       "lookup":"普通分档表","shrink":"收缩分档表","fixed_local":"本地全局 k","confidence_local":"本地置信度"}


def table(name):
    with (RESULT/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def f(row,key,places=2):
    return f"{float(row[key]):.{places}f}"


def interval(row,unit="s"):
    return f"[{float(row['lo_'+unit]):+.2f}, {float(row['hi_'+unit]):+.2f}]"


def md(headers,body):
    return "\n".join(["|"+"|".join(headers)+"|","|"+"|".join(["---"]*len(headers))+"|"]+
                     ["|"+"|".join(map(str,x))+"|" for x in body])


def main():
    summary=read(RESULT/"summary.json")
    curve=[r for r in table("curve") if r["method"]=="shrink"]
    base=curve[-1]
    if not all(r["eligible"]=="True" for r in curve):
        conclusion="主流存在词元分歧，性能结论未通过质量门槛"
    elif summary["first_supported"] is None:
        conclusion="在测量范围内未回本"
    else:
        left,right=summary["first_supported"]
        conclusion=f"首次有统计支持的回本区间为 ({left}, {right}] 条请求"
    sel=summary["selected"]
    abstract=(f"在 Ryzen 7 8845HS 上，我们用 8 条独立提示为 Pythia-70M/410M 做了设备校准，并在 "
              f"32 篇留出文档上逐请求配对。含一次预热和校准，收缩分档表用了 **{f(base,'method_s')} 秒**，"
              f"纯目标贪心为 **{f(base,'base_s')} 秒**，差 {float(base['delta_s']):+.2f} 秒"
              f"（四点同时 95% 区间 {interval(base)}）。**{conclusion}。**")
    costlist=table("costs")
    charges={r["method"]:r for r in costlist}
    c=charges["shrink"]
    primary=(f"收缩表单次部署成本为 **{f(c,'total_s')} 秒**，其中预热 {f(c,'warm_s')} 秒、"
             f"五个 k 对八篇提示的搜索 {f(c,'sweep_s')} 秒、拟合 {f(c,'fit_s',6)} 秒。"
             f"纯目标仅需预热 {f(charges['greedy'],'warm_s')} 秒。\n\n")
    primary+=md(["累计请求 N","纯贪心 T（秒）","收缩 T（秒）","差（秒）","同时 95% 区间（秒）","相对差"],
                [[r["n"],f(r,"base_s"),f(r,"method_s"),f"{float(r['delta_s']):+.2f}",interval(r),
                  f"{float(r['delta_pct']):+.1f}%"] for r in curve])
    primary+=f"\n\n{conclusion}。各点为实际运行的累计墙钟。"
    if base["eligible"]=="True" and float(base["lo_s"])>0:
        primary+="32 条请求处的区间下界高于零，支持含校准总耗时增加。"
    elif base["eligible"]=="True" and float(base["lo_s"])<=0<=float(base["hi_s"]):
        primary+=" 32 条请求端点的区间跨零，数据不足以判定该端点的收益方向。"
    if float(c["total_s"])>float(base["base_s"]):
        primary+=(f"仅收缩策略的一次部署费用就已超过纯贪心完成全部 32 条请求的时间，"
                  f"两者相差 {float(c['total_s'])-float(base['base_s']):.2f} 秒。")
    primary+=" [逐点及相对区间](results/curve.csv) · [计时块](runs/ryzen8845hs/blocks.jsonl)"
    bc=table("block_sensitivity")[-1]
    primary+=(f"\n\n考虑同一计时块内的请求可能共享时钟或负载波动，另以四条连续请求为单位重采样。"
              f"N=32 只有 {bc['blocks']} 个配对块，此项敏感性分析的同时 95% 区间为 {interval(bc)} 秒。"
              " [按整块重采样](results/block_sensitivity.csv)")
    s=summary["small"]
    tok=read(RUN/"tokenizer.json")
    num=read(ROOT/"evidence/precision_summary.json")
    quality=(f"两模型有 {tok['vocab_size']:,} 个完全一致的已映射词元，输出头均有 {tok['head_width']:,} 列，"
             f"BOS/EOS/UNK 共用 ID 0，原模型未设置 PAD。服务输出落入填充列的次数为 {summary['unmapped_generated']}。"
             f"三元词表完成 {s['round_checks']:,} 次一轮枚举和 {s['adaptive_generations']:,} 次自适应完整生成。"
             f"真实模型先跑 {summary['synthetic_cases']} 个合成边界用例。按文档、条件和实际动作去重后，计时前共比较 "
             f"{summary['prechecks']} 次，其中 {summary['precheck_failures']} 次分歧。七种方法共 {summary['timed_requests']} 次实测请求，"
             f"完整 ID 序列或 EOS 终止原因与目标不一致的次数为 {summary['timed_failures']}。"
             f"主测试中 {summary['primary_unique_eos']}/32 条由 EOS 提前或在边界终止。另在真实权重上临时指定已知续写词元为停止 ID，"
             f"主动触发的 {num['forced_stop_cases']} 个缓存/草稿长度用例中有 {num['forced_stop_disagreements']} 个分歧。"
             " [逐请求差分](runs/ryzen8845hs/checks.jsonl) · [小词表及反例](runs/ryzen8845hs/small.json) · [强制终止用例](evidence/forced_stop.jsonl)\n\n"
             f"**精度与并列。** 另取前 {num['documents']} 篇真实测试文档各至多八个目标前缀，固定历史，"
             f"对比相同精度下的整块与逐 token 目标预测。{num['positions']} 个位置中，FP32 出现 "
             f"{num['fp32']['shape_flips']} 次 argmax 改变，BF16 出现 {num['bf16']['shape_flips']} 次。"
             f"改变精度后，两种精度的逐步 argmax 有 {num['cross_dtype_serial_flips']} 处不同。"
             f"逐步路径的最大值精确并列位置数分别为 {num['fp32']['serial_tied_positions']} 和 "
             f"{num['bf16']['serial_tied_positions']}。合成反例中，1 与 1+2⁻²⁶ 在 FP64 下选择 ID 1，"
             f"转成 FP32 后产生并列，按规则选择 ID 0。主计时全程使用 FP32。")
    with (ROOT/"evidence/precision_disagreements.csv").open(encoding="utf-8",newline="") as file:
        flip=next((r for r in csv.DictReader(file) if r["comparison"]=="bf16_serial_block"),None)
    if flip:
        quality+=(f"真实 BF16 例子见 `{flip['doc']}` 的第 {int(flip['offset'])+1} 个输出位置。逐步和块状前向分别选中 "
                  f"ID {flip['left_id']}、{flip['right_id']}，两条路径达到最大值的词元数分别为 "
                  f"{flip['left_ties']}、{flip['right_ties']}。")
    quality+=" [真实位置级数值记录](evidence/precision_positions.jsonl) · [实际分歧清单](evidence/precision_disagreements.csv)"
    core=[r for r in table("core") if r["baseline"]!="shrink"]
    contrasts=(f"开发集固定策略选 k={sel['fixed_dev']['all']}，置信度阈值为 {sel['confidence_dev']['all']}。"
               f"本地收缩表在 32/128 输入上依次选 k={sel['shrink']['32']}/{sel['shrink']['128']}，"
               f"普通表选 {sel['lookup']['32']}/{sel['lookup']['128']}。本地全局固定选 {sel['fixed_local']['all']}，"
               f"本地置信度阈值为 {sel['confidence_local']['all']}。\n\n")
    grid_evidence=[r for r in table("calibration_estimates") if r["method"]=="fixed_dev"]
    dev0=next(r for r in grid_evidence if int(r["candidate"])==0)
    dev8=next(r for r in grid_evidence if int(r["candidate"])==8)
    contrasts+=(f"开发集提供了一个反例。k 从 0 增到 8，每轮实际提交从 {f(dev0,'tokens_per_round')} "
                f"增至 {f(dev8,'tokens_per_round')} 个，但完成相同 {dev8['tokens']} 个输出 "
                f"token 的服务时间从 {int(dev0['ns'])/1e9:.2f} 秒变为 {int(dev8['ns'])/1e9:.2f} 秒。\n\n")
    contrasts+=md(["对照","对照 T（秒）","收缩 T（秒）","收缩−对照（秒）与 95% 区间","相对差与 95% 区间（%）","一次费用 对照／收缩（秒）"],
                  [[NAMES[r["baseline"]],f(r,"base_s"),f(r,"method_s"),f"{float(r['delta_s']):+.2f} {interval(r)}",
                    f"{float(r['delta_pct']):+.1f} {interval(r,'pct')}",f"{f(r,'base_setup_s')} / {f(r,'method_setup_s')}"] for r in core])
    contrasts+="\n\n表中 N=32。若将同机开发搜索费也计入部署，"
    contrasts+="，".join(f"{NAMES[r['baseline']]}共需 {f(r,'base_s')} 秒" for r in table("local_dev_costs"))+"。"
    if sel["shrink"]==sel["lookup"]:
        contrasts+="两张分档表选择相同动作，二者独立复测的时间差包含时段波动，无法据此辨识收缩规则的服务收益。"
    else:
        ab=next(r for r in core if r["baseline"]=="lookup")
        contrasts+=f"同预算下，收缩改变了部分档位的动作，较普通表的累计差为 {float(ab['delta_s']):+.2f} 秒，95% 区间 {interval(ab)}。"
    contrasts+=" [原始成本与开发费用](results/costs.csv) · [各档轮级估计](results/calibration_estimates.csv)\n\n"
    steady=[r for r in table("steady") if r["condition"]=="kv"]
    contrasts+=md(["方法","输出 token","服务墙钟（秒）","稳态 token/s [95%]","请求 p95 秒 [95%]"],
                 [[NAMES[r["method"]],r["tokens"],f(r,"service_s"),f"{f(r,'tokens_s')} [{f(r,'tps_lo')}, {f(r,'tps_hi')}]",
                   f"{f(r,'p95_s')} [{f(r,'p95_lo')}, {f(r,'p95_hi')}]"] for r in steady])
    service=next(r for r in table("service_contrasts") if r["condition"]=="kv" and r["method"]=="shrink")
    contrasts+=(f"\n\n仅看 32 条留出请求的服务时间，收缩表相对纯目标的差为 "
                f"{float(service['delta_s']):+.2f} 秒，点态 95% 区间 {interval(service)}。"
                "主指标还需加上两种部署费用之差。")
    if float(service["hi_s"])<0:
        contrasts+="这批文档的服务阶段有统计支持的节省。"
    elif float(service["lo_s"])>0:
        contrasts+=" 这批文档的服务阶段也发生了有统计支持的退化。"
    else:
        contrasts+=" 区间跨零，稳态服务耗时的改善证据不足。"
    if sel["fixed_dev"]["all"]==0:
        repeat=next(r for r in table("service_contrasts") if r["condition"]=="kv" and r["method"]=="fixed_dev")
        contrasts+=(f"开发集选出的固定 k=0 与纯目标执行相同的模型调用。它们分别计时，"
                    f"32 条请求的服务差为 {float(repeat['delta_s']):+.2f} 秒，"
                    f"95% 区间 {interval(repeat)}，提供了同动作复测的波动参照。")
    contrasts+=" [服务时间对照](results/service_contrasts.csv)"
    sens="按相同输入长度或输出上限从主序列中取子流，每种部署仍支付全部一次费用。以下各组末点均为 16 条，区间为点态 95%。\n\n"
    lengths=[r for r in table("by_length") if int(r["global_prefix"])==32]
    sens+=md(["子流","纯贪心 T（秒）","收缩 T（秒）","绝对差与区间（秒）","相对差"],
             [[("输入 " if r["field"]=="context" else "输出上限 ")+r["value"],f(r,"base_s"),f(r,"method_s"),
               f"{float(r['delta_s']):+.2f} {interval(r)}",f"{float(r['delta_pct']):+.1f}%"] for r in lengths])
    sens+="\n\n各输入×输出上限组合另列八条请求的结果。[四种请求形状](results/by_shape.csv) · [各组服务量曲线](results/by_length.csv)\n\n"
    sens+="以下三种条件使用相同的前八篇文档和主条件冻结的策略，仅比较服务窗口。CPU 施压是在同一台机器启动两个独立的忙算进程。\n\n"
    cn={"kv":"KV 开／自然负载","recompute":"KV 关／自然负载","contended":"KV 开／额外两进程"}
    ss=[r for r in table("matched_sensitivity") if r["method"]=="shrink"]
    sens+=md(["条件","纯贪心服务（秒）","收缩服务（秒）","绝对差与区间（秒）","相对差"],
             [[cn[r["condition"]],f(r,"base_s"),f(r,"method_s"),f"{float(r['delta_s']):+.2f} {interval(r)}",
               f"{float(r['delta_pct']):+.1f}%"] for r in ss])
    blocks=rows(RUN/"blocks.jsonl")
    med={cond:median(r["cpu_percent"] for r in blocks if r["condition"]==cond) for cond in cn}
    sens+=f"\n\n三种条件的系统 CPU 利用率快照中位数依次为 {med['kv']:.1f}%、{med['recompute']:.1f}%、{med['contended']:.1f}%。各条件顺序执行，自然负载随时段变化，因而应以同一条件内的配对差解释结果。"
    cal_snap=next(r for r in rows(RUN/"profile_wall.jsonl") if r["phase"]=="cal_k")
    sens+=(f"选择 k 的校准窗口末记录系统 CPU 利用率 {cal_snap['cpu_percent']:.1f}%，可用物理内存 "
           f"{cal_snap['available_bytes']/2**30:.2f} GiB。这笔实测成本条件于当时的机器负载。"
           " [同文档服务对照](results/matched_sensitivity.csv) · [负载日志](runs/ryzen8845hs/blocks.jsonl)")
    nxt=("能区分“校准成本过高”和“稳态就没有可重复的优势”的下一项实验，是锁定当前设备、固定输出内容，"
         "把同一时段的标定与盲测重复在独立校准集上，再将两条服务流延长到 64、128、256、512 条。"
         "长服务量协议按文档聚类，处理全部实际请求后才判断回本，可与独立校准重复组合。"
         "第二设备可在相同模型、划分和预算下独立重测。 [长服务量运行配置](protocols/volume512.md)")
    path=ROOT/"PAPER.md"
    paper=path.read_text(encoding="utf-8")
    for name,value in [("abstract",abstract),("quality",quality),("primary",primary),("contrasts",contrasts),
                       ("sensitivity",sens),("next",nxt)]:
        pattern=f"<!-- {name} -->.*?<!-- /{name} -->"
        paper,count=re.subn(pattern,lambda _:f"<!-- {name} -->\n{value}\n<!-- /{name} -->",paper,flags=re.S)
        assert count==1
    path.write_text(paper,encoding="utf-8",newline="\n")


if __name__=="__main__":
    main()
