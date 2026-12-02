"""Teacher-forced real Pythia paths. Timing is deliberately outside the serving study."""
import argparse
import csv
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, DynamicCache
from engine import CallState, decode, reference
from fetch_models import PRIVATE


def describe(logits):
    x=logits.float()
    vals,idx=x.topk(2)
    return dict(id=int(x.argmax()), top2_ids=idx.tolist(), top2=vals.tolist(),
                margin=float(vals[0]-vals[1]), tied_max=int((x==vals[0]).sum()))


@torch.inference_mode()
def run_audit(run,out):
    cfg=json.loads((run/"config.json").read_text())
    torch.set_num_threads(cfg["torch_threads"])
    torch.set_num_interop_threads(cfg["interop_threads"])
    torch.use_deterministic_algorithms(True)
    device=torch.device(cfg["device"])
    requests=[json.loads(s) for s in (PRIVATE/"requests.jsonl").read_text().splitlines()]
    cases=[r for r in requests if r["split"]=="test"][:8]
    refs={r["doc"]:r["reference"] for r in map(json.loads,(run/"checks.jsonl").read_text().splitlines())
          if r["condition"]==cfg["primary"]}
    model=AutoModelForCausalLM.from_pretrained(PRIVATE/"410m",torch_dtype=torch.float32,
              local_files_only=True,attn_implementation="eager").to(device).eval()
    # Use actual model logits and designate a known continuation as a temporary
    # stop ID. This exercises early termination even if no natural EOS occurs.
    out.mkdir(parents=True,exist_ok=True)
    draft=AutoModelForCausalLM.from_pretrained(PRIVATE/"70m",torch_dtype=torch.float32,
              local_files_only=True,attn_implementation="eager").to(device).eval()
    original=(model.config.eos_token_id,model.generation_config.eos_token_id,draft.config.eos_token_id)
    stop_cases=[]
    q=cases[0]
    try:
        for stop in dict.fromkeys(refs[q["doc"]][:3]):
            model.config.eos_token_id=model.generation_config.eos_token_id=draft.config.eos_token_id=stop
            for cache in (True,False):
                plain=reference(model,q["ids"],8,cache)
                for k in (0,1,4):
                    ids,reason,trace=decode(draft,model,q["ids"],8,k,cache=cache)
                    stop_cases.append(dict(doc=q["doc"],temporary_stop_id=stop,original_eos=original[0],
                        cache=cache,k=k,reference=plain[0],actual=ids,reason=reason,
                        rounds=[r[:3] for r in trace],ok=(ids,reason)==plain and reason=="eos"))
    finally:
        model.config.eos_token_id,model.generation_config.eos_token_id,draft.config.eos_token_id=original
    del draft
    (out/"forced_stop.jsonl").write_text("".join(json.dumps(r)+"\n" for r in stop_cases),
                                         encoding="utf-8",newline="\n")
    positions={}
    for name,dtype in [("fp32",torch.float32),("bf16",torch.bfloat16)]:
        model.to(dtype=dtype)
        for q in cases:
            ids=refs[q["doc"]][:8]
            h=q["ids"]
            state=CallState(model,device,DynamicCache())
            block=CallState(model,device,None).scores(h+ids[:-1], len(ids))
            for j in range(len(ids)):
                serial=state.scores(h+ids[:j],1)[0]
                b=describe(block[j])
                s=describe(serial)
                rec=positions.setdefault((q["doc"],j),dict(doc=q["doc"],offset=j,gold=ids[j]))
                rec[name]=dict(serial=s,block=b,max_logit_abs_diff=float((serial.float()-block[j].float()).abs().max()))
    rows=list(positions.values())
    for r in rows:
        for name in ["fp32","bf16"]:
            r[name]["shape_flip"]=r[name]["serial"]["id"]!=r[name]["block"]["id"]
        r["dtype_flip"]=r["fp32"]["serial"]["id"]!=r["bf16"]["serial"]["id"]
    out.mkdir(parents=True,exist_ok=True)
    (out/"precision_positions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),
                                                 encoding="utf-8",newline="\n")
    with (out/"precision_disagreements.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.writer(file,lineterminator="\n")
        writer.writerow(["doc","offset","comparison","left_id","right_id","left_ties","right_ties","left_margin","right_margin"])
        for r in rows:
            for label,left,right in [("fp32_serial_block",r["fp32"]["serial"],r["fp32"]["block"]),
                    ("bf16_serial_block",r["bf16"]["serial"],r["bf16"]["block"]),
                    ("serial_fp32_bf16",r["fp32"]["serial"],r["bf16"]["serial"])]:
                if left["id"]!=right["id"]:
                    writer.writerow([r["doc"],r["offset"],label,left["id"],right["id"],left["tied_max"],
                                     right["tied_max"],left["margin"],right["margin"]])
    summary=dict(documents=len(cases),positions=len(rows),forced_stop_cases=len(stop_cases),
                 forced_stop_disagreements=sum(not r["ok"] for r in stop_cases),
                 fp32_reference_diff=sum(r["gold"]!=r["fp32"]["serial"]["id"] for r in rows),
                 cross_dtype_serial_flips=sum(r["dtype_flip"] for r in rows))
    for name in ["fp32","bf16"]:
        summary[name]=dict(shape_flips=sum(r[name]["shape_flip"] for r in rows),
                          serial_tied_positions=sum(r[name]["serial"]["tied_max"]>1 for r in rows),
                          block_tied_positions=sum(r[name]["block"]["tied_max"]>1 for r in rows),
                          max_logit_abs_diff=max(r[name]["max_logit_abs_diff"] for r in rows),
                          min_serial_margin=min(r[name]["serial"]["margin"] for r in rows))
    (out/"precision_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=Path("runs/ryzen8845hs"))
    p.add_argument("--out",type=Path,default=Path("evidence"))
    a=p.parse_args()
    run_audit(a.run,a.out)
