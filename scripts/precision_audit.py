"""Teacher-forced real Pythia paths. Timing is deliberately outside the serving study."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, DynamicCache
from engine import CallState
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
    summary=dict(documents=len(cases),positions=len(rows),fp32_reference_diff=sum(r["gold"]!=r["fp32"]["serial"]["id"] for r in rows),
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
