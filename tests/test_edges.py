"""Force EOS, corrections and bonus on a torch backend which uses the real DynamicCache."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import torch
from engine import decode
from policy import fit


class ScriptedModel:
    """Unknown histories predict 5; a stale KV suffix changes the target prediction."""
    def __init__(self, next_token):
        self.next_token=next_token
        self.device=torch.device("cpu")
        self.config=SimpleNamespace(eos_token_id=0,max_position_embeddings=32)

    def __call__(self,input_ids,past_key_values,use_cache,logits_to_keep):
        history=[]
        if use_cache:
            if past_key_values.get_seq_length():
                history=past_key_values.key_cache[0][0,0,:,0].int().tolist()
            kv=input_ids.float().reshape(1,1,-1,1)
            past_key_values.update(kv,kv,0)
        scores=[]
        for tok in input_ids[0].tolist():
            history.append(tok)
            row=torch.zeros(8)
            row[self.next_token(tuple(history))]=2.
            scores.append(row)
        return SimpleNamespace(logits=torch.stack(scores[-logits_to_keep:])[None])


class EdgeCases(unittest.TestCase):
    def test_forced_eos_bonus_rollback_and_limit(self):
        target={(7,):1,(7,1):2,(7,1,2):3,(7,1,2,3):0}
        tgt=ScriptedModel(lambda h:target.get(h,5))
        # Draft the full correct chain, err after one hit, or prematurely draft EOS.
        for mode in ("match","mismatch","draft_eos","miss_target_eos"):
            def drafter(h):
                if mode=="mismatch" and h==(7,1):
                    return 4
                if mode=="draft_eos" and h==(7,):
                    return 0
                if mode=="miss_target_eos" and h==(7,1,2,3):
                    return 6
                return target.get(h,5)
            for cache in (False,True):
                for k in (0,1,2,4,8):
                    for cap in (0,1,2,3,4,8):
                        with self.subTest(mode=mode,cache=cache,k=k,cap=cap):
                            ids,why,trace=decode(ScriptedModel(drafter),tgt,[7],cap,k,cache=cache)
                            self.assertEqual(ids,[1,2,3,0][:cap])
                            self.assertEqual(why,"eos" if cap>=4 else "limit")
                            self.assertEqual(sum(r[2] for r in trace),len(ids))
        ids,_,trace=decode(tgt,tgt,[7],8,1,cache=True)
        self.assertEqual([r[:3] for r in trace],[(1,1,2),(1,1,2)])
        self.assertEqual(ids,[1,2,3,0])

    def test_sparse_shrink_and_global_fallback(self):
        replay=[]
        for size,k,seconds in [(32,0,10),(32,1,9)]+[(128,0,10),(128,1,30)]*3:
            replay.append(dict(context=size,candidate=k,ids=[1]*4,ns=seconds*10**9,rounds=[0]*2))
        contexts=[32,128,256]
        self.assertEqual(fit(replay,[0,1],contexts,0)["choices"],{"32":1,"128":0,"256":0})
        self.assertEqual(fit(replay,[0,1],contexts,4)["choices"],{"32":0,"128":0,"256":0})

    def test_pooled_ratio_and_tie_rule(self):
        replay=[dict(context=32,candidate=k,ns=ns,ids=[1]*y,rounds=[0]) for k,y,ns in
                [(0,1,10),(0,9,90),(1,1,1),(1,9,210)]]
        self.assertEqual(fit(replay,[0,1],[32])["choices"]["32"],0)
        replay[2]["ns"],replay[3]["ns"]=10,90
        self.assertEqual(fit(replay,[1,0],[32])["choices"]["32"],0)


if __name__=="__main__":
    unittest.main()
