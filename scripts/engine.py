"""Greedy verification with a single target call per round and explicit KV rollback."""
from dataclasses import dataclass
import hashlib
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from fetch_models import PRIVATE


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def decision(proposed, predicted, eos, remaining):
    """predicted[i] is target argmax after history + proposed[:i]."""
    if remaining == 0:
        return [], 0
    if len(predicted) != len(proposed) + 1:
        raise ValueError("one target row for each proposal and one bonus row required")
    committed = []
    accepted = 0
    for i, token in enumerate(proposed):
        actual = predicted[i]
        committed.append(actual)
        accepted += int(token == actual)
        if token != actual or actual == eos or len(committed) == remaining:
            return committed, accepted
    committed.append(predicted[-1])
    return committed, accepted


def greedy(scores):
    # torch.argmax returns the first maximum on the ordered ID dimension.
    return scores.argmax(dim=-1)


def load_pair(device):
    tokens = [AutoTokenizer.from_pretrained(PRIVATE / s, local_files_only=True) for s in ("70m", "410m")]
    ta, tb = tokens
    vocab = ta.get_vocab()
    assert vocab == tb.get_vocab() and len(set(vocab.values())) == len(vocab)
    assert ta.get_added_vocab() == tb.get_added_vocab()
    assert ta.special_tokens_map == tb.special_tokens_map and ta.all_special_ids == tb.all_special_ids
    assert ta.backend_tokenizer.to_str() == tb.backend_tokenizer.to_str()
    for idx in vocab.values():
        assert ta.convert_ids_to_tokens(idx) == tb.convert_ids_to_tokens(idx)
    models = [AutoModelForCausalLM.from_pretrained(PRIVATE / size, local_files_only=True,
              torch_dtype=torch.float32, attn_implementation="eager").to(device).eval()
              for size in ("70m", "410m")]
    for field in ("bos_token_id", "eos_token_id", "pad_token_id", "vocab_size", "max_position_embeddings"):
        assert getattr(models[0].config, field) == getattr(models[1].config, field)
    assert ta.eos_token_id == models[1].config.eos_token_id
    assert ta.bos_token_id == models[1].config.bos_token_id
    widths = [m.get_output_embeddings().weight.shape[0] for m in models]
    assert widths[0] == widths[1] and max(vocab.values()) < widths[0]
    tie = greedy(torch.tensor([[0., 2., 2.], [3., 3., -1.]], device=device)).tolist()
    assert tie == [1, 0]
    record = dict(vocab_size=len(vocab), max_mapped_id=max(vocab.values()), head_width=widths[0],
                  unmapped_columns=sorted(set(range(widths[0])) - set(vocab.values())),
                  vocab_sha256=hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest(),
                  special={k: [v, ta.convert_tokens_to_ids(v)] for k, v in ta.special_tokens_map.items()},
                  added_vocab=ta.get_added_vocab(), model_bos=models[1].config.bos_token_id,
                  model_eos=models[1].config.eos_token_id, model_pad=models[1].config.pad_token_id,
                  tie_test=tie, dtype=str(models[0].dtype), attention="eager")
    return models[0], models[1], record


@dataclass
class CallState:
    model: object
    device: torch.device
    cache: object

    def scores(self, ids, keep):
        start = self.cache.get_seq_length() if self.cache is not None else 0
        if len(ids) - start < keep:
            raise RuntimeError("cache extends into a required prediction")
        batch = torch.tensor([ids[start:]], device=self.device, dtype=torch.long)
        result = self.model(input_ids=batch, past_key_values=self.cache, use_cache=self.cache is not None,
                            logits_to_keep=keep)
        return result.logits[0]

    def rollback(self, length):
        if self.cache is not None and self.cache.get_seq_length() > length:
            self.cache.crop(length)


@torch.inference_mode()
def decode(draft, target, prompt, cap, k, threshold=None, cache=True):
    if not prompt or cap < 0 or k < 0 or len(prompt) + cap > target.config.max_position_embeddings:
        raise ValueError("invalid history, budget or context")
    device = target.device
    eos = target.config.eos_token_id
    dv = CallState(draft, device, DynamicCache() if cache and k else None)
    tv = CallState(target, device, DynamicCache() if cache else None)
    history = list(prompt)
    rounds = []
    produced = 0
    while produced < cap:
        start = time.perf_counter_ns()
        remaining = cap - produced
        proposed = []
        for _ in range(min(k, remaining)):
            logits = dv.scores(history + proposed, 1)[0]
            choice = int(greedy(logits))
            proposed.append(choice)
            if choice == eos or (threshold is not None and float(logits.softmax(-1)[choice]) < threshold):
                break
        target_ids = greedy(tv.scores(history + proposed, len(proposed) + 1)).tolist()
        committed, accepted = decision(proposed, target_ids, eos, remaining)
        history.extend(committed)
        produced += len(committed)
        # Keep only tokens known to precede the last emitted token (correction or bonus).
        dv.rollback(len(history) - 1)
        tv.rollback(len(history) - 1)
        rounds.append((len(proposed), accepted, len(committed), time.perf_counter_ns() - start))
        if committed[-1] == eos:
            break
    ids = history[len(prompt):]
    return ids, ("eos" if ids and ids[-1] == eos else "limit"), rounds


@torch.inference_mode()
def reference(target, ids, cap, cache):
    if cap == 0:
        return [], "limit"
    x = torch.tensor([ids], device=target.device)
    out = target.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=cap, do_sample=False,
                          use_cache=cache, pad_token_id=target.config.eos_token_id)
    gen = out[0, len(ids):].tolist()
    return gen, "eos" if gen[-1] == target.config.eos_token_id else "limit"


@torch.inference_mode()
def diagnose(target, ids, ref, actual):
    pos = next((j for j, (a, b) in enumerate(zip(ref, actual)) if a != b), min(len(ref), len(actual)))
    history = ids + ref[:pos]
    logits = target(torch.tensor([history], device=target.device), use_cache=False, logits_to_keep=1).logits[0, -1]
    values, indices = logits.topk(2)
    return dict(offset=pos, reference=ref[pos:pos+1], actual=actual[pos:pos+1],
                recompute_top2_ids=indices.tolist(), recompute_top2_values=values.tolist(),
                recompute_gap=float(values[0] - values[1]), recompute_exact_ties=int((logits == logits.max()).sum()))
