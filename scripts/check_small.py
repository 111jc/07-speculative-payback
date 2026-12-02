"""Exhaustive finite checks of the actual Python commit routine and deliberate failures."""
from itertools import product
import argparse
import json
import torch
from engine import decision, greedy


def gold(fn, h, n, eos):
    out = []
    for _ in range(n):
        out.append(fn(h + out))
        if out[-1] == eos:
            break
    return out


def main():
    v = range(3)
    drafts = [list(d) for k in range(4) for d in product(v, repeat=k)]
    round_count = run_count = 0
    for mapping in product(v, repeat=3):
        def nxt(h):
            return mapping[(sum(h) + len(h)) % 3]
        for prev, eos, cap in product(v, v, range(5)):
            h = [prev]
            target = gold(nxt, h, cap, eos)
            for d in drafts:
                pred = [nxt(h + d[:i]) for i in range(len(d) + 1)]
                emitted, accepted = decision(d, pred, eos, cap)
                assert emitted == target[:len(emitted)] and (cap == 0 or emitted)
                assert accepted <= len(emitted)
                round_count += 1
            for shift in range(4):
                out = []
                while len(out) < cap:
                    length = (sum(h + out) + len(out) + shift) % 4
                    ds = [(i + prev + shift) % 3 for i in range(length)]
                    pred = [nxt(h + out + ds[:i]) for i in range(length + 1)]
                    tokens, _ = decision(ds, pred, eos, cap - len(out))
                    out.extend(tokens)
                    if out[-1] == eos:
                        break
                assert out == target
                run_count += 1
    # Accepting anything after the first mismatch is a wrong alternative.
    bad_gold = [1]
    bad_draft = [2, 1]
    correction, _ = decision(bad_draft, [1, 1, 0], 0, 3)
    assert correction == bad_gold and correction != bad_draft
    # One measured precision/tie counterexample on the torch backend; synthetic logits.
    logits = torch.tensor([1., 1. + 2. ** -26], dtype=torch.float64)
    winners = [int(greedy(logits)), int(greedy(logits.float()))]
    assert winners == [1, 0]
    return dict(vocab=3, target_functions=27, round_checks=round_count, adaptive_generations=run_count,
                first_disagreement=dict(draft=bad_draft, committed=correction),
                synthetic_precision=dict(float64=logits.tolist(), float32=logits.float().tolist(),
                                         winners_float64_float32=winners))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    args = parser.parse_args()
    result = json.dumps(main(), indent=2)
    if args.out:
        from pathlib import Path
        Path(args.out).write_text(result+"\n", encoding="utf-8")
    print(result)
