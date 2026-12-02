"""Learn an auditable table from document-level replays of each candidate."""
import math


def fit(rows, candidates, contexts, prior=0, grouped=True):
    scores = []
    choices = {}
    for size in (contexts if grouped else ["all"]):
        for k in candidates:
            global_rows = [r for r in rows if r["candidate"] == k]
            local = [r for r in global_rows if size == "all" or r["context"] == size]
            g = len(global_rows)
            if not g:
                raise ValueError("missing candidate")
            mass = prior if local else max(1, prior)
            t = sum(r["ns"] for r in local)
            y = sum(len(r["ids"]) for r in local)
            rounds = sum(len(r["rounds"]) for r in local)
            effective_y = y + mass * sum(len(r["ids"]) for r in global_rows) / g
            effective_ns = t + mass * sum(r["ns"] for r in global_rows) / g
            scores.append(dict(context=size, candidate=k, requests=len(local), rounds=rounds, tokens=y,
                               ns=t, tokens_per_round=y/rounds if rounds else None,
                               ms_per_round=t/rounds/1e6 if rounds else None,
                               score_tps=effective_y*1e9/effective_ns))
        eligible = [s for s in scores if s["context"] == size]
        choices[str(size)] = min(eligible, key=lambda s: (-s["score_tps"], s["candidate"]))["candidate"]
    return dict(choices=choices, estimates=scores)


def action(method, length, policies, max_k):
    if method == "greedy":
        return 0, None
    choices = policies[method]["choices"]
    choice = choices.get(str(length), choices.get("all"))
    if choice is None:
        raise ValueError("no fitted context bin")
    return (max_k, choice) if method.startswith("confidence") else (choice, None)
