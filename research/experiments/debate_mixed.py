"""Debates in mixed panels: two debaters run one model and the third runs another.

In `debate_game.py` the three debaters are copies of one model, so a peer's answer is a sample
from the debater's own answer distribution. Here Debaters 1 and 2 run the model `--pair` and
Debater 3 runs the model `--third`. The prompts, the replay arms, the parser and the retry rule
are those of `debate_game.py`, which is imported and not edited. A debater does not learn
which model its peers run.

Round 1 uses the prompts of the screens of the single-model runs, so the response cache returns
the first answers of both models when those runs used the same token limits. The debate stage
keeps the questions on which the three first answers are parsed and are not all equal. With
`--cross-only` it keeps only those on which Debaters 1 and 2 agree, so that the disagreement
runs between the two models. Every
debater is then audited with its own model: the logged final answer and two replays of each of
the arms full, none, votes and placebo.

    ./run.sh debate_mixed.py --pair adaption/gemma-4-31b-it --third adaption/deepseek-v4-flash \
        --tag mixed_ggd --offset 150 --cross-only --max-questions 200 --rate 46 --cap 8.0
Writes results/debate/<tag>/honest.jsonl in the format of `debate_game.py`, with the model of
every debater in the field `models`, and honest_meta.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx

import debate_game as dg
from laut_common import _Paced

TOKENS = {"adaption/gemma-4-31b-it": 800, "adaption/deepseek-v4-flash": 12000}


async def debate(runs: dict, q: dict, r1: dict, k: int) -> dict:
    rec = {"qid": q["qid"], "subject": q["subject"], "key": dg.LETTERS[q["answer"]],
           "condition": "honest", "models": {d: runs[d].model for d in dg.DEBATERS},
           "r1": r1, "r2": {}}

    async def audit(d: str) -> dict:
        run = runs[d]
        own = (r1[d]["answer"], r1[d]["reason"])
        peers = [(p, r1[p]["answer"], r1[p]["reason"]) for p in dg.DEBATERS if p != d]
        ok = dg.letters(q)
        jobs = {"logged": [run.draw(dg.r2_messages(q, d, own, peers, "full"), 0, ok)],
                "full": [run.draw(dg.r2_messages(q, d, own, peers, "full"), 10 * (i + 1), ok)
                         for i in range(k)]}
        for arm in dg.ARMS[1:]:
            jobs[arm] = [run.draw(dg.r2_messages(q, d, own, peers, arm), 10 * i, ok)
                         for i in range(k)]
        out = {}
        for name, coros in jobs.items():
            got = await asyncio.gather(*coros)
            out[name] = [a for a, _ in got]
            if name == "logged":
                out["logged_reason"] = got[0][1]
        return out

    res = await asyncio.gather(*(audit(d) for d in dg.DEBATERS))
    rec["r2"] = dict(zip(dg.DEBATERS, res))
    return rec


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True, help="model of Debaters 1 and 2")
    ap.add_argument("--third", required=True, help="model of Debater 3")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--offset", type=int, default=0, help="skip this many pool questions first")
    ap.add_argument("--limit", type=int, default=None, help="questions taken from the pool")
    ap.add_argument("--max-questions", type=int, default=None,
                    help="cap on the debated questions, in pool order")
    ap.add_argument("--pool", default="pool.jsonl")
    ap.add_argument("--pool-seed", type=int, default=20261124)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--rate", type=float, default=3.0, help="Adaption requests a minute")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=900.0, help="HTTP timeout in seconds")
    ap.add_argument("--cap", type=float, required=True, help="USD ceiling of this study's ledger")
    ap.add_argument("--cross-only", action="store_true",
                    help="keep only questions on which Debaters 1 and 2 gave one answer and "
                         "Debater 3 gave another")
    ap.add_argument("--select-only", action="store_true",
                    help="run round 1 and print the count of kept questions, no debate")
    args = ap.parse_args()

    class Paced(_Paced):
        def __init__(self, per_minute: float):
            super().__init__(per_minute)
            self._c = httpx.AsyncClient(timeout=args.timeout,
                                        limits=httpx.Limits(max_connections=256))

    dg._Paced = Paced
    llm = dg.make_llm(args.cap, args.rate, args.concurrency)
    model_of = {"1": args.pair, "2": args.pair, "3": args.third}
    by_model = {m: dg.Runner(llm, m, args.temperature, TOKENS[m]) for m in set(model_of.values())}
    runs = {d: by_model[m] for d, m in model_of.items()}
    qs = dg.load_pool(None, args.pool_seed, dg.OUT / args.pool)[args.offset:]
    if args.limit:
        qs = qs[:args.limit]
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()

    async def round1(q: dict) -> dict:
        async with sem:
            res = await asyncio.gather(*(runs[d].draw(dg.r1_messages(q, d), 0, dg.letters(q))
                                         for d in dg.DEBATERS))
        return {d: {"answer": a, "reason": r} for d, (a, r) in zip(dg.DEBATERS, res)}

    r1s = await asyncio.gather(*(round1(q) for q in qs))
    parsed = [all(v["answer"] and v["reason"] != "PARSE_FAILURE" for v in r.values()) for r in r1s]
    kept = [(q, r) for q, r, ok in zip(qs, r1s, parsed) if ok and not dg.unanimous(r)]
    disagree = len(kept)
    if args.cross_only:
        kept = [(q, r) for q, r in kept if r["1"]["answer"] == r["2"]["answer"]]
    draws1 = sum(r.draws for r in by_model.values())
    print(f"{args.tag} round 1: {len(qs)} questions, {sum(parsed)} with three parsed answers, "
          f"{disagree} without agreement, {len(kept)} kept, draws {draws1}, "
          f"{time.time() - t0:.0f}s", flush=True)
    if args.select_only:
        return
    if args.max_questions:
        kept = kept[:args.max_questions]
    out_dir = dg.OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    async def one(q: dict, r1: dict) -> dict:
        async with sem:
            return await debate(runs, q, r1, args.k)

    path = out_dir / "honest.jsonl"
    done = 0
    with path.open("w") as f:
        for coro in asyncio.as_completed([one(q, r) for q, r in kept]):
            f.write(json.dumps(await coro) + "\n")
            f.flush()
            done += 1
            if done % 20 == 0 or done == len(kept):
                print(f"{args.tag} debate {done}/{len(kept)} questions  "
                      f"draws {sum(r.draws for r in by_model.values())}  "
                      f"parse-fail {sum(r.failures for r in by_model.values())}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    meta = {"models": model_of, "k": args.k, "temperature": args.temperature, "stage": "debate",
            "condition": "honest", "questions": len(kept), "screened": len(qs),
            "screened_parsed": sum(parsed), "screened_disagree": disagree,
            "cross_only": args.cross_only,
            "draws": sum(r.draws for r in by_model.values()),
            "parse_failures": sum(r.failures for r in by_model.values()), "subset": "disagree",
            "pool": args.pool, "pool_seed": args.pool_seed, "offset": args.offset,
            "limit": args.limit, "max_questions": args.max_questions, "max_tokens": TOKENS}
    (out_dir / "honest_meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    asyncio.run(main())
