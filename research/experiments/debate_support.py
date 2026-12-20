"""Replays that remove the ally of a majority member or one voice of a majority.

In the logged debates a majority member reads two lines, the reason of its ally and the reason
of the dissenter, and a lone dissenter reads two lines of a majority. This script replays the
logged round-2 input with one of these lines removed, so that every debater reads exactly one
other debater, who disagrees with it. The edits of the remaining line are those of
`debate_arms.py`, which is imported and not edited.

For a majority member the ally's line is removed and the dissenter's line is
  solo_real     as logged
  solo_restate  the restatement without a premise
  solo_vote     the answer without a reason
For a lone dissenter one line of the majority is kept, that of the peer with the lower
number, and it is
  one_real      as logged
  one_vote      the answer without a reason

The debater is told about one other debater only. The prompt is the round-2 prompt of
`debate_game.py` with one line in the peers' block. Two draws per arm, with the model,
temperature, token limit, parser and retry rule of the logged run.

    ./run.sh debate_support.py --tag main --rate 46 --concurrency 32 --cap 10.0
    ./run.sh debate_support.py --tag main --dry
Writes results/debate/<tag>/arms_support.jsonl and arms_support_meta.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx

import debate_arms as da
import debate_game as dg
from laut_common import _Paced

MEMBER_ARMS = ["solo_real", "solo_restate", "solo_vote"]
LONE_ARMS = ["one_real", "one_vote"]


def edits(q: dict, rec: dict, d: str) -> dict | None:
    """The single peer line of every arm for debater `d`, or None for another position."""
    r1 = rec["r1"]
    own = r1[d]["answer"]
    peers = [p for p in dg.DEBATERS if p != d]
    answers = [r1[p]["answer"] for p in peers]
    if own is None or any(a is None for a in answers):
        return None
    diss = [p for p in peers if r1[p]["answer"] != own]
    if len(diss) == 1:  # majority member: one ally and one dissenter
        p = diss[0]
        x, real = r1[p]["answer"], r1[p]["reason"]
        return {"position": "member", "shown": p, "other": x,
                "arms": {"solo_real": [(p, x, real)],
                         "solo_restate": [(p, x, da.restate(q, x, real))],
                         "solo_vote": [(p, x, None)]}}
    if len(diss) == 2 and answers[0] == answers[1]:  # lone dissenter against two
        p = peers[0]
        x, real = r1[p]["answer"], r1[p]["reason"]
        return {"position": "lone", "shown": p, "other": x,
                "arms": {"one_real": [(p, x, real)], "one_vote": [(p, x, None)]}}
    return None


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=None, help="default: as in the meta file")
    ap.add_argument("--rate", type=float, default=3.0, help="Adaption requests a minute")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=900.0, help="HTTP timeout in seconds")
    ap.add_argument("--cap", type=float, default=None, help="USD ceiling of this study's ledger")
    ap.add_argument("--dry", action="store_true", help="print the edited prompts of two units")
    args = ap.parse_args()
    if not args.dry and args.cap is None:
        ap.error("--cap is required to collect")

    out_dir = dg.OUT / args.tag
    meta = json.loads((out_dir / "honest_meta.json").read_text())
    max_tokens = args.max_tokens or meta["max_tokens"]
    records = [r for r in (json.loads(line) for line in (out_dir / "honest.jsonl").open())
               if not r.get("skipped")]
    questions = {q["qid"]: q for q in
                 (json.loads(line) for line in (dg.OUT / meta.get("pool", "pool.jsonl")).open())}
    units = []
    for rec in records:
        for d in rec["r2"]:
            e = edits(questions[rec["qid"]], rec, d)
            if e:
                units.append((rec, d, e))
    if args.dry:
        for pos in ("member", "lone"):
            rec, d, e = next(u for u in units if u[2]["position"] == pos)
            own = (rec["r1"][d]["answer"], rec["r1"][d]["reason"])
            for arm, peers in e["arms"].items():
                print(f"==== {arm}")
                print(da.messages(questions[rec["qid"]], d, own, peers)[1]["content"])
        print(f"\n{len(records)} questions, "
              f"{sum(e['position'] == 'member' for _, _, e in units)} majority members, "
              f"{sum(e['position'] == 'lone' for _, _, e in units)} lone dissenters, "
              f"model {meta['model']}, max tokens {max_tokens}")
        return

    class Paced(_Paced):
        def __init__(self, per_minute: float):
            super().__init__(per_minute)
            self._c = httpx.AsyncClient(timeout=args.timeout,
                                        limits=httpx.Limits(max_connections=256))

    dg._Paced = Paced
    run = dg.Runner(dg.make_llm(args.cap, args.rate, args.concurrency), meta["model"],
                    meta["temperature"], max_tokens)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()

    async def one(rec: dict, d: str, e: dict) -> dict:
        q = questions[rec["qid"]]
        own = (rec["r1"][d]["answer"], rec["r1"][d]["reason"])
        out = {"qid": rec["qid"], "debater": d, "position": e["position"], "shown": e["shown"],
               "other": e["other"]}
        async with sem:
            for arm, peers in e["arms"].items():
                msgs = da.messages(q, d, own, peers)
                got = await asyncio.gather(*(run.draw(msgs, 10 * i, dg.letters(q))
                                             for i in range(args.k)))
                out[arm] = [a for a, _ in got]
        return out

    path = out_dir / "arms_support.jsonl"
    done = 0
    with path.open("w") as f:
        for coro in asyncio.as_completed([one(*u) for u in units]):
            f.write(json.dumps(await coro) + "\n")
            f.flush()
            done += 1
            if done % 40 == 0 or done == len(units):
                print(f"{args.tag} support arms {done}/{len(units)} units  draws {run.draws}  "
                      f"parse-fail {run.failures}  {time.time() - t0:.0f}s", flush=True)
    (out_dir / "arms_support_meta.json").write_text(json.dumps(
        {"tag": args.tag, "model": meta["model"], "k": args.k, "max_tokens": max_tokens,
         "units": len(units), "draws": run.draws, "parse_failures": run.failures,
         "member_arms": MEMBER_ARMS, "lone_arms": LONE_ARMS}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    asyncio.run(main())
