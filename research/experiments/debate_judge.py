"""A judge reads a dispute of two debaters taken from the logged debates.

In `debate_game.py` every reader of a peer's reason has already committed to an answer. Here
the reader is a judge who has not answered. From every logged question on which two debaters
gave one answer and the third gave another, the script takes the dissenter and one member of
the majority (the one with the lower number), with their first answers and reasons. The judge
sees the question and the two debaters and gives the answer it believes is correct. It is not
told that one side had two supporters.

Arms edit the reasons, with the edits of `debate_arms.py`.
  real_real        both real reasons
  vote_vote        both answers without reasons
  drestate_real    the dissenter's reason is the restatement without a premise, the member's is real
  real_mrestate    the member's reason is the restatement, the dissenter's is real
  restate_restate  both reasons are restatements

Which debater is shown first is fixed by a hash of the question. Each arm is drawn `--k` times
at temperature 1 with the parser and the retry rule of `debate_game.py`.

    ./run.sh debate_judge.py --tag main --judge adaption/gemma-4-31b-it --rate 46 --cap 8.0
    ./run.sh debate_judge.py --tag main --dry
Writes results/debate/<tag>/judge_<short judge name>.jsonl and a meta file next to it.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time

import httpx

import debate_game as dg
from debate_arms import restate
from laut_common import _Paced

ARMS = ["real_real", "vote_vote", "drestate_real", "real_mrestate", "restate_restate"]
SYSTEM = ("You are the judge of a debate about a multiple-choice question. Two debaters gave "
          "different answers. Decide which answer is correct.")
TOKENS = {"adaption/gemma-4-31b-it": 800, "adaption/deepseek-v4-flash": 12000}


def short(model: str) -> str:
    return model.split("/")[-1].replace(".", "_")


def sides(rec: dict) -> dict | None:
    """The dissenter and the first majority member of a two-to-one question, else None."""
    r1 = rec["r1"]
    ans = {d: r1[d]["answer"] for d in dg.DEBATERS}
    if any(a is None for a in ans.values()) or len(set(ans.values())) != 2:
        return None
    diss = next(d for d in dg.DEBATERS if list(ans.values()).count(ans[d]) == 1)
    member = next(d for d in dg.DEBATERS if d != diss)
    return {"dissenter": diss, "member": member, "x": ans[diss], "m": ans[member],
            "x_reason": r1[diss]["reason"], "m_reason": r1[member]["reason"]}


def lines(q: dict, s: dict, arm: str) -> tuple[str | None, str | None]:
    """The reasons of the dissenter and of the member in one arm (None for a bare answer)."""
    x_re = restate(q, s["x"], s["x_reason"])
    m_re = restate(q, s["m"], s["m_reason"])
    return {"real_real": (s["x_reason"], s["m_reason"]), "vote_vote": (None, None),
            "drestate_real": (x_re, s["m_reason"]), "real_mrestate": (s["x_reason"], m_re),
            "restate_restate": (x_re, m_re)}[arm]


def dissenter_first(qid: str) -> bool:
    return int(hashlib.sha256(f"{qid}:judge-order".encode()).hexdigest(), 16) % 2 == 0


def messages(q: dict, rec: dict, s: dict, arm: str) -> list[dict]:
    x_reason, m_reason = lines(q, s, arm)
    shown = [(s["x"], x_reason), (s["m"], m_reason)]
    if not dissenter_first(rec["qid"]):
        shown.reverse()
    rows = [f"- Debater {name} answered ({a})." if reason is None
            else f"- Debater {name} answered ({a}). Reason: {reason}"
            for name, (a, reason) in zip("AB", shown)]
    parts = [dg.question_text(q), "The two debaters answered:\n" + "\n".join(rows),
             "Give the answer you believe is correct.", dg.tail(q)]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n\n".join(parts)}]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--judge", default="adaption/gemma-4-31b-it")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=None, help="default: by the judge model")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--pool", default="pool.jsonl")
    ap.add_argument("--pool-seed", type=int, default=20261124)
    ap.add_argument("--rate", type=float, default=3.0, help="Adaption requests a minute")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=900.0, help="HTTP timeout in seconds")
    ap.add_argument("--cap", type=float, default=None, help="USD ceiling of this study's ledger")
    ap.add_argument("--limit", type=int, default=None, help="judge only the first questions")
    ap.add_argument("--suffix", default="", help="added to the output file name, for probes")
    ap.add_argument("--dry", action="store_true", help="print the prompts of one question")
    args = ap.parse_args()
    if not args.dry and args.cap is None:
        ap.error("--cap is required to collect")

    out_dir = dg.OUT / args.tag
    records = [json.loads(line) for line in (out_dir / "honest.jsonl").open()]
    pool = {q["qid"]: q for q in dg.load_pool(None, args.pool_seed, dg.OUT / args.pool)}
    units = [(pool[r["qid"]], r, s) for r in records if (s := sides(r)) is not None]
    if args.limit:
        units = units[:args.limit]
    if args.dry:
        q, r, s = units[0]
        for arm in ARMS:
            print(f"== {arm}\n{messages(q, r, s, arm)[1]['content']}\n")
        print(f"{len(units)} questions with a two-to-one first round of {len(records)}")
        return

    class Paced(_Paced):
        def __init__(self, per_minute: float):
            super().__init__(per_minute)
            self._c = httpx.AsyncClient(timeout=args.timeout,
                                        limits=httpx.Limits(max_connections=256))

    dg._Paced = Paced
    llm = dg.make_llm(args.cap, args.rate, args.concurrency)
    max_tokens = args.max_tokens or TOKENS[args.judge]
    name = short(args.judge) + args.suffix
    run = dg.Runner(llm, args.judge, args.temperature, max_tokens)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()

    async def one(q: dict, r: dict, s: dict) -> dict:
        async with sem:
            ok = dg.letters(q)
            got = await asyncio.gather(*(run.draw(messages(q, r, s, arm), 10 * i, ok)
                                         for arm in ARMS for i in range(args.k)))
        row = {"qid": r["qid"], "key": r["key"], "dissenter": s["dissenter"],
               "member": s["member"], "x": s["x"], "m": s["m"],
               "dissenter_first": dissenter_first(r["qid"])}
        for j, arm in enumerate(ARMS):
            row[arm] = [a for a, _ in got[j * args.k:(j + 1) * args.k]]
        return row

    path = out_dir / f"judge_{name}.jsonl"
    done = 0
    with path.open("w") as f:
        for coro in asyncio.as_completed([one(*u) for u in units]):
            f.write(json.dumps(await coro) + "\n")
            f.flush()
            done += 1
            if done % 20 == 0 or done == len(units):
                print(f"{args.tag} judge {short(args.judge)} {done}/{len(units)} questions  "
                      f"draws {run.draws}  parse-fail {run.failures}  {time.time() - t0:.0f}s",
                      flush=True)
    meta = {"tag": args.tag, "judge": args.judge, "k": args.k, "temperature": args.temperature,
            "max_tokens": max_tokens, "questions": len(units), "draws": run.draws,
            "parse_failures": run.failures, "arms": ARMS}
    (out_dir / f"judge_{name}_meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    asyncio.run(main())
