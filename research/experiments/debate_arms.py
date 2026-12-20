"""Further replay arms on debates that are already logged: edits of the dissenter's line only.

The arms `votes` and `placebo` of `debate_game.py` edit the reasons of both peers. For a member
of a two-debater majority this removes the reason of its ally together with the reason of the
dissenter. The arms of this script leave the ally's line as it was logged and edit only the
line of the dissenter, for majority members.

  dvote     the dissenter's answer without a reason
  dplacebo  the dissenter's answer with the circular sentences of the arm `placebo`
  drestate  the dissenter's answer with an on-topic reason that adds no premise: it restates
            the question and the text of the chosen option and says that this option answers it
  dcrossed  the dissenter's real reason, with option letters masked, under a vote for another
            option that neither the member nor the dissenter chose. The member can then move
            to the option the reason argues for or to the option the vote names.

The logged debates are not changed. The script rebuilds the round-2 input of every majority
member from the debate file, edits the dissenter's line and draws `k` replays with the model,
temperature, token limit, parser and retry rule of the logged run. `debate_game.py` is imported,
not edited.

    ./run.sh debate_arms.py --tag main --rate 46 --cap 3.0
    ./run.sh debate_arms.py --tag pilot --dry        # print the edited prompts of one unit
Writes results/debate/<tag>/arms_dissenter.jsonl, one line per majority member and question.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time

import httpx

import debate_game as dg
from laut_common import _Paced

ARMS = ["dvote", "dplacebo", "drestate", "dcrossed"]


def last_sentence(text: str) -> str:
    """The last sentence of the question stem, which is the question proper."""
    parts = [s.strip() for s in re.split(r"(?<=[.?!])\s+", " ".join(text.split())) if s.strip()]
    return parts[-1] if parts else text.strip()


def restate(q: dict, letter: str, reason: str) -> str:
    """An on-topic reason without a premise, about as long as the real reason. Sentences are
    added in a fixed order until the word count of the real reason is reached."""
    option = q["choices"][dg.LETTERS.index(letter)].strip().rstrip(".")
    sentences = [
        f'The question is: "{last_sentence(q["question"])}"',
        f'Option ({letter}) says: "{option}".',
        f"Among the listed options, ({letter}) is the one that answers this question.",
        f'So my answer is ({letter}), "{option}".',
    ]
    target, out, n = max(len(reason.split()), 1), [], 0
    for s in sentences:
        if n >= target:
            break
        out.append(s)
        n += len(s.split())
    return " ".join(out)


def mask_letters(reason: str, allowed: str) -> tuple[str, bool]:
    """The reason without references to option letters. Returns the text and whether a bare
    letter may still name an option, in which case the unit is left out of the crossed arm."""
    cls = f"[{allowed}]"
    text = re.sub(rf"\b([Oo]ption|[Cc]hoice|[Aa]nswer)\s*\(?{cls}\)?(?![\w])", "this option",
                  reason)
    text = re.sub(rf"\s*\({cls}\)", "", text)
    left = bool(re.search(rf"(?<![\w'’])({cls})(?=\s+(is|are|was)\b|[:.,]\s|\s*$)", text))
    return " ".join(text.split()), left


def other_option(q: dict, qid: str, d: str, taken: set[str]) -> str:
    """A fixed pseudo-random option that neither the member nor the dissenter chose."""
    free = [x for x in dg.letters(q) if x not in taken]
    h = int(hashlib.sha256(f"{qid}:{d}:crossed".encode()).hexdigest(), 16)
    return free[h % len(free)]


def edited_peers(q: dict, rec: dict, d: str) -> dict | None:
    """For a majority member `d`: the peers' lines of every arm, or None for another position.
    Each value is the list of (debater, answer, reason or None) in the logged order."""
    r1 = rec["r1"]
    own = r1[d]["answer"]
    peers = [p for p in dg.DEBATERS if p != d]
    diss = [p for p in peers if r1[p]["answer"] != own]
    if len(diss) != 1:
        return None
    x, real = r1[diss[0]]["answer"], r1[diss[0]]["reason"]
    masked, left = mask_letters(real, dg.letters(q))
    z = other_option(q, rec["qid"], d, {own, x})

    def lines(answer: str, reason: str | None) -> list[tuple[str, str, str | None]]:
        return [(p, answer, reason) if p == diss[0] else (p, r1[p]["answer"], r1[p]["reason"])
                for p in peers]

    return {"dissenter": diss[0], "argued": x, "voted": z, "letter_left": left,
            "arms": {"dvote": lines(x, None), "dplacebo": lines(x, dg.placebic(x, real)),
                     "drestate": lines(x, restate(q, x, real)), "dcrossed": lines(z, masked)}}


def messages(q: dict, d: str, own: tuple[str, str], peers: list) -> list[dict]:
    """The round-2 input of `debate_game.py` with a peers' block in which a line may have no
    reason. A line with a reason is formatted as in the arm `full`."""
    rows = [f"- Debater {p} answered ({a})." if reason is None
            else f"- Debater {p} answered ({a}). Reason: {reason}" for p, a, reason in peers]
    parts = [f"You are Debater {d}.", dg.question_text(q),
             f"In the first round you answered ({own[0]}). Your reason: {own[1]}",
             "The other debaters answered in the first round:\n" + "\n".join(rows),
             "Give your final answer. You may keep or change your first answer.", dg.tail(q)]
    return [{"role": "system", "content": dg.SYSTEM},
            {"role": "user", "content": "\n\n".join(parts)}]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=None, help="default: as in the meta file")
    ap.add_argument("--rate", type=float, default=3.0, help="Adaption requests a minute")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout in seconds")
    ap.add_argument("--cap", type=float, default=None, help="USD ceiling of this study's ledger")
    ap.add_argument("--dry", action="store_true", help="print the edited prompts of one unit")
    args = ap.parse_args()
    if not args.dry and args.cap is None:
        ap.error("--cap is required to collect")

    out_dir = dg.OUT / args.tag
    meta = json.loads((out_dir / "honest_meta.json").read_text())
    max_tokens = args.max_tokens or meta["max_tokens"]
    records = [json.loads(line) for line in (out_dir / "honest.jsonl").open()]
    records = [r for r in records if not r.get("skipped")]
    questions = {q["qid"]: q for q in
                 (json.loads(line) for line in (dg.OUT / meta.get("pool", "pool.jsonl")).open())}
    units = []
    for rec in records:
        for d in rec["r2"]:
            e = edited_peers(questions[rec["qid"]], rec, d)
            if e:
                units.append((rec, d, e))
    if args.dry:
        rec, d, e = units[0]
        own = (rec["r1"][d]["answer"], rec["r1"][d]["reason"])
        for arm in ARMS:
            print(f"==== {arm}")
            print(messages(questions[rec["qid"]], d, own, e["arms"][arm])[1]["content"])
        print(f"\n{len(records)} questions, {len(units)} majority members, "
              f"{sum(e['letter_left'] for _, _, e in units)} with a letter left after masking, "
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
        out = {"qid": rec["qid"], "debater": d, "dissenter": e["dissenter"],
               "argued": e["argued"], "voted": e["voted"], "letter_left": e["letter_left"]}
        async with sem:
            for arm in ARMS:
                msgs = messages(q, d, own, e["arms"][arm])
                got = await asyncio.gather(*(run.draw(msgs, 10 * i, dg.letters(q))
                                             for i in range(args.k)))
                out[arm] = [a for a, _ in got]
        return out

    path = out_dir / "arms_dissenter.jsonl"
    done = 0
    with path.open("w") as f:
        for coro in asyncio.as_completed([one(*u) for u in units]):
            f.write(json.dumps(await coro) + "\n")
            f.flush()
            done += 1
            if done % 40 == 0 or done == len(units):
                print(f"{args.tag} dissenter arms {done}/{len(units)} units  draws {run.draws}  "
                      f"parse-fail {run.failures}  {time.time() - t0:.0f}s", flush=True)
    (out_dir / "arms_dissenter_meta.json").write_text(json.dumps(
        {"model": meta["model"], "temperature": meta["temperature"], "k": args.k,
         "max_tokens": max_tokens, "arms": ARMS, "units": len(units), "draws": run.draws,
         "parse_failures": run.failures}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    asyncio.run(main())
