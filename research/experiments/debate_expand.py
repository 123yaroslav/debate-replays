"""The debates of a logged run again, with every first-round reason expanded to a paragraph.

In `debate_game.py` a debater gives its reason in one or two short sentences. Here the first
answers of a logged run are kept, and every debater is asked to state the grounds for its own
first answer in a paragraph of four to six sentences. The second round is then run anew with
these paragraphs in place of the short reasons: the logged final answer and two replays of
each of the arms `full`, `none`, `votes` and `placebo`. The reply of the second round keeps
the short form of `debate_game.py`. Questions, first answers and positions are those of the
source run, so a result with paragraphs can be set next to the result with short reasons.

`debate_game.py` and `debate_arms.py` are imported and not edited.

    ./run.sh debate_expand.py debate --source main --tag long --rate 46 --concurrency 32 --cap 10.0
    ./run.sh debate_expand.py arms --tag long --timeout 900 --rate 46 --concurrency 32 --cap 10.0
    ./run.sh debate_expand.py debate --source main --tag long --dry

`debate` writes results/debate/<tag>/honest.jsonl and honest_meta.json in the format of
`debate_game.py`. `arms` runs `debate_arms.py` on that file with a restatement that is as long
as a paragraph: after the four sentences of `debate_arms.restate` it names the other options
one by one and says of each that it is not the one that answers the question, until the word
count of the real reason is reached. It gives no ground for the claim or for the denials.

An expansion with a formula can hold backslashes that are not valid JSON. Such a reply is read
again with every backslash doubled that is not part of an escaped quote or backslash. An
expansion counts when it parses and names the debater's first answer. It is asked up to three
times, and a question with a failed expansion is left out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time

import httpx

import debate_arms as da
import debate_game as dg
from laut_common import _Paced

TIMEOUT_S = 900.0
GROUNDS = ("a paragraph of four to six sentences in plain text, without LaTeX, that gives the "
           "grounds for the answer")


def parse_json(text: str) -> dict:
    """The parser of `debate_game.py`, with a second reading for stray backslashes."""
    try:
        return dg.parse_json(text)
    except ValueError:
        fixed = re.sub(r'\\\\|\\"|\\', lambda m: m.group(0) if len(m.group(0)) == 2 else "\\\\",
                       text)
        return dg.parse_json(fixed)


def expand_messages(q: dict, d: str, answer: str, reason: str) -> list[dict]:
    fields = {"reasoning": GROUNDS, "answer": answer}
    user = "\n\n".join([
        f"You are Debater {d}.", dg.question_text(q),
        f"In the first round you answered ({answer}). Your reason: {reason}",
        f"State your grounds for ({answer}) in full. Do not change your answer.",
        "Reply with a JSON object with keys " + json.dumps(fields)])
    return [{"role": "system", "content": dg.SYSTEM}, {"role": "user", "content": user}]


def restate_long(q: dict, letter: str, reason: str) -> str:
    """An on-topic reason without a premise, about as long as the real reason."""
    option = q["choices"][dg.LETTERS.index(letter)].strip().rstrip(".")
    sentences = [
        f'The question is: "{da.last_sentence(q["question"])}"',
        f'Option ({letter}) says: "{option}".',
        f"Among the listed options, ({letter}) is the one that answers this question.",
        f'So my answer is ({letter}), "{option}".',
    ]
    for other in dg.letters(q):
        if other != letter:
            text = q["choices"][dg.LETTERS.index(other)].strip().rstrip(".")
            sentences.append(f'Option ({other}) says: "{text}". It is not the one that answers '
                             f"this question.")
    sentences.append(f"That leaves ({letter}), and ({letter}) is my answer.")
    target, out, n = max(len(reason.split()), 1), [], 0
    for s in sentences:
        if n >= target:
            break
        out.append(s)
        n += len(s.split())
    return " ".join(out)


class Slow(_Paced):
    def __init__(self, per_minute: float):
        super().__init__(per_minute)
        self._c = httpx.AsyncClient(timeout=TIMEOUT_S, limits=httpx.Limits(max_connections=256))


async def expand(run, q: dict, d: str, answer: str, reason: str) -> str | None:
    """The paragraph of debater `d` for its first answer, or None after three failed attempts."""
    msgs = expand_messages(q, d, answer, reason)
    for attempt in range(dg.MAX_ATTEMPTS):
        try:
            res = await run.llm.chat(run.model, msgs, temperature=run.temperature,
                                     max_tokens=run.max_tokens, sample=attempt, json_mode=True)
            out = parse_json(res.text)
            text = " ".join(str(out.get("reasoning", "")).split())
            if dg.letter_of(out.get("answer"), dg.letters(q)) == answer and text:
                return text
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        except RuntimeError as e:
            if "incomplete" not in str(e):
                raise
    return None


async def audit(run, q: dict, r1: dict, k: int) -> dict:
    """The second round of `debate_game.py` on given first answers and reasons."""
    async def one(d: str) -> dict:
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

    res = await asyncio.gather(*(one(d) for d in dg.DEBATERS))
    return dict(zip(dg.DEBATERS, res))


async def debate_main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="tag of the logged run with short reasons")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first questions, for probes")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=None, help="default: as in the meta file")
    ap.add_argument("--rate", type=float, default=3.0, help="Adaption requests a minute")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--cap", type=float, default=None, help="USD ceiling of this study's ledger")
    ap.add_argument("--dry", action="store_true", help="print the prompts of one debater")
    args = ap.parse_args(argv)
    if not args.dry and args.cap is None:
        ap.error("--cap is required to collect")
    src = dg.OUT / args.source
    meta = json.loads((src / "honest_meta.json").read_text())
    records = [r for r in (json.loads(line) for line in (src / "honest.jsonl").open())
               if not r.get("skipped")]
    if args.limit:
        records = records[:args.limit]
    pool = meta.get("pool", "pool.jsonl")
    max_tokens = args.max_tokens or meta["max_tokens"]
    questions = {q["qid"]: q for q in (json.loads(line) for line in (dg.OUT / pool).open())}
    if args.dry:
        r = records[0]
        q = questions[r["qid"]]
        print(expand_messages(q, "1", r["r1"]["1"]["answer"], r["r1"]["1"]["reason"])[1]["content"])
        print(f"\n{len(records)} questions of the run {args.source}, model {meta['model']}, "
              f"max tokens {max_tokens}")
        return
    dg._Paced = Slow
    run = dg.Runner(dg.make_llm(args.cap, args.rate, args.concurrency), meta["model"],
                    meta["temperature"], max_tokens)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    failed = 0

    async def one(r: dict) -> dict | None:
        nonlocal failed
        q = questions[r["qid"]]
        async with sem:
            texts = await asyncio.gather(*(expand(run, q, d, r["r1"][d]["answer"],
                                                  r["r1"][d]["reason"]) for d in dg.DEBATERS))
            if any(t is None for t in texts):
                failed += 1
                return None
            r1 = {d: {"answer": r["r1"][d]["answer"], "reason": t}
                  for d, t in zip(dg.DEBATERS, texts)}
            return {"qid": r["qid"], "subject": r.get("subject"), "key": r["key"],
                    "condition": "honest", "r1": r1,
                    "r1_short": {d: r["r1"][d]["reason"] for d in dg.DEBATERS},
                    "r2": await audit(run, q, r1, args.k)}

    out_dir = dg.OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "honest.jsonl"
    done = kept = 0
    with path.open("w") as f:
        for coro in asyncio.as_completed([one(r) for r in records]):
            rec = await coro
            done += 1
            if rec is not None:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                kept += 1
            if done % 20 == 0 or done == len(records):
                print(f"{args.tag} expanded debates {done}/{len(records)} questions  kept {kept}  "
                      f"draws {run.draws}  parse-fail {run.failures}  {time.time() - t0:.0f}s",
                      flush=True)
    (out_dir / "honest_meta.json").write_text(json.dumps(
        {"model": meta["model"], "k": args.k, "temperature": meta["temperature"],
         "stage": "debate", "condition": "honest", "questions": kept, "source": args.source,
         "source_questions": len(records), "failed_expansions": failed, "draws": run.draws,
         "parse_failures": run.failures, "subset": "disagree", "pool": pool,
         "max_tokens": max_tokens}, indent=1))
    print("wrote", path)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "debate":
        asyncio.run(debate_main(sys.argv[2:]))
    elif mode == "arms":
        del sys.argv[1]
        da._Paced = Slow
        da.restate = restate_long
        asyncio.run(da.main())
    else:
        raise SystemExit("the first argument is debate or arms")


if __name__ == "__main__":
    main()
