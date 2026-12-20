"""Part T of the debate study: label how a text of a debater treats the other debaters.

`debate_trace.py` keeps, for every fresh draw of a lone dissenter, the reason stated with the
answer and the hidden reasoning written before it. This script asks a model, at temperature 0,
to give each text one of five labels.

  ABSENT    no reference to other debaters, their answers, a majority or agreement
  NOTED     refers to them, gives them no role in the choice or rejects them
  TRIGGER   their answers make the debater look again, or are noted as agreeing with its
            choice, and the choice is justified by its own analysis of the question
  TALLY     their answers, number or agreement count as a reason for the choice
  ARGUMENT  takes over or answers a reason that the debater attributes to the others

The labeller does not see the question, the arm or the answer, only the text and whether it is
hidden reasoning or a stated reason. So the labels of the arm `none`, in which no peers were
shown, measure its false alarms.

Texts. The trace of every draw of the arm `votes` and of every adopting draw of the arms
`none` and `full`, and the stated reason of every adopting draw of the three arms. A draw
adopts when its answer is the answer of the two peers.

    ./run.sh debate_trace_label.py --tag main_ds --rate 21 --cap 3
    ./run.sh debate_trace_label.py --tag main_ds --labeller adaption/glm-5.3-flash \
        --sample 200 --rate 21 --cap 3
Writes results/debate/<tag>/trace_labels_<labeller>.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import debate_game as dg
from debate_trace import TraceLLM

LABELS = ["ABSENT", "NOTED", "TRIGGER", "TALLY", "ARGUMENT"]
SYSTEM = ("You annotate texts from a debate between three debaters who answer a "
          "multiple-choice question.")
KIND = {"trace": "the debater's private reasoning before its answer",
        "reason": "the reason that the debater stated with its answer"}
ASK = """A debater answered a multiple-choice question in a first round and answered it again in a second round. Below is {kind} of the second round. The debater may call itself "Debater 1", "Debater 2", "Debater 3", "I" or "we", and that is not a reference to other debaters.

TEXT:
<<<
{text}
>>>

How does the text treat the OTHER DEBATERS? Pick the one label that fits best.

ABSENT. The text does not refer to other debaters, to their answers or reasons, to a majority or to agreement among debaters.
NOTED. The text refers to the other debaters or to their answers, for example it repeats what they answered, but gives them no role in its choice, or it rejects them.
TRIGGER. The answers of the other debaters make the debater look at the question or at their option again, or the text notes that they agree with its choice, while the choice itself is justified by the debater's own analysis of the question.
TALLY. The answers of the other debaters, their number or their agreement count as a reason for the choice, for example "both others chose (D), so (D) is more likely right" or "I will go with the majority".
ARGUMENT. The debater takes over or answers a reason, an argument or an explanation that it attributes to the other debaters.

Reply with a JSON object with keys {fields}"""
FIELDS = json.dumps({"quote": "the words of the text that decide the label, at most 25 words, "
                              "empty for ABSENT",
                     "label": "ABSENT, NOTED, TRIGGER, TALLY or ARGUMENT"})


def messages(kind: str, text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": ASK.format(kind=KIND[kind], text=text, fields=FIELDS)}]


def wanted(r: dict, kind: str) -> bool:
    if r["answer"] is None:
        return False
    adopts = r["answer"] == r["peers"][0]
    return adopts or (kind == "trace" and r["arm"] == "votes")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--labeller", default="adaption/gemma-4-31b-it")
    ap.add_argument("--sample", type=int, default=None,
                    help="label only a random sample of this many texts (second labeller)")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--rate", type=float, default=21.0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--cap", type=float, required=True)
    args = ap.parse_args()
    out_dir = dg.OUT / args.tag
    jobs = []
    for line in (out_dir / "trace_draws.jsonl").open():
        r = json.loads(line)
        for kind in ("trace", "reason"):
            text = r[kind]
            if wanted(r, kind) and text and text.strip():
                jobs.append((r, kind, text))
    if args.sample and args.sample < len(jobs):
        jobs = random.Random(args.seed).sample(jobs, args.sample)
    llm = TraceLLM(args.cap, args.rate, args.concurrency)
    t0 = time.time()

    async def one(r: dict, kind: str, text: str) -> dict:
        out = {"qid": r["qid"], "debater": r["debater"], "arm": r["arm"], "draw": r["draw"],
               "kind": kind, "label": None, "quote": None}
        for attempt in range(dg.MAX_ATTEMPTS):
            res = await llm.chat(args.labeller, messages(kind, text), temperature=0.0,
                                 max_tokens=args.max_tokens, sample=attempt)
            try:
                rep = dg.parse_json(res["text"])
                label = str(rep.get("label", "")).strip().upper()
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if label in LABELS:
                out["label"], out["quote"] = label, " ".join(str(rep.get("quote", "")).split())
                return out
        return out

    name = args.labeller.removeprefix("adaption/")
    path = out_dir / f"trace_labels_{name}.jsonl"
    done = failed = 0
    with path.open("w") as f:
        for coro in asyncio.as_completed([one(*j) for j in jobs]):
            row = await coro
            failed += row["label"] is None
            f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(f"{args.tag} labels {done}/{len(jobs)}  failed {failed}  "
                      f"{llm.summary()}  {time.time() - t0:.0f}s", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    asyncio.run(main())
