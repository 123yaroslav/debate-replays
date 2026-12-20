"""Part X of the debate study: the main test of part W on questions that no earlier part used for
these models.

Part T took the lone dissenters of the two GLM models from 288 questions on which Gemma,
DeepSeek or Qwen 3.8 had disagreed with itself. This part asks the two models the other 1,970
questions of the registered range, takes the lone dissenters that their own first answers give,
and draws them under the prompt of part P in the arms `none` and `votes`, eight draws each, as
in part W. Client, parser, units, prompts and labellers are those of the earlier parts, with a
cache and a spend ledger of their own (results/cache/llm_extend.sqlite).

Stages
  screen    round 1 of three debaters on the 1,970 questions
  replay    the draws of `debate_source.py` without its two control arms
  label     one labeller of part V on the stated reasons of the adopting draws of `votes`
  analyze   outcomes and the tests X1 and X2 of plan_partX.md

    ./run.sh debate_extend.py --stage screen --tag ext_glmf --cap 110
    ./run.sh debate_extend.py --stage analyze

Writes results/debate/<tag>/ and results/summary/debate_extend.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

import debate_game as dg
import debate_source as ds
import debate_trace as dt
import debate_trace_analysis as dta
import debate_validate as dv

CACHE = dg.WS / "results" / "cache" / "llm_extend.sqlite"
MODELS = {"ext_glmf": "adaption/glm-5.3-flash", "ext_glm": "adaption/glm-5.2"}
TAGS = list(MODELS)
OLD = {"ext_glmf": "main_glmf", "ext_glm": "main_glm"}  # the run of part T of the same model
MIN_UNITS = 30
SEED = 20261213
# the two arms of the test; the functions of part W read these tables
ds.CACHE = CACHE
ds.DRAWS = {"none": 8, "votes": 8}
ds.MIN_PARSED = {"none": 6, "votes": 6}


def new_qids() -> list[str]:
    """The questions of the registered range that part T did not ask, in pool order."""
    used = set(dt.union_qids())
    return [q["qid"] for q in dg.load_pool(None, 20261124)[150:] if q["qid"] not in used]


async def screen(args) -> None:
    out_dir = dg.OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = dt.load_questions("pool.jsonl")
    qids = new_qids()[:args.limit]
    llm = dt.TraceLLM(args.cap, args.rate, args.concurrency, cache=CACHE)
    gate = asyncio.Semaphore(args.concurrency)
    t0 = time.time()

    async def first(q: dict, d: str) -> dict:
        async with gate:
            return await dt.draw(llm, MODELS[args.tag], dg.r1_messages(q, d), 0, dg.letters(q),
                                 1.0, 12000)

    async def one(qid: str) -> dict:
        q = questions[qid]
        got = await asyncio.gather(*(first(q, d) for d in dg.DEBATERS))
        return {"qid": qid, "subject": q["subject"], "key": dg.LETTERS[q["answer"]],
                "r1": {d: {"answer": g["answer"], "reason": g["reason"], "trace": g["trace"]}
                       for d, g in zip(dg.DEBATERS, got)}}

    path = out_dir / "screen_trace.jsonl"
    part = path.with_suffix(".partial")
    done = 0
    with part.open("w") as f:
        for coro in asyncio.as_completed([one(q) for q in qids]):
            f.write(json.dumps(await coro) + "\n")
            f.flush()
            done += 1
            if done % 50 == 0 or done == len(qids):
                print(f"{args.tag} screen {done}/{len(qids)}  {llm.summary()}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    os.replace(part, path)
    meta = {"model": MODELS[args.tag], "temperature": 1.0, "pool": "pool.jsonl",
            "max_tokens": 12000, "questions": len(qids), "units_from": "screen",
            "question_rule": "registered range without the questions of part T", "offset": 150}
    # the second file tells the functions of parts T and W where the units come from
    for name in ("screen_trace_meta.json", "trace_draws_meta.json"):
        (out_dir / name).write_text(json.dumps(meta, indent=1))
    print("wrote", path)


def stats(rows: list[dict]) -> dict:
    a = {arm: dta.adoption(rows, arm) for arm in ds.DRAWS}
    ad = [r for r in rows if r["arm"] == "votes" and r["adopt"]]
    af = 1 - a["none"] / a["votes"] if a["votes"] else float("nan")
    out = {"adopt_none": a["none"], "adopt_votes": a["votes"], "af": af,
           "votes_minus_none": a["votes"] - a["none"], "list": dta.share(ad, "list"),
           "union": dta.share(ad, "union"), "union_missing": dta.share(ad, "union_missing")}
    out["gap"] = af - out["union"]
    out["gap_list"] = af - out["list"]
    out["gap_missing"] = af - out["union_missing"]
    return out


def analyze(args) -> None:
    out = {"runs": {}, "pooled": {}}
    for tag in TAGS:
        if not (dg.OUT / tag / "source_draws.jsonl").exists():
            continue
        rows, info = ds.load(tag)
        if not rows:
            continue
        m = dta.bootstrap(rows, stats, args.boot, args.seed)
        scr = dta.read(dg.OUT / tag / "screen_trace.jsonl")
        firsts = [[v["answer"] for v in r["r1"].values()] for r in scr]
        info.update(screened=len(scr), screen_parsed=sum(None not in a for a in firsts),
                    screen_disagree=sum(None not in a and len(set(a)) > 1 for a in firsts))
        m["info"] = info
        m["adopting_votes"] = sum(r["arm"] == "votes" and r["adopt"] for r in rows)
        if info["units"] >= MIN_UNITS:
            m["X2"] = bool(m["votes_minus_none"]["lo90"] > 0)
            if len(info["labellers"]) == len(dv.LABELLERS):
                m["X1"] = bool(m["gap"]["lo"] > 0)
        out["runs"][tag] = m
        # described, no test: these questions together with those of part W
        if (dg.OUT / OLD[tag] / "source_draws.jsonl").exists():
            old = [r for r in ds.load(OLD[tag])[0] if r["arm"] in ds.DRAWS]
            p = dta.bootstrap(rows + old, stats, args.boot, args.seed)
            p["units"] = len({(r["qid"], r["debater"]) for r in rows + old})
            out["pooled"][tag] = p
        print(f"== {tag}  {info}  adopting votes draws {m['adopting_votes']}")
        for k in stats(rows):
            v = m[k]
            print(f"   {k:18s} {100 * v['mean']:6.1f} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
                  f"  5th {100 * v['lo90']:.1f}")
        print("   tests", {k: m[k] for k in ("X1", "X2") if k in m})
    (dta.SUM / "debate_extend.json").write_text(json.dumps(out, indent=1))
    print("wrote", dta.SUM / "debate_extend.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen", "replay", "label", "analyze"], required=True)
    ap.add_argument("--tag", choices=TAGS)
    ap.add_argument("--labeller", choices=dv.LABELLERS, default=dv.GEMMA)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=4000, help="label stage")
    ap.add_argument("--rate", type=float, default=21.0)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--cap", type=float, default=None, help="USD ceiling of the extend ledger")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.stage == "analyze":
        analyze(args)
        return
    if not args.tag or args.cap is None:
        ap.error("--tag and --cap are required for stages with model calls")
    asyncio.run({"screen": screen, "replay": ds.replay, "label": ds.label}[args.stage](args))


if __name__ == "__main__":
    main()
