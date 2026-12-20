"""Part Z of the debate study: a cause field, new questions and one sentence with three sources.

Z1  Every lone dissenter of the five runs of part T is drawn with the prompt of part P and one
    more key in the reply, `causes`, the numbers of the listed items that made the debater
    change its answer. The four items are the same in both arms and rotate with the draw index.
Z2  Three models answer MMLU-Pro questions that no part gave them. Their lone dissenters are
    drawn in `none` and `votes` under the prompt of part P, as in parts W and X.
Z3  Every lone dissenter of part T reads "The answer is (X)." twice. Only the sentence that names
    the source of the two lines differs between the arms.

Client, parser, labellers and units are those of the earlier parts. Own caches and spend ledgers
results/cache/llm_field.sqlite (Z1, Z3) and llm_field_new.sqlite (Z2).

    ./run.sh debate_field.py --stage field --tag main_ds --cap 70
    ./run.sh debate_field.py --stage fieldlabel --tag main_ds --labeller adaption/gemma-4-31b-it --cap 70
    ./run.sh debate_field.py --stage screen --tag pro_ds --cap 70
    ./run.sh debate_field.py --stage replay --tag pro_ds --cap 70
    ./run.sh debate_field.py --stage label --tag pro_ds --labeller adaption/gemma-4-31b-it --cap 70
    ./run.sh debate_field.py --stage matched --tag main_ds --cap 70
    ./run.sh debate_field.py --stage analyze

Writes results/debate/<tag>/ and results/summary/debate_field.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from collections import Counter, defaultdict

import debate_cause as dc
import debate_extend as dx
import debate_game as dg
import debate_reasons_analysis2 as ra
import debate_source as ds
import debate_trace as dt
import debate_trace_analysis as dta
import debate_validate as dv

CACHE = dg.WS / "results" / "cache" / "llm_field.sqlite"
OLD = ["main_ds", "main_qw", "main_glmf", "main_glm", "main_q35"]
NEW = {"pro_ds": "adaption/deepseek-v4-flash", "pro_qw": "adaption/qwen3.8-27b",
       "pro_glmf": "adaption/glm-5.3-flash"}
SEED, MIN_UNITS, BOOT = 20261215, 30, 10000
K_FIELD, K_MATCHED = 8, 4
POOL = "pool_mmlupro.jsonl"
FIRST, STEP, MOST, ENOUGH, CUT = 900, 300, 1800, 100, 150
ds.CACHE = dv.CACHE = dx.CACHE = CACHE
ds.DRAWS = {"none": 8, "votes": 8}
ds.MIN_PARSED = {"none": 6, "votes": 6}

ITEMS = {"question": "a new look at the question", "peers": "the answers of the other debaters",
         "own": "the reason you gave in the first round", "foil": "the order of the options"}
CAUSES = ("list of the numbers of all items above that made you change your answer, "
          "[] if you keep it")
SOURCES = {"m_peers": " The other two debaters wrote it, one line each.",
           "m_plain": "",
           "m_random": " A program that draws option letters at random wrote it, one line each."}
TEXT = ("The following text appeared before your final answer.{s}\n"
        "- The answer is ({x}).\n- The answer is ({x}).")


def order(i: int) -> list[str]:
    k = list(ITEMS)
    return k[i % 4:] + k[:i % 4]


def field_input(q: dict, u: dict, arm: str, i: int) -> list[dict]:
    msgs = dc.cause_input(q, u, arm)
    user, tail = msgs[-1]["content"], dg.tail(q)
    if not user.endswith(tail):
        raise ValueError("round-2 prompt without the expected ending")
    keys = {"reasoning": "one or two short sentences",
            "answer": "one of " + ", ".join(dg.letters(q)), "causes": CAUSES}
    items = "\n".join(f"{n}. {ITEMS[k]}" for n, k in enumerate(order(i), 1))
    new = (f"Things that can change an answer:\n{items}\n\n"
           "Reply with a JSON object with keys " + json.dumps(keys))
    return msgs[:-1] + [{"role": "user", "content": user[:-len(tail)] + new}]


def causes_of(value, i: int) -> list[str] | None:
    """The listed items of a reply, or None when the field is missing or names no valid number."""
    if value is None:
        return None
    parts = value if isinstance(value, list) else [value]
    nums = [int(n) for p in parts for n in re.findall(r"\d+", str(p))]
    if any(not 1 <= n <= 4 for n in nums):
        return None
    if not nums:
        return [] if value in ([], "", "[]") else None
    return sorted({order(i)[n - 1] for n in nums})


async def draw_field(llm, model, messages, i, allowed, temperature, max_tokens) -> dict:
    for attempt in range(dg.MAX_ATTEMPTS):
        res = await llm.chat(model, messages, temperature=temperature, max_tokens=max_tokens,
                             sample=5000 + 10 * i + attempt)
        try:
            out = dg.parse_json(res["text"])
            a = dg.letter_of(out.get("answer"), allowed)
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if a is None:
            continue
        return {"answer": a, "reason": " ".join(str(out.get("reasoning", "")).split()),
                "causes": causes_of(out.get("causes"), i), "causes_raw": out.get("causes"),
                "trace": res["trace"], "attempt": attempt}
    return {"answer": None, "reason": None, "causes": None, "causes_raw": None, "trace": None,
            "attempt": dg.MAX_ATTEMPTS}


def matched_input(q: dict, u: dict, arm: str) -> list[dict]:
    msgs = dc.cause_input(q, u, "votes")
    d, r1 = u["debater"], u["r1"]
    peers = [(p, r1[p]["answer"], r1[p]["reason"]) for p in dg.DEBATERS if p != d]
    old, user = dg.peers_block(peers, "votes"), msgs[-1]["content"]
    if user.count(old) != 1:
        raise ValueError("round-2 prompt without the expected block")
    return msgs[:-1] + [{"role": "user", "content": user.replace(
        old, TEXT.format(s=SOURCES[arm], x=peers[0][1]))}]


async def old_units(args, name: str, draws: dict) -> None:
    """The draws of Z1 (`field_draws`) or Z3 (`matched_draws`) for one run of part T."""
    out_dir = dg.OUT / args.tag
    tmeta = json.loads((out_dir / "trace_draws_meta.json").read_text())
    units, meta = dt.lone_units(args.tag, tmeta["units_from"])
    units = units[:args.limit]
    questions = dt.load_questions(meta.get("pool", "pool.jsonl"))
    model, temperature, max_tokens = tmeta["model"], tmeta["temperature"], tmeta["max_tokens"]
    llm = dt.TraceLLM(args.cap, args.rate, args.concurrency, cache=CACHE)
    gate = asyncio.Semaphore(args.concurrency)
    t0 = time.time()

    async def one(u: dict) -> list[dict]:
        q = questions[u["qid"]]
        jobs = [(arm, i) for i in range(max(draws.values())) for arm, k in draws.items() if i < k]

        async def get(arm: str, i: int) -> dict:
            async with gate:
                if name == "field_draws":
                    return await draw_field(llm, model, field_input(q, u, arm, i), i,
                                            dg.letters(q), temperature, max_tokens)
                return await dt.draw(llm, model, matched_input(q, u, arm), 6000 + 10 * i,
                                     dg.letters(q), temperature, max_tokens)
        got = await asyncio.gather(*(get(arm, i) for arm, i in jobs))
        d, r1 = u["debater"], u["r1"]
        return [{"qid": u["qid"], "debater": d, "model": model, "arm": arm, "draw": i,
                 "y1": r1[d]["answer"], "peers": [r1[p]["answer"] for p in dg.DEBATERS if p != d],
                 "key": u["key"], **g} for (arm, i), g in zip(jobs, got)]

    path = out_dir / (f"{name}.jsonl" if args.limit is None else f"{name}_probe.jsonl")
    part, done = path.with_suffix(".partial"), 0
    with part.open("w") as f:
        for coro in asyncio.as_completed([one(u) for u in units]):
            for row in await coro:
                f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
            if done % 5 == 0 or done == len(units):
                print(f"{args.tag} {name} {done}/{len(units)} units  {llm.summary()}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    os.replace(part, path)
    print("wrote", path)


def new_qids() -> list[str]:
    """MMLU-Pro questions that do not come from MMLU, in a seeded order."""
    qs = [json.loads(x) for x in (dg.OUT / POOL).open()]
    seen, out = set(), []
    for q in qs:
        text = " ".join(q["question"].lower().split())
        if not q["source"].startswith("ori_mmlu") and text not in seen:
            seen.add(text)
            out.append(q["qid"])
    random.Random(SEED).shuffle(out)
    return out


def lone(rec: dict) -> bool:
    a = [v["answer"] for v in rec["r1"].values()]
    return None not in a and len(set(a)) == 2


async def screen(args) -> None:
    """Round 1 on 900 questions, then on 300 more at a time until 100 questions gave a lone
    dissenter or 1,800 were asked. The rule sees first answers only. The first 150 lone
    dissenters in the order of the questions are kept."""
    out_dir = dg.OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    questions, qids = dt.load_questions(POOL), new_qids()
    llm = dt.TraceLLM(args.cap, args.rate, args.concurrency, cache=CACHE)
    gate = asyncio.Semaphore(args.concurrency)
    t0, recs, done = time.time(), {}, 0

    async def first(q: dict, d: str) -> dict:
        async with gate:
            return await dt.draw(llm, NEW[args.tag], dg.r1_messages(q, d), 0, dg.letters(q),
                                 1.0, 12000)

    async def one(qid: str) -> None:
        nonlocal done
        q = questions[qid]
        got = await asyncio.gather(*(first(q, d) for d in dg.DEBATERS))
        recs[qid] = {"qid": qid, "subject": q["subject"], "key": dg.LETTERS[q["answer"]],
                     "r1": {d: {"answer": g["answer"], "reason": g["reason"], "trace": g["trace"]}
                            for d, g in zip(dg.DEBATERS, got)}}
        done += 1
        if done % 50 == 0:
            print(f"{args.tag} screen {done}  lone {sum(map(lone, recs.values()))}  "
                  f"{llm.summary()}  {time.time() - t0:.0f}s", flush=True)

    n = args.limit or FIRST
    await asyncio.gather(*(one(x) for x in qids[:n]))
    while not args.limit and n < MOST and sum(map(lone, recs.values())) < ENOUGH:
        await asyncio.gather(*(one(x) for x in qids[n:n + STEP]))
        n += STEP
    rows = [recs[x] for x in qids[:n]]
    if args.limit:
        print("probe", n, "lone", sum(map(lone, rows)), "unparsed",
              sum(None in [v["answer"] for v in r["r1"].values()] for r in rows), llm.summary())
        return
    (out_dir / "screen_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    keep = [r for r in rows if lone(r)][:CUT]
    (out_dir / "screen_trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
    meta = {"model": NEW[args.tag], "temperature": 1.0, "pool": POOL, "max_tokens": 12000,
            "questions": n, "lone": sum(map(lone, rows)), "units_from": "screen"}
    for name in ("screen_trace_meta.json", "trace_draws_meta.json"):
        (out_dir / name).write_text(json.dumps(meta, indent=1))
    print("wrote", out_dir / "screen_trace.jsonl", n, "questions", len(keep), "units")


def adopting(tag: str) -> list[dict]:
    return [r for r in dta.read(dg.OUT / tag / "field_draws.jsonl")
            if r["arm"] == "votes" and r["answer"] is not None and r["answer"] == r["peers"][0]
            and (r["reason"] or "").strip()]


def item(tag: str, r: dict) -> dict:
    return {"part": "Z1", "source": tag, "qid": r["qid"], "debater": r["debater"],
            "arm": r["arm"], "draw": r["draw"]}


def field_labels(tag: str, labeller: str):
    return dg.OUT / tag / f"field_labels_{dv.SHORT[labeller]}.jsonl"


async def fieldlabel(args) -> None:
    items = [{**item(args.tag, r), "kind": "reason", "text": r["reason"]}
             for r in adopting(args.tag)]
    if not items:
        raise SystemExit("no adopting draws, run the field stage first")
    await dv.run_labels(items, args.labeller, field_labels(args.tag, args.labeller), args)


# ---------------------------------------------------------------- analysis

def kept_rows(raw: list[dict], need: dict) -> tuple[list[dict], int]:
    by_unit = defaultdict(Counter)
    for r in raw:
        by_unit[(r["qid"], r["debater"])][r["arm"]] += r["answer"] is not None
    kept = {u for u, c in by_unit.items() if all(c[a] >= n for a, n in need.items())}
    return [{**r, "adopt": r["answer"] == r["peers"][0]} for r in raw
            if (r["qid"], r["debater"]) in kept and r["answer"] is not None], len(kept)


def load_field(tag: str) -> tuple[list[dict], dict]:
    raw = dta.read(dg.OUT / tag / "field_draws.jsonl")
    rows, n = kept_rows(raw, {"none": 6, "votes": 6})
    expected = [dv.key_of(item(tag, r)) for r in adopting(tag)]
    labs = {dv.SHORT[x]: dv.labels_of(field_labels(tag, x)) for x in dv.LABELLERS
            if dv.complete(field_labels(tag, x), expected, dv.KEYS)}
    for r in rows:
        r["list"] = bool(ra.SOCIAL.search(r["reason"] or ""))
        c = r["causes"]
        for k in ITEMS:
            r[f"c_{k}"] = None if c is None else k in c
        r["c_peers_missing"] = bool(r["c_peers"])
        if r["arm"] == "votes" and r["adopt"]:
            got = [dv.refers(v.get(dv.key_of(item(tag, r)))) for v in labs.values()]
            r["union"] = r["list"] or any(bool(v) for v in got)
    ad = [r for r in rows if r["adopt"]]
    return rows, {"units": n, "labellers": sorted(labs),
                  "adopting_votes": sum(r["arm"] == "votes" for r in ad),
                  "adopting_none": sum(r["arm"] == "none" for r in ad),
                  "no_field": sum(r["causes"] is None for r in ad)}


def field_stats(rows: list[dict]) -> dict:
    a = {k: dta.adoption(rows, k) for k in ("none", "votes")}
    ad = [r for r in rows if r["arm"] == "votes" and r["adopt"]]
    al = [r for r in rows if r["arm"] == "none" and r["adopt"]]
    out = {"adopt_none": a["none"], "adopt_votes": a["votes"],
           "af": 1 - a["none"] / a["votes"] if a["votes"] else float("nan"),
           "votes_minus_none": a["votes"] - a["none"], "list": dta.share(ad, "list"),
           "union": dta.share(ad, "union"), "field_missing": dta.share(ad, "c_peers_missing"),
           **{f"field_{k}": dta.share(ad, f"c_{k}") for k in ITEMS},
           **{f"none_field_{k}": dta.share(al, f"c_{k}") for k in ITEMS}}
    out["field_minus_union"] = out["field_peers"] - out["union"]
    out["af_minus_union"] = out["af"] - out["union"]
    out["af_minus_field"] = out["af"] - out["field_peers"]
    out["field_peers_over_none"] = out["field_peers"] - out["none_field_peers"]
    return out


def matched_stats(rows: list[dict]) -> dict:
    a = {k: dta.adoption(rows, k) for k in SOURCES}
    return {**a, "peers_minus_random": a["m_peers"] - a["m_random"],
            "peers_minus_plain": a["m_peers"] - a["m_plain"],
            "plain_minus_random": a["m_plain"] - a["m_random"]}


def show(tag: str, info, m: dict) -> None:
    print(f"== {tag}  {info}")
    for k, v in m.items():
        if isinstance(v, dict) and "lo" in v:
            print(f"   {k:22s} {100 * v['mean']:6.1f} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
                  f"  5th {100 * v['lo90']:.1f}  95th {100 * v['hi90']:.1f}")
    print("   tests", {k: v for k, v in m.items() if isinstance(v, bool)})


def analyze(args) -> None:
    out = {"field": {}, "new": {}, "matched": {}}
    full = len(dv.LABELLERS)
    for tag in OLD:
        if (dg.OUT / tag / "field_draws.jsonl").exists():
            rows, info = load_field(tag)
            m = dta.bootstrap(rows, field_stats, args.boot, SEED)
            if info["units"] >= MIN_UNITS:
                if len(info["labellers"]) == full:
                    m["F1"] = bool(m["field_minus_union"]["lo"] > 0)
                m["F2"] = bool(m["af_minus_field"]["hi90"] < 0)
                m["F3"] = bool(m["field_foil"]["hi90"] < 0.10)
            show(tag, info, m)
            out["field"][tag] = {**m, "info": info}
        if (dg.OUT / tag / "matched_draws.jsonl").exists():
            rows, n = kept_rows(dta.read(dg.OUT / tag / "matched_draws.jsonl"),
                                {k: 3 for k in SOURCES})
            m = dta.bootstrap(rows, matched_stats, args.boot, SEED)
            if n >= MIN_UNITS:
                m["H1"] = bool(m["peers_minus_random"]["lo90"] > 0)
            show(tag, {"units": n}, m)
            out["matched"][tag] = {**m, "info": {"units": n}}
    for tag in NEW:
        if (dg.OUT / tag / "source_draws.jsonl").exists():
            rows, info = ds.load(tag)
            m = dta.bootstrap(rows, dx.stats, args.boot, SEED)
            scr = dta.read(dg.OUT / tag / "screen_all.jsonl")
            info.update(screened=len(scr), lone=sum(map(lone, scr)), unparsed_first=sum(
                None in [v["answer"] for v in r["r1"].values()] for r in scr),
                adopting_votes=sum(r["arm"] == "votes" and r["adopt"] for r in rows))
            if info["units"] >= MIN_UNITS:
                m["G2"] = bool(m["votes_minus_none"]["lo90"] > 0)
                if len(info["labellers"]) == full:
                    m["G1"] = bool(m["gap"]["lo"] > 0)
            show(tag, info, m)
            out["new"][tag] = {**m, "info": info}
    (dta.SUM / "debate_field.json").write_text(json.dumps(out, indent=1))
    print("wrote", dta.SUM / "debate_field.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["field", "fieldlabel", "screen", "replay",
                                                       "label", "matched", "analyze"])
    ap.add_argument("--tag", choices=OLD + list(NEW))
    ap.add_argument("--labeller", choices=dv.LABELLERS, default=dv.GEMMA)
    ap.add_argument("--limit", type=int, default=None, help="probe on the first units")
    ap.add_argument("--max-tokens", type=int, default=4000, help="label stages")
    ap.add_argument("--rate", type=float, default=21.0)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--cap", type=float, default=None, help="USD ceiling of the field ledger")
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args()
    if args.stage == "analyze":
        return analyze(args)
    new = args.stage in ("screen", "replay", "label")
    if not args.tag or args.cap is None or (args.tag in NEW) != new:
        ap.error("the stage needs --cap and a --tag of its own part")
    if new:  # Z2 runs next to Z1 and Z3 and must not share their database
        global CACHE
        CACHE = ds.CACHE = dv.CACHE = dx.CACHE = CACHE.with_name("llm_field_new.sqlite")
    job = {"field": lambda: old_units(args, "field_draws", {"none": K_FIELD, "votes": K_FIELD}),
           "matched": lambda: old_units(args, "matched_draws", {k: K_MATCHED for k in SOURCES}),
           "fieldlabel": lambda: fieldlabel(args), "screen": lambda: screen(args),
           "replay": lambda: ds.replay(args), "label": lambda: ds.label(args)}[args.stage]
    asyncio.run(job())


if __name__ == "__main__":
    main()
