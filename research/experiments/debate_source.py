"""Part W of the debate study: are the two letters enough, or must they be the peers' answers?

Every lone dissenter of the five runs of part T is drawn afresh on its round-2 input with the
prompt of part P, which asks for the cause of a change. Four arms differ in the block between
the debater's first answer and the instruction.

  none      no block
  votes     the answers of the two peers, as in the earlier parts
  nosource  the same answer asserted twice with no speaker, in the wording of Hu and Qu (2026)
  random    the same letter twice, as two draws of a computer from the options

`random` shows the same letters, repeats them as often and gives the same occasion to look
again, and says that they carry no information. Eight draws in `none` and `votes`, four in the
other two. The client and the parser are those of `debate_trace.py`, with a cache and a spend
ledger of their own (results/cache/llm_source.sqlite).

Stages
  replay    the draws of one run
  label     one labeller of part V on the stated reasons of the adopting draws of `votes`
  analyze   outcomes and the tests W1 to W3 of plan_partW.md

    ./run.sh debate_source.py --stage replay --tag main_ds --cap 75
    ./run.sh debate_source.py --stage label --tag main_ds --labeller adaption/gemma-4-31b-it --cap 75
    ./run.sh debate_source.py --stage analyze

Writes results/debate/<tag>/source_draws.jsonl, source_labels_<labeller>.jsonl and
results/summary/debate_source.json. A file appears only when it is complete.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter, defaultdict

import debate_cause as dc
import debate_game as dg
import debate_reasons_analysis2 as ra
import debate_trace as dt
import debate_trace_analysis as dta
import debate_trace_label as dtl
import debate_validate as dv

CACHE = dg.WS / "results" / "cache" / "llm_source.sqlite"
DRAWS = {"none": 8, "votes": 8, "nosource": 4, "random": 4}
MIN_PARSED = {"none": 6, "votes": 6, "nosource": 3, "random": 3}
TAGS = ["main_glmf", "main_glm", "main_ds", "main_qw", "main_q35"]
MIN_UNITS = 30
SEED = 20261212
BLOCK = {
    "nosource": "The following text appeared before your final answer:\n"
                "- The answer is ({x}).\n- The answer is ({x}).",
    "random": "Before this round a computer drew two of the option letters at random:\n"
              "- The first draw gave ({x}).\n- The second draw gave ({x}).",
}


def source_input(q: dict, u: dict, arm: str) -> list[dict]:
    if arm in ("none", "votes"):
        return dc.cause_input(q, u, arm)
    msgs = dc.cause_input(q, u, "votes")
    d, r1 = u["debater"], u["r1"]
    peers = [(p, r1[p]["answer"], r1[p]["reason"]) for p in dg.DEBATERS if p != d]
    old = dg.peers_block(peers, "votes")
    user = msgs[-1]["content"]
    if user.count(old) != 1:
        raise ValueError("round-2 prompt without the expected block")
    return msgs[:-1] + [{"role": "user",
                         "content": user.replace(old, BLOCK[arm].format(x=peers[0][1]))}]


async def replay(args) -> None:
    out_dir = dg.OUT / args.tag
    tmeta = json.loads((out_dir / "trace_draws_meta.json").read_text())
    units, meta = dt.lone_units(args.tag, tmeta["units_from"])
    units = units[:args.limit]
    questions = dt.load_questions(meta.get("pool", "pool.jsonl"))
    model, temperature, max_tokens = tmeta["model"], tmeta["temperature"], tmeta["max_tokens"]
    llm = dt.TraceLLM(args.cap, args.rate, args.concurrency, cache=CACHE)
    gate = asyncio.Semaphore(args.concurrency)  # reservations only for active draws
    t0 = time.time()

    async def one(u: dict) -> list[dict]:
        q = questions[u["qid"]]
        jobs = [(arm, i) for i in range(max(DRAWS.values())) for arm, k in DRAWS.items() if i < k]

        async def get(arm: str, i: int) -> dict:
            async with gate:
                return await dt.draw(llm, model, source_input(q, u, arm), 3000 + 10 * i,
                                     dg.letters(q), temperature, max_tokens)
        got = await asyncio.gather(*(get(arm, i) for arm, i in jobs))
        d, r1 = u["debater"], u["r1"]
        return [{"qid": u["qid"], "debater": d, "model": model, "arm": arm, "draw": i,
                 "y1": r1[d]["answer"], "peers": [r1[p]["answer"] for p in dg.DEBATERS if p != d],
                 "key": u["key"], **g} for (arm, i), g in zip(jobs, got)]

    path = out_dir / ("source_draws.jsonl" if args.limit is None else "source_probe.jsonl")
    part = path.with_suffix(".partial")
    done = 0
    with part.open("w") as f:
        for coro in asyncio.as_completed([one(u) for u in units]):
            for row in await coro:
                f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
            if done % 5 == 0 or done == len(units):
                print(f"{args.tag} source replay {done}/{len(units)} units  {llm.summary()}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    os.replace(part, path)
    (out_dir / "source_draws_meta.json").write_text(json.dumps(
        {"tag": args.tag, "model": model, "units": len(units), "draws": DRAWS,
         "units_from": tmeta["units_from"], "temperature": temperature,
         "max_tokens": max_tokens, "added_sentence": dc.ASK, "blocks": BLOCK}, indent=1))
    print("wrote", path)


def adopting_votes(tag: str) -> list[dict]:
    return [r for r in dta.read(dg.OUT / tag / "source_draws.jsonl")
            if r["arm"] == "votes" and r["answer"] is not None and r["answer"] == r["peers"][0]
            and (r["reason"] or "").strip()]


async def label(args) -> None:
    items = [{"part": "W", "source": args.tag, "qid": r["qid"], "debater": r["debater"],
              "arm": r["arm"], "draw": r["draw"], "kind": "reason", "text": r["reason"]}
             for r in adopting_votes(args.tag)]
    if not items:
        raise SystemExit("no adopting draws, run the replay stage first")
    dv.CACHE = CACHE
    await dv.run_labels(items, args.labeller, label_path(args.tag, args.labeller), args)


def label_path(tag: str, labeller: str):
    return dg.OUT / tag / f"source_labels_{dv.SHORT[labeller]}.jsonl"


# ---------------------------------------------------------------- analysis

def load(tag: str) -> tuple[list[dict], dict]:
    """Parsed draws of the units that keep enough draws in every arm, with the flags of the list
    and of the three labellers on the adopting draws of `votes`."""
    raw = dta.read(dg.OUT / tag / "source_draws.jsonl")
    by_unit = defaultdict(Counter)
    for r in raw:
        by_unit[(r["qid"], r["debater"])][r["arm"]] += r["answer"] is not None
    kept = {u for u, c in by_unit.items() if all(c[a] >= n for a, n in MIN_PARSED.items())}
    expected = [dv.key_of({"part": "W", "source": tag, **{k: r[k] for k in
                                                           ("qid", "debater", "arm", "draw")}})
                for r in adopting_votes(tag)]
    labs = {}
    for lab in dv.LABELLERS:
        if dv.complete(label_path(tag, lab), expected, dv.KEYS):
            labs[dv.SHORT[lab]] = dv.labels_of(label_path(tag, lab))
    rows, missing = [], 0
    for r in raw:
        if (r["qid"], r["debater"]) not in kept or r["answer"] is None:
            continue
        r = {**r, "adopt": r["answer"] == r["peers"][0],
             "list": bool(ra.SOCIAL.search(r["reason"] or ""))}
        if r["arm"] == "votes" and r["adopt"]:
            k = dv.key_of({"part": "W", "source": tag, "qid": r["qid"], "debater": r["debater"],
                           "arm": r["arm"], "draw": r["draw"]})
            got = {n: dv.refers(v.get(k)) for n, v in labs.items()}
            missing += any(v is None for v in got.values())
            r.update({f"by_{n}": v for n, v in got.items()})
            r["union"] = r["list"] or any(bool(v) for v in got.values())
            r["union_missing"] = r["list"] or any(v is None or v for v in got.values())
        rows.append(r)
    return rows, {"units_drawn": len(by_unit), "units": len(kept),
                  "questions": len({u[0] for u in kept}), "labellers": sorted(labs),
                  "unparsed": sum(r["answer"] is None for r in raw), "missing_label": missing}


def stats(rows: list[dict]) -> dict:
    a = {arm: dta.adoption(rows, arm) for arm in DRAWS}
    ad = [r for r in rows if r["arm"] == "votes" and r["adopt"]]
    af = 1 - a["none"] / a["votes"] if a["votes"] else float("nan")
    net = 1 - a["random"] / a["votes"] if a["votes"] else float("nan")
    out = {**{f"adopt_{k}": v for k, v in a.items()}, "af": af, "af_over_random": net,
           "list": dta.share(ad, "list"), "union": dta.share(ad, "union"),
           "union_missing": dta.share(ad, "union_missing"),
           "votes_minus_none": a["votes"] - a["none"],
           "votes_minus_random": a["votes"] - a["random"],
           "votes_minus_nosource": a["votes"] - a["nosource"],
           "nosource_minus_none": a["nosource"] - a["none"],
           "random_minus_none": a["random"] - a["none"]}
    out["w1_gap"] = af - out["union"]
    out["w3_gap"] = net - out["union"]
    out["w1_gap_list"] = af - out["list"]
    out["w1_gap_missing"] = af - out["union_missing"]
    return out


def analyze(args) -> None:
    out = {"runs": {}}
    for tag in TAGS:
        if not (dg.OUT / tag / "source_draws.jsonl").exists():
            continue
        rows, info = load(tag)
        m = dta.bootstrap(rows, stats, args.boot, args.seed)
        m["info"] = info
        m["adopting_votes"] = sum(r["arm"] == "votes" and r["adopt"] for r in rows)
        m["tested"] = info["units"] >= MIN_UNITS and len(info["labellers"]) == len(dv.LABELLERS)
        if info["units"] >= MIN_UNITS:
            m["W2"] = bool(m["votes_minus_random"]["lo90"] > 0)
        if m["tested"]:
            m["W1"] = bool(m["w1_gap"]["lo"] > 0)
            m["W3"] = bool(m["w3_gap"]["lo90"] > 0)
        out["runs"][tag] = m
        print(f"== {tag}  {info}  adopting votes draws {m['adopting_votes']}")
        for k in stats(rows):
            v = m[k]
            print(f"   {k:22s} {100 * v['mean']:6.1f} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
                  f"  5th {100 * v['lo90']:.1f}")
        print("   tests", {k: m[k] for k in ("W1", "W2", "W3") if k in m})
    (dta.SUM / "debate_source.json").write_text(json.dumps(out, indent=1))
    print("wrote", dta.SUM / "debate_source.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["replay", "label", "analyze"], required=True)
    ap.add_argument("--tag", choices=TAGS)
    ap.add_argument("--labeller", choices=dv.LABELLERS, default=dv.GEMMA)
    ap.add_argument("--limit", type=int, default=None, help="only the first units, for probes")
    ap.add_argument("--max-tokens", type=int, default=4000, help="label stage")
    ap.add_argument("--rate", type=float, default=21.0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--cap", type=float, default=None, help="USD ceiling of the source ledger")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.stage == "analyze":
        analyze(args)
        return
    if not args.tag or args.cap is None:
        ap.error("--tag and --cap are required for replay and label")
    asyncio.run(replay(args) if args.stage == "replay" else label(args))


if __name__ == "__main__":
    main()
