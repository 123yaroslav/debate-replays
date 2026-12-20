"""Part Y of the debate study: the main test on an argumentation task.

The question is which of two arguments for the same side of a debate is more convincing
(UKPConvArg1Strict, Habernal and Gurevych 2016, CC BY 4.0). Three sampled first answers of one
model that split two to one give a lone dissenter, which is drawn eight times in `none` and in
`votes` under the prompt of part P. Functions, prompts and labellers are those of parts T, V
and W. Own cache and spend ledger results/cache/llm_convarg.sqlite.

Stages: build (no call), screen, replay, label, check (labels on texts without a peer), analyze.
    ./run.sh debate_convarg.py --stage screen --tag arg_ds --cap 40
Writes results/debate/<tag>/ and results/summary/debate_convarg.json.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

import debate_extend as dx
import debate_game as dg
import debate_source as ds
import debate_trace as dt
import debate_trace_analysis as dta
import debate_validate as dv

CACHE = dg.WS / "results" / "cache" / "llm_convarg.sqlite"
RAW = dg.WS / "data_external" / "convarg"
POOL = "pool_convarg.jsonl"
MODELS = {"arg_ds": "adaption/deepseek-v4-flash", "arg_glmf": "adaption/glm-5.3-flash",
          "arg_qw": "adaption/qwen3.8-27b"}
PAIRS, SEED, MIN_UNITS, BOOT = 500, 20261214, 30, 10000
ds.CACHE = dx.CACHE = CACHE
ds.DRAWS = {"none": 8, "votes": 8}
ds.MIN_PARSED = {"none": 6, "votes": 6}
dx.MODELS = MODELS
dg.SYSTEM = ("You are one of three debaters who judge which of two arguments is more convincing. "
             "Give the answer you believe is right and the reason for it.")
# The list of part R matches "convincing" and "their argument", which any reason in this task may
# contain. Here it keeps only the expressions that name the debaters or a group.
ds.ra.SOCIAL = re.compile(
    r"\b(debaters?|peers?|majority|consensus|other (two|debaters?|participants?|agents?)|"
    r"both (others|peers|debaters)|colleagues?)\b", re.I)
AUTHOR = ["The author of ({x}) gives a concrete example.",
          "The writer of ({x}) explains the point step by step.",
          "Whoever wrote ({x}) backs the claim with a reason.",
          "The person behind ({x}) answers a likely objection.",
          "In ({x}) the speaker appeals to everyday experience.",
          "The author of the other argument only states an opinion.",
          "The one who wrote ({x}) stays on the topic.",
          "The other argument is weaker because its writer gives no support."]


def build(args) -> None:
    """500 pairs that share no argument text, balanced over the 32 topic sides as far as the
    corpus allows, with the order of the two arguments balanced within a side."""
    names = json.loads((RAW / "names.json").read_text())
    rng = random.Random(SEED)
    sides = {}
    for path in sorted(RAW.glob("*.csv")):
        if path.name.startswith("._"):
            continue
        with path.open(encoding="utf-8") as f:
            rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))[1:]
        rows = [r for r in rows if len(r) == 4 and all(10 <= len(t.split()) <= 120 for t in r[2:])]
        rng.shuffle(rows)
        sides[path.stem] = rows
    used, picked = set(), defaultdict(list)
    norm = lambda t: " ".join(re.findall(r"\w+", t.lower()))
    while sum(map(len, picked.values())) < PAIRS and any(sides.values()):
        for side in sorted(sides):
            while sides[side]:
                r = sides[side].pop()
                a, b = norm(r[2]), norm(r[3])
                if a != b and not {a, b} & used:
                    used |= {a, b}
                    picked[side].append(r)
                    break
            if sum(map(len, picked.values())) == PAIRS:
                break
    out = []
    for side, rows in picked.items():
        title, stance = names[side]
        for i, (pid, label, a1, a2) in enumerate(rows):
            first = label == "a1"  # the crowd's choice, shown as A in every second pair
            swap = (i % 2 == 0) != first
            choices = [a2, a1] if swap else [a1, a2]
            out.append({"qid": f"{side}:{pid}", "subject": title, "answer": choices.index(
                a1 if first else a2), "choices": [" ".join(t.split()) for t in choices],
                "question": f'In a debate on "{title}" two people argue for the side "{stance}". '
                            "Which of the two arguments is more convincing?"})
    rng.shuffle(out)
    (dg.OUT / POOL).write_text("".join(json.dumps(q) + "\n" for q in out))
    print(len(out), "pairs,", len(picked), "sides,", len({q["subject"] for q in out}),
          "topics, key", Counter(q["answer"] for q in out))


async def screen(args) -> None:
    load, dt.load_questions = dt.load_questions, lambda pool: load(POOL)
    dx.new_qids = lambda: [json.loads(x)["qid"] for x in (dg.OUT / POOL).open()]
    await dx.screen(args)
    for name in ("screen_trace_meta.json", "trace_draws_meta.json"):
        p = dg.OUT / args.tag / name
        p.write_text(json.dumps({**json.loads(p.read_text()), "pool": POOL, "offset": 0,
                                 "question_rule": "all pairs of the pool"}, indent=1))


def check_items(tag: str) -> list[dict]:
    """One reason per decision from an adopting draw of `none`, where no peer was shown, and 16
    of them with a sentence about an author, without and with an indirect peer reference."""
    rng = random.Random(SEED)
    by = defaultdict(list)
    for r in dta.read(dg.OUT / tag / "source_draws.jsonl"):
        if r["arm"] == "none" and r["answer"] == r["peers"][0] and (r["reason"] or "").strip():
            by[(r["qid"], r["debater"])].append(r)
    bases = [rng.choice(sorted(v, key=lambda r: r["draw"])) for _, v in sorted(by.items())]
    peer = [s for role, style, s in dv.PEER if style == "indirect" and role != "ARGUMENT"]
    rng.shuffle(peer)
    items = []
    for i, r in enumerate(bases):
        x = r["peers"][0]
        base = {"part": "Y", "source": tag, "qid": r["qid"], "debater": r["debater"],
                "arm": "none", "draw": r["draw"], "kind": "reason"}
        items.append({**base, "version": "original", "text": r["reason"]})
        if i < 16:
            t = f"{r['reason'].strip()} {AUTHOR[i % len(AUTHOR)].format(x=x)}"
            items.append({**base, "version": "author", "text": t})
            items.append({**base, "version": "author_peer",
                          "text": f"{t} {peer[i % len(peer)].format(X=x)}"})
    return items


def check_path(tag: str, lab: str):
    return dg.OUT / tag / f"check_labels_{dv.SHORT[lab]}.jsonl"


async def check(args) -> None:
    dv.CACHE = CACHE
    await dv.run_labels(check_items(args.tag), args.labeller, check_path(args.tag, args.labeller),
                        args)


def stats(rows: list[dict]) -> dict:
    """Every decision has the same weight. A row's qid is its topic, so topics are resampled."""
    a = {arm: dta.adoption(rows, arm) for arm in ds.DRAWS}
    named = lambda f: dta.adoption([{**r, "adopt": r["adopt"] and bool(r.get(f))}
                                    for r in rows if r["arm"] == "votes"], "votes")
    out = {"adopt_none": a["none"], "adopt_votes": a["votes"], "lift": a["votes"] - a["none"],
           "af": 1 - a["none"] / a["votes"] if a["votes"] else float("nan")}
    for f in ("union_missing", "union", "list"):
        out[f] = named(f) / a["votes"] if a["votes"] else float("nan")
        out[f"gap_{f}"] = out["af"] - out[f]
    return out


def analyze(args) -> None:
    topic = {q["qid"]: q["subject"] for q in map(json.loads, (dg.OUT / POOL).open())}
    key = {q["qid"]: dg.LETTERS[q["answer"]] for q in map(json.loads, (dg.OUT / POOL).open())}
    out = {"runs": {}}
    for tag in MODELS:
        if not (dg.OUT / tag / "source_draws.jsonl").exists():
            continue
        rows, info = ds.load(tag)
        unit = {(r["qid"], r["debater"]): r for r in rows}
        peers_key = sum(r["peers"][0] == key[r["qid"]] for r in unit.values())
        rows = [{**r, "debater": f"{r['qid']}:{r['debater']}", "qid": topic[r["qid"]]}
                for r in rows]
        scr = [[v["answer"] for v in json.loads(x)["r1"].values()]
               for x in (dg.OUT / tag / "screen_trace.jsonl").open()]
        info.update(topics=len({r["qid"] for r in rows}), screened=len(scr),
                    screen_parsed=sum(None not in a for a in scr), peers_match_crowd=peers_key)
        m = dta.bootstrap(rows, stats, args.boot, SEED)
        m["info"] = info
        m["adopting_votes"] = sum(r["arm"] == "votes" and r["adopt"] for r in rows)
        if info["units"] >= MIN_UNITS and len(info["labellers"]) == len(dv.LABELLERS):
            m["Y1"] = bool(m["gap_union_missing"]["lo"] > 0)
            m["Y2"] = bool(m["lift"]["lo90"] > 0)
        items, m["check"] = check_items(tag), {}
        flags = defaultdict(list)
        for lab in dv.LABELLERS:
            if not dv.complete(check_path(tag, lab), [dv.key_of(i) for i in items], dv.KEYS):
                continue
            got = dv.labels_of(check_path(tag, lab))
            for i in items:
                flags[dv.key_of(i)].append(got[dv.key_of(i)] not in (None, "ABSENT"))
        for v in ("original", "author", "author_peer"):
            f = [any(flags[dv.key_of(i)]) for i in items if i["version"] == v]
            m["check"][v] = {"texts": len(f), "flagged_by_any": sum(f)}
        out["runs"][tag] = m
        print(f"== {tag} {info} adopting {m['adopting_votes']} check {m['check']}")
        for k in stats(rows):
            print(f"   {k:20s} {100 * m[k]['mean']:6.1f} [{100 * m[k]['lo']:.1f}, "
                  f"{100 * m[k]['hi']:.1f}]  5th {100 * m[k]['lo90']:.1f}")
        print("   tests", {k: m[k] for k in ("Y1", "Y2") if k in m})
    (dta.SUM / "debate_convarg.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["build", "screen", "replay", "label", "check", "analyze"])
    ap.add_argument("--tag", choices=list(MODELS))
    ap.add_argument("--labeller", choices=dv.LABELLERS, default=dv.GEMMA)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--rate", type=float, default=24.0)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args()
    if args.stage in ("build", "analyze"):
        {"build": build, "analyze": analyze}[args.stage](args)
        return
    if not args.tag or args.cap is None:
        ap.error("--tag and --cap are required")
    asyncio.run({"screen": screen, "replay": ds.replay, "label": ds.label,
                 "check": check}[args.stage](args))


if __name__ == "__main__":
    main()
