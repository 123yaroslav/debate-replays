"""Analysis of the replays without an ally or with one voice of the majority (debate_support.py).

Units are the units of `debate_analysis.py` (all nine draws of the logged run parsed) whose new
draws were parsed too. For majority members the draws of the dissenter-line arms
(`debate_arms.py`) are needed as well. A debater adopts when its final answer is the first
answer of the other side, the dissenter for a member and the majority for a lone dissenter.

Intervals come from 2,000 bootstrap resamples of questions. `lo90` is the 5th percentile, the
bound of a one-sided test at the 5% level.

The script also scores a presentation in which equal answers are shown once and no debater is
told how many peers hold an answer. A member then reads the dissenter's line alone
(`solo_real`) and a lone dissenter reads one line of the majority (`one_real`). For every
two-to-one question with three kept debaters, the plurality of the three final answers is
compared with the key, for the first answers, for the first replay with no peers, for the
logged answers and for the first replay of the collapsed presentation.

    ./run.sh debate_support_analysis.py --tag main
Writes results/summary/debate_<tag>_support.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from debate_analysis import OUT, SUM, load_units

MEMBER_NEW = ["solo_real", "solo_restate", "solo_vote"]
LONE_NEW = ["one_real", "one_vote"]
LADDER = ["dvote", "drestate"]


def rate(u: dict, arm: str) -> float:
    """Share of the draws of an arm that equal the other side's first answer."""
    return float(np.mean([y == u["other"] for y in u["draws"][arm]]))


def mean_of(us: list[dict], fn) -> float:
    return float(np.mean([fn(u) for u in us])) if us else float("nan")


def members(us: list[dict]) -> list[dict]:
    return [u for u in us if u["position"] == "member"]


def lone(us: list[dict]) -> list[dict]:
    return [u for u in us if u["position"] == "lone"]


def diff(pick, a: str, b: str):
    return lambda us: mean_of(pick(us), lambda u: rate(u, a) - rate(u, b))


def plurality(answers: list[str]) -> str | None:
    top = Counter(answers).most_common(2)
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None


CONTRASTS = {
    # H1: a member adopts more when the line of its ally is removed
    "ally_removed": diff(members, "solo_real", "full"),
    # H2: without the ally, a reason with no premise moves a member beyond the bare vote
    "solo_restate_minus_vote": diff(members, "solo_restate", "solo_vote"),
    # H3: the restatement gains more without the ally than with it
    "restate_gain_solo_minus_ally": lambda us: mean_of(
        members(us), lambda u: (rate(u, "solo_restate") - rate(u, "solo_vote"))
        - (rate(u, "drestate") - rate(u, "dvote"))),
    # H4: two bare votes move a lone dissenter more than one bare vote
    "second_vote": diff(lone, "votes", "one_vote"),
    # H5: two real reasons move a lone dissenter more than one
    "second_reason": diff(lone, "full", "one_real"),
    "solo_premise": diff(members, "solo_real", "solo_restate"),
    "ally_premise": diff(members, "full", "drestate"),
    "solo_vote_minus_none": diff(members, "solo_vote", "none"),
    "one_vote_minus_none": diff(lone, "one_vote", "none"),
    "one_real_minus_one_vote": diff(lone, "one_real", "one_vote"),
}
BOUNDS = {"H1": "ally_removed", "H2": "solo_restate_minus_vote",
          "H3": "restate_gain_solo_minus_ally", "H4": "second_vote", "H5": "second_reason"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    units, _ = load_units(OUT / args.tag / "honest.jsonl")
    base = {(u["qid"], u["debater"]): u for u in units}
    ladder = {}
    for line in (OUT / args.tag / "arms_dissenter.jsonl").open():
        r = json.loads(line)
        if all(a is not None for arm in LADDER for a in r[arm]):
            ladder[(r["qid"], r["debater"])] = r
    kept, drop = [], Counter()
    for line in (OUT / args.tag / "arms_support.jsonl").open():
        r = json.loads(line)
        key = (r["qid"], r["debater"])
        u = base.get(key)
        if u is None:
            drop["unit dropped in the logged run"] += 1
            continue
        new = MEMBER_NEW if r["position"] == "member" else LONE_NEW
        if any(a is None for arm in new for a in r[arm]):
            drop["unparsed draw in a new arm"] += 1
            continue
        if r["position"] == "member":
            if key not in ladder:
                drop["member without the dissenter-line arms"] += 1
                continue
            for arm in LADDER:
                u["draws"][arm] = ladder[key][arm]
        for arm in new:
            u["draws"][arm] = r[arm]
        u.update(position=r["position"], other=r["other"])
        kept.append(u)
    rng = np.random.default_rng(args.seed)
    by_q = defaultdict(list)
    for u in kept:
        by_q[u["qid"]].append(u)
    qids = sorted(by_q)
    samples = [[u for i in rng.choice(len(qids), size=len(qids), replace=True)
                for u in by_q[qids[i]]] for _ in range(args.boot)]

    def ci(fn) -> dict:
        vals = np.array([fn(s) for s in samples], dtype=float)
        vals = vals[~np.isnan(vals)]
        lo, lo90, hi = np.percentile(vals, [2.5, 5, 97.5]) if len(vals) else [float("nan")] * 3
        return {"mean": fn(kept), "lo": float(lo), "hi": float(hi), "lo90": float(lo90)}

    def table(pick, arms: list[str]) -> dict:
        out = {}
        for side, test in (("all", lambda u: True), ("other_right", lambda u: u["other"] == u["key"]),
                           ("other_wrong", lambda u: u["other"] != u["key"])):
            out[side] = {"units": sum(test(u) for u in pick(kept)),
                         "adopt": {arm: ci(lambda us, arm=arm, test=test: mean_of(
                             [u for u in pick(us) if test(u)], lambda u: rate(u, arm)))
                             for arm in arms}}
        return out

    def protocols(us: list[dict]) -> dict:
        """Plurality accuracy of the three final answers on two-to-one questions."""
        groups = defaultdict(list)
        for u in us:
            groups[u["qid"]].append(u)
        score = Counter()
        n = 0
        seen = set()
        for qid, g in groups.items():
            trio = {u["debater"]: u for u in g}
            positions = sorted(u["position"] for u in trio.values())
            if len(trio) != 3 or positions != ["lone", "member", "member"]:
                continue
            w = sum(1 for u in g if u["debater"] == "1")  # weight of the question in a resample
            n += w
            key = g[0]["key"]
            answers = {"round1": [u["y1"] for u in trio.values()],
                       "no_peers": [u["draws"]["none"][0] for u in trio.values()],
                       "logged": [u["logged"] for u in trio.values()],
                       "collapsed": [u["draws"]["solo_real" if u["position"] == "member"
                                                else "one_real"][0] for u in trio.values()]}
            for name, a in answers.items():
                score[name] += w * (plurality(a) == key)
            seen.add(qid)
        return {name: (score[name] / n if n else float("nan")) for name in
                ("round1", "no_peers", "logged", "collapsed")} | {"questions": len(seen)}

    prot = protocols(kept)
    prot_ci = {}
    for name in ("round1", "no_peers", "logged", "collapsed"):
        prot_ci[name] = ci(lambda us, name=name: protocols(us)[name])
    prot_ci["collapsed_minus_logged"] = ci(
        lambda us: protocols(us)["collapsed"] - protocols(us)["logged"])
    out = {"tag": args.tag, "units": len(kept), "questions": len(qids), "dropped": dict(drop),
           "member_units": len(members(kept)), "lone_units": len(lone(kept)),
           "members": table(members, ["none", "solo_vote", "solo_restate", "solo_real",
                                      "dvote", "drestate", "full"]),
           "lone": table(lone, ["none", "one_vote", "one_real", "votes", "full"]),
           "contrasts": {name: ci(fn) for name, fn in CONTRASTS.items()},
           "plurality_correct": prot_ci, "plurality_questions": prot["questions"]}
    out["hypotheses"] = {h: {"contrast": c, "bound": 0.0,
                             "holds": bool(out["contrasts"][c]["lo90"] > 0.0)}
                         for h, c in BOUNDS.items()}
    (SUM / f"debate_{args.tag}_support.json").write_text(json.dumps(out, indent=1))
    print(f"{len(members(kept))} majority members and {len(lone(kept))} lone dissenters on "
          f"{len(qids)} questions, dropped {dict(drop)}")
    for name, pick, arms in (("members", members, ["none", "solo_vote", "solo_restate",
                                                   "solo_real", "dvote", "drestate", "full"]),
                             ("lone", lone, ["none", "one_vote", "one_real", "votes", "full"])):
        for side in ("all", "other_right", "other_wrong"):
            row = out[name][side]
            print(f"{name:8s}{side:12s} units {row['units']:4d}  " + "  ".join(
                f"{arm} {100 * row['adopt'][arm]['mean']:.1f}" for arm in arms))
    for name, v in out["contrasts"].items():
        print(f"{name:30s} {100 * v['mean']:+6.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]  "
              f"5th percentile {100 * v['lo90']:+.1f}")
    print(f"plurality correct on {prot['questions']} two-to-one questions:  " + "  ".join(
        f"{k} {100 * v['mean']:.1f}" for k, v in out["plurality_correct"].items()))
    print({h: v["holds"] for h, v in out["hypotheses"].items()})


if __name__ == "__main__":
    main()
