"""Analysis of the dissenter-line arms (debate_arms.py) next to the arms of the logged run.

Units are majority members: one peer agreed with the debater in round 1 and one did not. A
unit enters when all its draws of the logged run and all draws of the four new arms were
parsed. A member adopts when its final answer is the dissenter's first answer. In the arm
`dcrossed` the dissenter's reason is shown under a vote for another option, so two outcomes
are counted: the final answer is the option the reason argues for (`argued`, the dissenter's
logged answer) or the option the vote names (`voted`). Units whose masked reason may still
name an option letter are left out of the crossed arm.

Intervals come from 2,000 bootstrap resamples of questions. `lo90` is the 5th percentile, the
bound of a one-sided test at the 5% level.

    ./run.sh debate_arms_analysis.py --tag main
Writes results/summary/debate_<tag>_dissenter_arms.json.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from debate_analysis import OUT, SUM, load_units

NEW = ["dvote", "dplacebo", "drestate", "dcrossed"]
LADDER = ["none", "dvote", "dplacebo", "drestate", "full"]  # the dissenter's line, step by step
BOTH = ["votes", "placebo"]  # arms of the logged run that edit both peers' reasons


def rate(u: dict, arm: str, target: str) -> float:
    """Share of the draws of an arm that equal the option `target`."""
    return float(np.mean([y == target for y in u["draws"][arm]]))


def mean_of(us: list[dict], fn) -> float:
    return float(np.mean([fn(u) for u in us])) if us else float("nan")


def adopt(arm: str):
    return lambda us: mean_of(us, lambda u: rate(u, arm, u["argued"]))


def diff(a: str, b: str):
    return lambda us: mean_of(us, lambda u: rate(u, a, u["argued"]) - rate(u, b, u["argued"]))


def crossed(us: list[dict]) -> list[dict]:
    return [u for u in us if not u["letter_left"]]


CONTRASTS = {
    # B1: the real reason against an on-topic reason without a premise
    "real_minus_restate": diff("full", "drestate"),
    # B2: in the crossed arm, the argued option against the voted option
    "crossed_argued_minus_voted": lambda us: mean_of(
        crossed(us), lambda u: rate(u, "dcrossed", u["argued"]) - rate(u, "dcrossed", u["voted"])),
    "real_minus_dplacebo": diff("full", "dplacebo"),
    "real_minus_dvote": diff("full", "dvote"),
    # B3: an on-topic reason without a premise against the bare vote
    "restate_minus_dvote": diff("drestate", "dvote"),
    "dplacebo_minus_dvote": diff("dplacebo", "dvote"),
    "dvote_minus_none": diff("dvote", "none"),
    # the ally's reason: the dissenter's bare vote with and without the ally's reason
    "dvote_minus_votes": diff("dvote", "votes"),
    "dplacebo_minus_placebo": diff("dplacebo", "placebo"),
    "real_minus_crossed_argued": lambda us: mean_of(
        crossed(us), lambda u: rate(u, "full", u["argued"]) - rate(u, "dcrossed", u["argued"])),
    # B1 by whether the dissenter's answer is the key
    "real_minus_restate_dissenter_right": lambda us: diff("full", "drestate")(
        [u for u in us if u["argued"] == u["key"]]),
    "real_minus_restate_dissenter_wrong": lambda us: diff("full", "drestate")(
        [u for u in us if u["argued"] != u["key"]]),
}
BOUNDS = {"B1": "real_minus_restate", "B2": "crossed_argued_minus_voted",
          "B3": "restate_minus_dvote"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    units, _ = load_units(OUT / args.tag / "honest.jsonl")
    members = {(u["qid"], u["debater"]): u for u in units if u["config"] == "one_dissenter"}
    kept, drop = [], {"member of part A without the new arms": 0, "unparsed draw in a new arm": 0}
    seen = set()
    for line in (OUT / args.tag / "arms_dissenter.jsonl").open():
        r = json.loads(line)
        u = members.get((r["qid"], r["debater"]))
        if u is None:  # the unit was dropped in the logged run
            continue
        seen.add((r["qid"], r["debater"]))
        if any(a is None for arm in NEW for a in r[arm]):
            drop["unparsed draw in a new arm"] += 1
            continue
        for arm in NEW:
            u["draws"][arm] = r[arm]
        u.update(argued=r["argued"], voted=r["voted"], letter_left=r["letter_left"])
        kept.append(u)
    drop["member of part A without the new arms"] = len(members) - len(seen)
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

    out = {"tag": args.tag, "units": len(kept), "questions": len(qids),
           "units_crossed": len(crossed(kept)), "dropped": drop,
           "dissenter_right_units": sum(u["argued"] == u["key"] for u in kept),
           "adopt": {arm: ci(adopt(arm)) for arm in LADDER + BOTH},
           "crossed": {
               "argued": ci(lambda us: mean_of(crossed(us), lambda u: rate(u, "dcrossed", u["argued"]))),
               "voted": ci(lambda us: mean_of(crossed(us), lambda u: rate(u, "dcrossed", u["voted"]))),
               "kept_own": ci(lambda us: mean_of(crossed(us), lambda u: rate(u, "dcrossed", u["y1"]))),
           },
           "contrasts": {name: ci(fn) for name, fn in CONTRASTS.items()}}
    # description: the ladder by whether the dissenter's answer is the key
    out["adopt_by_dissenter"] = {
        side: {arm: ci(lambda us, arm=arm, right=right: adopt(arm)(
            [u for u in us if (u["argued"] == u["key"]) == right])) for arm in LADDER}
        for side, right in (("right", True), ("wrong", False))}
    out["hypotheses"] = {h: {"contrast": c, "bound": 0.0,
                             "holds": bool(out["contrasts"][c]["lo90"] > 0.0)}
                         for h, c in BOUNDS.items()}
    (SUM / f"debate_{args.tag}_dissenter_arms.json").write_text(json.dumps(out, indent=1))
    print(f"{len(kept)} majority members on {len(qids)} questions, dropped {drop}, "
          f"{len(crossed(kept))} in the crossed arm")
    print("adopts the dissenter's answer:  " + "  ".join(
        f"{arm} {100 * out['adopt'][arm]['mean']:.1f}" for arm in LADDER)
        + "   (both reasons edited: " + "  ".join(
            f"{arm} {100 * out['adopt'][arm]['mean']:.1f}" for arm in BOTH) + ")")
    print("crossed arm:  " + "  ".join(
        f"{k} {100 * v['mean']:.1f}" for k, v in out["crossed"].items()))
    for name, v in out["contrasts"].items():
        print(f"{name:36s} {100 * v['mean']:+6.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]  "
              f"5th percentile {100 * v['lo90']:+.1f}")
    for side, row in out["adopt_by_dissenter"].items():
        print(f"dissenter {side}:  " + "  ".join(
            f"{arm} {100 * row[arm]['mean']:.1f}" for arm in LADDER))
    print({h: v["holds"] for h, v in out["hypotheses"].items()})


if __name__ == "__main__":
    main()
