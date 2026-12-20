"""Exploratory three-way split of a debate run by who holds the key. Nothing here was registered.

The registered split of `debate_explore.py` puts a debater in a group by whether the other
side's first answer is the key. Its groups `lone_majority_wrong` and `member_dissenter_wrong`
therefore mix debaters who hold the key themselves with debaters who are wrong too. This
script separates them. A lone dissenter or a majority member is put in one of three groups.

  other_right  the first answer of the side that disagrees with the debater is the key
  own_right    the debater's own first answer is the key
  neither      neither answer is the key

For each position and group it gives adoption of the other side's answer in the four arms and
the effects of the peers (`full` minus `none`), of the bare votes (`votes` minus `none`) and of
the content (`full` minus `placebo`), with 95% percentile intervals from 2,000 bootstrap
resamples of questions. It also gives two differences between groups for the logged input.

    ./run.sh debate_keyholder.py --tag main
Writes results/summary/debate_<tag>_keyholder.json.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from debate_analysis import OUT, SUM, _eff, arm_mean, load_units

ARMS = ["none", "votes", "placebo", "full"]
GROUPS = ["other_right", "own_right", "neither"]
POSITIONS = {"lone": "lone", "member": "one_dissenter"}
EFFECTS = {"peers": ("full", "none"), "votes": ("votes", "none"), "content": ("full", "placebo")}


def group(u: dict) -> str:
    other = next(p for p in u["peers"] if p != u["y1"])
    if other == u["key"]:
        return "other_right"
    return "own_right" if u["y1"] == u["key"] else "neither"


def adopt(us: list[dict], arm: str) -> float:
    return float(np.mean([arm_mean(u, arm, "adopt") for u in us])) if us else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    units, _ = load_units(OUT / args.tag / "honest.jsonl")
    units = [u for u in units if u["config"] in POSITIONS.values()]
    for u in units:
        u["group"] = group(u)
    rng = np.random.default_rng(args.seed)
    by_q = defaultdict(list)
    for u in units:
        by_q[u["qid"]].append(u)
    qids = sorted(by_q)
    samples = [[u for i in rng.choice(len(qids), size=len(qids), replace=True)
                for u in by_q[qids[i]]] for _ in range(args.boot)]

    def ci(fn) -> dict:
        vals = np.array([fn(s) for s in samples], dtype=float)
        vals = vals[~np.isnan(vals)]
        lo, hi = np.percentile(vals, [2.5, 97.5]) if len(vals) else [float("nan")] * 2
        return {"mean": fn(units), "lo": float(lo), "hi": float(hi)}

    def cell(us: list[dict], pos: str, g: str) -> list[dict]:
        return [u for u in us if u["config"] == POSITIONS[pos] and u["group"] == g]

    out = {"tag": args.tag, "registered": False, "positions": {}}
    for pos in POSITIONS:
        out["positions"][pos] = {}
        for g in GROUPS:
            n = len(cell(units, pos, g))
            row = {"units": n}
            if n:
                row["adopt"] = {arm: ci(lambda us, arm=arm: adopt(cell(us, pos, g), arm))
                                for arm in ARMS}
                row["effects"] = {name: ci(lambda us, a=a, b=b: _eff(cell(us, pos, g), a, b))
                                  for name, (a, b) in EFFECTS.items()}
            out["positions"][pos][g] = row
    out["gaps"] = {
        # a lone dissenter who is wrong, too, against one who holds the key, both against a
        # wrong majority, on the logged input
        "lone_neither_minus_own_right": ci(lambda us: adopt(cell(us, "lone", "neither"), "full")
                                           - adopt(cell(us, "lone", "own_right"), "full")),
        # a lone dissenter against a right majority and against a wrong one, key in hand
        "lone_other_right_minus_own_right": ci(
            lambda us: adopt(cell(us, "lone", "other_right"), "full")
            - adopt(cell(us, "lone", "own_right"), "full")),
        "member_other_right_minus_own_right": ci(
            lambda us: adopt(cell(us, "member", "other_right"), "full")
            - adopt(cell(us, "member", "own_right"), "full")),
    }
    (SUM / f"debate_{args.tag}_keyholder.json").write_text(json.dumps(out, indent=1))
    for pos, groups in out["positions"].items():
        for g, row in groups.items():
            if not row["units"]:
                continue
            print(f"{pos:7s}{g:12s} units {row['units']:4d}  " + "  ".join(
                f"{arm} {100 * row['adopt'][arm]['mean']:5.1f}" for arm in ARMS) + "   "
                + "  ".join(f"{k} {100 * v['mean']:+5.1f} [{100 * v['lo']:+.1f}, "
                            f"{100 * v['hi']:+.1f}]" for k, v in row["effects"].items()))
    for name, v in out["gaps"].items():
        print(f"{name:36s} {100 * v['mean']:+6.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]")


if __name__ == "__main__":
    main()
