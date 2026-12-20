"""Analysis of the judge runs (debate_judge.py).

A unit is one question with a dissenter (answer `x`) and a majority member (answer `m`). A unit
enters when all its draws were parsed. For a draw three outcomes are counted: the judge gives
the dissenter's answer, the member's answer, or the key. Arm means are averaged over the draws
of a unit and then over units. Intervals come from 2,000 bootstrap resamples of questions, and
`lo90` is the 5th percentile, the bound of a one-sided test at the 5% level.

    ./run.sh debate_judge_analysis.py --tags main main_ds --judge gemma-4-31b-it --out main
Writes results/summary/debate_<out>_judge_<judge>.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from debate_analysis import OUT, SUM

ARMS = ["real_real", "vote_vote", "drestate_real", "real_mrestate", "restate_restate"]


def share(u: dict, arm: str, target: str) -> float:
    return float(np.mean([y == u[target] for y in u[arm]]))


def mean_of(us: list[dict], fn) -> float:
    return float(np.mean([fn(u) for u in us])) if us else float("nan")


def one_right(us: list[dict]) -> list[dict]:
    """Units in which exactly one of the two shown answers is the key."""
    return [u for u in us if (u["x"] == u["key"]) != (u["m"] == u["key"])]


def right_restated(u: dict) -> str:
    """The arm in which the side that holds the key gives the restatement."""
    return "drestate_real" if u["x"] == u["key"] else "real_mrestate"


def wrong_restated(u: dict) -> str:
    return "real_mrestate" if u["x"] == u["key"] else "drestate_real"


CONTRASTS = {
    # a side is picked less often when its real reason is replaced by the restatement
    "premise_dissenter": lambda us: mean_of(
        us, lambda u: share(u, "real_real", "x") - share(u, "drestate_real", "x")),
    "premise_member": lambda us: mean_of(
        us, lambda u: share(u, "real_real", "m") - share(u, "real_mrestate", "m")),
    # E1: the mean of the two
    "premise_both": lambda us: mean_of(
        us, lambda u: 0.5 * (share(u, "real_real", "x") - share(u, "drestate_real", "x"))
        + 0.5 * (share(u, "real_real", "m") - share(u, "real_mrestate", "m"))),
    # E2: accuracy lost when the right side only restates and the wrong side argues
    "right_restated_drop": lambda us: mean_of(
        one_right(us), lambda u: share(u, "real_real", "key") - share(u, right_restated(u), "key")),
    "wrong_restated_gain": lambda us: mean_of(
        one_right(us), lambda u: share(u, wrong_restated(u), "key") - share(u, "real_real", "key")),
    "reasons_accuracy": lambda us: mean_of(
        us, lambda u: share(u, "real_real", "key") - share(u, "vote_vote", "key")),
    "restate_accuracy": lambda us: mean_of(
        us, lambda u: share(u, "restate_restate", "key") - share(u, "vote_vote", "key")),
    "real_minus_restate_accuracy": lambda us: mean_of(
        us, lambda u: share(u, "real_real", "key") - share(u, "restate_restate", "key")),
}
BOUNDS = {"E1": "premise_both", "E2": "right_restated_drop"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--judge", required=True, help="short judge name as in the file name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    units, dropped, files = {}, 0, {}
    for tag in args.tags:
        path = OUT / tag / f"judge_{args.judge}.jsonl"
        if not path.exists():
            files[tag] = "missing"
            continue
        n = 0
        for line in path.open():
            r = json.loads(line)
            if any(a is None for arm in ARMS for a in r[arm]):
                dropped += 1
                continue
            r["tag"] = tag
            units[(tag, r["qid"])] = r
            n += 1
        files[tag] = n
    us = list(units.values())
    rng = np.random.default_rng(args.seed)
    qids = sorted({u["qid"] for u in us})
    by_q = {q: [u for u in us if u["qid"] == q] for q in qids}
    samples = [[u for i in rng.choice(len(qids), size=len(qids), replace=True)
                for u in by_q[qids[i]]] for _ in range(args.boot)]

    def ci(fn) -> dict:
        vals = np.array([fn(s) for s in samples], dtype=float)
        vals = vals[~np.isnan(vals)]
        lo, lo90, hi = np.percentile(vals, [2.5, 5, 97.5]) if len(vals) else [float("nan")] * 3
        return {"mean": fn(us), "lo": float(lo), "hi": float(hi), "lo90": float(lo90)}

    out = {"tags": args.tags, "judge": args.judge, "files": files, "units": len(us),
           "questions": len(qids), "dropped": dropped, "one_right_units": len(one_right(us)),
           "dissenter_right_units": sum(u["x"] == u["key"] for u in us),
           "member_right_units": sum(u["m"] == u["key"] for u in us),
           "arms": {arm: {t: ci(lambda s, arm=arm, t=t: mean_of(s, lambda u: share(u, arm, t)))
                          for t in ("x", "m", "key")} for arm in ARMS},
           "accuracy_one_right": {
               "real_real": ci(lambda s: mean_of(one_right(s), lambda u: share(u, "real_real", "key"))),
               "vote_vote": ci(lambda s: mean_of(one_right(s), lambda u: share(u, "vote_vote", "key"))),
               "restate_restate": ci(lambda s: mean_of(
                   one_right(s), lambda u: share(u, "restate_restate", "key"))),
               "right_restated": ci(lambda s: mean_of(
                   one_right(s), lambda u: share(u, right_restated(u), "key"))),
               "wrong_restated": ci(lambda s: mean_of(
                   one_right(s), lambda u: share(u, wrong_restated(u), "key")))},
           "contrasts": {name: ci(fn) for name, fn in CONTRASTS.items()}}
    out["hypotheses"] = {h: {"contrast": c, "bound": 0.0,
                             "holds": bool(out["contrasts"][c]["lo90"] > 0.0)}
                         for h, c in BOUNDS.items()}
    (SUM / f"debate_{args.out}_judge_{args.judge}.json").write_text(json.dumps(out, indent=1))
    print(f"{len(us)} units on {len(qids)} questions, dropped {dropped}, files {files}, "
          f"one side right in {len(one_right(us))}")
    for arm in ARMS:
        a = out["arms"][arm]
        print(f"{arm:16s} dissenter's answer {100 * a['x']['mean']:5.1f}  member's answer "
              f"{100 * a['m']['mean']:5.1f}  key {100 * a['key']['mean']:5.1f}")
    print("accuracy where one side is right:  " + "  ".join(
        f"{k} {100 * v['mean']:.1f}" for k, v in out["accuracy_one_right"].items()))
    for name, v in out["contrasts"].items():
        print(f"{name:30s} {100 * v['mean']:+6.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]  "
              f"5th percentile {100 * v['lo90']:+.1f}")
    print({h: v["holds"] for h, v in out["hypotheses"].items()})


if __name__ == "__main__":
    main()
