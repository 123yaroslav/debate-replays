"""Exploratory tables for the mixed panels (debate_mixed.py). Nothing here was registered.

Written after the registered analysis of part D (`debate_mixed_analysis.py`) had been read.
The units, positions and bootstrap are those of that script, which is imported and not edited.

Two tables.

Adoption by who is right. A unit of the position `lone_cross` or `member_cross` is put in one
of three groups by the answer key: the other side's first answer is right (`other_right`), the
debater's own first answer is right (`own_right`), or neither is (`neither`). For each model,
position and group the script gives adoption in the four arms and the effects of the peers
(`full` minus `none`), of the bare votes (`votes` minus `none`) and of the content (`full`
minus `placebo`).

Panel accuracy. For each panel type and every question with three kept debaters, the plurality
of the three answers is compared with the key, for the first answers, for the first replay
with no peers and for the logged final answers. The script also gives the share of questions
on which the pair, and on which Debater 3, is right in round 1.

Intervals are 95% percentile intervals from 2,000 bootstrap resamples of questions.

    ./run.sh debate_mixed_explore.py --tags mixed_ggd mixed_ddg --out mixed
Writes results/summary/debate_<out>_mixed_explore.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

import debate_mixed_analysis as ma
from debate_analysis import SUM, _eff

GROUPS = ["other_right", "own_right", "neither"]
EFFECTS = {"peers": ("full", "none"), "votes": ("votes", "none"), "content": ("full", "placebo")}


def group(u: dict) -> str:
    other = next(p for p in u["peers"] if p != u["y1"])
    if other == u["key"]:
        return "other_right"
    return "own_right" if u["y1"] == u["key"] else "neither"


def plurality(answers: list[str]) -> str | None:
    top = Counter(answers).most_common(2)
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None


def panel(us: list[dict], tag: str) -> dict:
    """Plurality accuracy on the questions of one panel type with three kept debaters."""
    by_q = defaultdict(list)
    for u in us:
        if u["tag"] == tag:
            by_q[u["qid"]].append(u)
    score, n = Counter(), 0
    for g in by_q.values():
        trio = {u["debater"]: u for u in g}
        if len(trio) != 3:
            continue
        w = len(g) // 3  # a question drawn twice in a resample counts twice
        n += w
        key = g[0]["key"]
        score["round1"] += w * (plurality([u["y1"] for u in trio.values()]) == key)
        score["no_peers"] += w * (plurality([u["draws"]["none"][0] for u in trio.values()]) == key)
        score["logged"] += w * (plurality([u["logged"] for u in trio.values()]) == key)
        score["pair_right"] += w * (trio["1"]["y1"] == key)
        score["third_right"] += w * (trio["3"]["y1"] == key)
    out = {k: (score[k] / n if n else float("nan"))
           for k in ("round1", "no_peers", "logged", "pair_right", "third_right")}
    out["logged_minus_round1"] = out["logged"] - out["round1"]
    out["logged_minus_no_peers"] = out["logged"] - out["no_peers"]
    return out | {"questions": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    units, _ = ma.load(args.tags)
    for u in units:
        u["group"] = group(u) if u["position"] != "other" else "other"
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

    def cell(us: list[dict], m: str, p: str, g: str) -> list[dict]:
        return [u for u in ma.pick(us, m, p) if u["group"] == g]

    out = {"tags": args.tags, "registered": False, "models": {}, "panels": {}}
    for m in sorted({u["model"] for u in units}):
        out["models"][m] = {}
        for p in ("lone_cross", "member_cross"):
            out["models"][m][p] = {}
            for g in GROUPS:
                n = len(cell(units, m, p, g))
                row = {"units": n}
                if n:
                    row["adopt"] = {arm: ci(lambda us, arm=arm: ma.adopt(cell(us, m, p, g), arm))
                                    for arm in ma.ARMS}
                    row["effects"] = {name: ci(lambda us, a=a, b=b: _eff(cell(us, m, p, g), a, b))
                                      for name, (a, b) in EFFECTS.items()}
                out["models"][m][p][g] = row
    for tag in args.tags:
        point = panel(units, tag)
        out["panels"][tag] = {"questions": point["questions"]} | {
            k: ci(lambda us, k=k: panel(us, tag)[k]) for k in point if k != "questions"}
    (SUM / f"debate_{args.out}_mixed_explore.json").write_text(json.dumps(out, indent=1))
    for m, positions in out["models"].items():
        for p, groups in positions.items():
            for g, row in groups.items():
                if not row["units"]:
                    continue
                print(f"{m:9s}{p:13s}{g:12s} units {row['units']:4d}  " + "  ".join(
                    f"{arm} {100 * row['adopt'][arm]['mean']:5.1f}" for arm in ma.ARMS) + "   "
                    + "  ".join(f"{k} {100 * v['mean']:+5.1f} [{100 * v['lo']:+.1f}, "
                                f"{100 * v['hi']:+.1f}]" for k, v in row["effects"].items()))
    for tag, row in out["panels"].items():
        print(f"{tag}  questions {row['questions']}  " + "  ".join(
            f"{k} {100 * v['mean']:.1f}" for k, v in row.items() if k != "questions"))
        d = row["logged_minus_round1"]
        print(f"   logged minus round 1 {100 * d['mean']:+.1f} [{100 * d['lo']:+.1f}, "
              f"{100 * d['hi']:+.1f}]")


if __name__ == "__main__":
    main()
