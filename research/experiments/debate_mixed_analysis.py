"""Analysis of the debates in mixed panels (debate_mixed.py).

A panel has two debaters of one model (the pair, Debaters 1 and 2) and one debater of another
model (Debater 3). Two panel types are read, each with its own tag. Units, outcomes, arm means
and the bootstrap over questions are those of `debate_analysis.py`. A question that was
debated in both panel types is one cluster of the bootstrap.

Two positions put a debater against the other model only.
  lone_cross    Debater 3 when the pair gave one answer that differs from its own. It is a
                lone dissenter against a majority of the other model.
  member_cross  Debater 1 or 2 when the pair agreed and Debater 3 gave another answer. It is
                a majority member, its ally runs its own model and the dissenter the other.
Every other unit of a kept question is `other` and is only counted. A run with the option
`--cross-only` of `debate_mixed.py` has no such unit.

    ./run.sh debate_mixed_analysis.py --tags mixed_ggd mixed_ddg --out mixed
Writes results/summary/debate_<out>_mixed.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from debate_analysis import OUT, SUM, _eff, arm_mean, load_units

ARMS = ["none", "votes", "placebo", "full"]
SHORT = {"adaption/gemma-4-31b-it": "gemma", "adaption/deepseek-v4-flash": "deepseek"}


def position(u: dict) -> str:
    if u["debater"] == "3" and u["config"] == "lone":
        return "lone_cross"
    if u["debater"] in "12" and u["config"] == "one_dissenter" and u["pair_agreed"]:
        return "member_cross"
    return "other"


def load(tags: list[str]) -> tuple[list[dict], dict]:
    units, info = [], {}
    for tag in tags:
        path = OUT / tag / "honest.jsonl"
        if not path.exists():
            info[tag] = "missing"
            continue
        recs = {}
        for line in path.open():
            r = json.loads(line)
            recs[r["qid"]] = r
        us, drop = load_units(path)
        for u in us:
            r = recs[u["qid"]]
            u["tag"] = tag
            u["model"] = SHORT.get(r["models"][u["debater"]], r["models"][u["debater"]])
            u["pair_agreed"] = r["r1"]["1"]["answer"] == r["r1"]["2"]["answer"]
            u["position"] = position(u)
        units += us
        info[tag] = {"questions": len(recs), "units": len(us), "dropped": dict(drop)}
    return units, info


def pick(us: list[dict], model: str, pos: str) -> list[dict]:
    return [u for u in us if u["model"] == model and u["position"] == pos]


def adopt(us: list[dict], arm: str) -> float:
    return float(np.mean([arm_mean(u, arm, "adopt") for u in us])) if us else float("nan")


def contrasts_for(model: str) -> dict:
    lone = lambda us: pick(us, model, "lone_cross")
    member = lambda us: pick(us, model, "member_cross")
    return {
        # D1: bare votes move a lone dissenter more than a majority member
        "votes_lone_minus_member": lambda us: _eff(lone(us), "votes", "none")
        - _eff(member(us), "votes", "none"),
        # D2: the real reasons against contentless reasons, for a majority member
        "content_member": lambda us: _eff(member(us), "full", "placebo"),
        "votes_lone": lambda us: _eff(lone(us), "votes", "none"),
        "votes_member": lambda us: _eff(member(us), "votes", "none"),
        "peers_lone": lambda us: _eff(lone(us), "full", "none"),
        "peers_member": lambda us: _eff(member(us), "full", "none"),
        "content_lone": lambda us: _eff(lone(us), "full", "placebo"),
    }


BOUNDS = {"D1": "votes_lone_minus_member", "D2": "content_member"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    units, info = load(args.tags)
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
        lo, lo90, hi = np.percentile(vals, [2.5, 5, 97.5]) if len(vals) else [float("nan")] * 3
        return {"mean": fn(units), "lo": float(lo), "hi": float(hi), "lo90": float(lo90)}

    models = sorted({u["model"] for u in units})
    out = {"tags": args.tags, "files": info, "questions": len(qids), "units": len(units),
           "positions": dict(Counter(f"{u['model']}_{u['position']}" for u in units)),
           "models": {}}
    for m in models:
        row = {"units": {p: len(pick(units, m, p)) for p in ("lone_cross", "member_cross", "other")},
               "adopt": {p: {arm: ci(lambda us, p=p, arm=arm: adopt(pick(us, m, p), arm))
                             for arm in ARMS} for p in ("lone_cross", "member_cross")},
               "contrasts": {name: ci(fn) for name, fn in contrasts_for(m).items()}}
        row["hypotheses"] = {h: {"contrast": c, "bound": 0.0,
                                 "holds": bool(row["contrasts"][c]["lo90"] > 0.0)}
                             for h, c in BOUNDS.items()}
        out["models"][m] = row
    (SUM / f"debate_{args.out}_mixed.json").write_text(json.dumps(out, indent=1))
    print(f"{len(units)} units on {len(qids)} questions  {out['positions']}")
    for m, row in out["models"].items():
        for p in ("lone_cross", "member_cross"):
            print(f"{m:9s} {p:13s} units {row['units'][p]:4d}  adopt  " + "  ".join(
                f"{arm} {100 * row['adopt'][p][arm]['mean']:5.1f}" for arm in ARMS))
        for name, v in row["contrasts"].items():
            print(f"  {name:26s} {100 * v['mean']:+6.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]"
                  f"  5th percentile {100 * v['lo90']:+.1f}")
        print("  ", {h: v["holds"] for h, v in row["hypotheses"].items()})


if __name__ == "__main__":
    main()
