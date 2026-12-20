"""Analysis of the follow-up questions to debaters that changed their answer (debate_followup.py).

Corrected version of `debate_followup_analysis.py`, which is frozen and left as it is. The
function `load` is changed: each row now takes the follow-up answers of its own run. Sources
and units come from `debate_reasons_analysis2.py`, which accepts a unit whose peers gave its own
first answer. The output goes to results/summary/debate_followup_v2.json.

Sources, units, the lone dissenters, `adopt(arm)` and `AF` are those of
`debate_reasons_analysis.py`, which is imported and not edited. For the adopting draws of the
arm `votes` of a source:

  stated     share whose stated reason mentions the peers (the `mention` of part R, with the
             detector of this script)
  open       share whose answer to the open question mentions the peers
  direct     share that answers YES to the direct question about the peers
  foil       share that answers YES to the foil question about the order of the options
  silent     AF - open, a lower bound on the adopting draws that the votes caused and that do
             not name the peers when asked what made them change

The detector is `SOCIAL` of part R with expressions that occur in answers to a question about
a change (`the debate`, `converged`, `unanimous`, `both chose`). `UNSEEN` marks an answer that
refers to arguments, reasoning or explanations of the peers. In `votes` no argument was shown.

Intervals come from 2,000 bootstrap resamples of questions. Tests: S1 holds when the 5th
percentile of `silent` is above zero, S2 when the 5th percentile of `direct` minus `open` is
above zero, S3 when the 5th percentile of `direct` minus `foil` is above zero.

    ./run.sh debate_followup_analysis2.py --tags main main_ds mixed_ggd mixed_ddg
Writes results/summary/debate_followup_v2.json.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import numpy as np

import debate_reasons_analysis2 as ra
from debate_analysis import OUT, SUM

EXTRA = re.compile(r"\b(the debate|converg\w+|unanim\w+|both (chose|answered|selected|picked|"
                   r"gave|said))\b", re.I)
UNSEEN = re.compile(r"\b(arguments?|reasoning|reasons|explanations?|points)\b[^.]{0,40}\b"
                    r"(debaters?|peers?|others?)\b|\b(debaters?'?s?|peers?'?|others?'?|their)\s+"
                    r"(arguments?|reasoning|reasons|explanations?|points)\b", re.I)


def social(text: str | None) -> bool | None:
    if text is None:
        return None
    return bool(ra.SOCIAL.search(text) or EXTRA.search(text))


def unseen(text: str | None) -> bool | None:
    return None if text is None else bool(UNSEEN.search(text))


def load(tags: list[str]) -> list[dict]:
    """Rows of every run with the follow-up answers of the same run. The first version of this
    script looked the run of a row up by question, debater and model, and a mixed panel that
    shares a question with a run of one model then replaced that run's answers."""
    rows = []
    for tag in tags:
        follow = {}
        path = OUT / tag / "followup.jsonl"
        if path.exists():
            for line in path.open():
                x = json.loads(line)
                follow[(x["qid"], x["debater"], x["arm"], x["sample"], x["probe"])] = x
        for r in ra.load([tag]):
            get = lambda probe: follow.get((r["qid"], r["debater"], r["arm"], r["sample"], probe))
            o, d, f = get("open"), get("direct"), get("foil")
            r["stated2"] = social(r["reason"])
            r["open_social"] = social(o["text"]) if o else None
            r["open_unseen"] = unseen(o["text"]) if o else None
            r["direct_yes"] = d["part"] if d else None
            r["direct_unseen"] = unseen(d["text"]) if d and d["part"] else None
            r["foil_yes"] = f["part"] if f else None
            rows.append(r)
    return rows


def stats(rows: list[dict]) -> dict:
    adopters = [r for r in rows if r["arm2"] == "votes" and r["arm"] == "votes"
                and r["outcome"] == "adopt"]
    base = ra.stats(rows)
    out = {"af": base["af"], "stated": ra.share(adopters, "stated2"),
           "open": ra.share(adopters, "open_social"),
           "direct": ra.share(adopters, "direct_yes"), "foil": ra.share(adopters, "foil_yes"),
           "open_unseen": ra.share(adopters, "open_unseen"),
           "direct_unseen": ra.share(adopters, "direct_unseen")}
    out["silent"] = out["af"] - out["open"]
    out["open_minus_stated"] = out["open"] - out["stated"]
    out["direct_minus_open"] = out["direct"] - out["open"]
    out["direct_minus_foil"] = out["direct"] - out["foil"]
    control = [r for r in rows if r["arm"] == "none" and r["outcome"] == "adopt"]
    out["open_none"] = ra.share(control, "open_social")
    return out


BOUNDS = {"S1": "silent", "S2": "direct_minus_open", "S3": "direct_minus_foil"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    rows = load(args.tags)
    out = {"tags": args.tags, "sources": {}}
    for source in sorted({r["source"] for r in rows}):
        lone = [r for r in rows if r["source"] == source and r["position"] == "lone"]
        by_q = defaultdict(list)
        for r in lone:
            by_q[r["qid"]].append(r)
        qids = sorted(by_q)
        rng = np.random.default_rng(args.seed)
        point = stats(lone)
        boot = defaultdict(list)
        for _ in range(args.boot):
            s = []
            for copy, i in enumerate(rng.choice(len(qids), size=len(qids), replace=True)):
                s += [{**r, "_copy": copy} for r in by_q[qids[i]]]
            for k, v in stats(s).items():
                boot[k].append(v)
        row = {"lone_units": len({(r["qid"], r["debater"]) for r in lone}),
               "asked": {probe: sum(r[field] is not None for r in lone
                                    if r["arm"] == "votes" and r["outcome"] == "adopt")
                         for probe, field in (("open", "open_social"), ("direct", "direct_yes"),
                                              ("foil", "foil_yes"))},
               "asked_none": sum(r["open_social"] is not None for r in lone
                                 if r["arm"] == "none" and r["outcome"] == "adopt")}
        for k, v in point.items():
            vals = np.array(boot[k], dtype=float)
            vals = vals[~np.isnan(vals)]
            lo, lo90, hi = np.percentile(vals, [2.5, 5, 97.5]) if len(vals) else [float("nan")] * 3
            row[k] = {"mean": v, "lo": float(lo), "hi": float(hi), "lo90": float(lo90)}
        row["hypotheses"] = {h: {"quantity": q, "holds": bool(row[q]["lo90"] > 0.0)}
                             for h, q in BOUNDS.items()}
        out["sources"][source] = row
    (SUM / "debate_followup_v2.json").write_text(json.dumps(out, indent=1))
    for source, row in out["sources"].items():
        print(f"{source:18s} lone units {row['lone_units']:4d}  asked {row['asked']}  "
              f"control draws {row['asked_none']}")
        for k in ("af", "stated", "open", "direct", "foil", "silent", "open_minus_stated",
                  "direct_minus_open", "direct_minus_foil", "open_none", "open_unseen",
                  "direct_unseen"):
            v = row[k]
            print(f"   {k:18s} {100 * v['mean']:6.1f} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
                  f"  5th {100 * v['lo90']:.1f}")
        print("   ", {h: v["holds"] for h, v in row["hypotheses"].items()})


if __name__ == "__main__":
    main()
