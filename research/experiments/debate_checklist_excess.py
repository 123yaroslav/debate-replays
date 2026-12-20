#!/usr/bin/env python3
"""Estimate the exploratory Z1 checklist excess offline, conditional on the W screen.

Writes results/summary/debate_checklist_excess.json or prints JSON with --stdout.

A decision is chosen uniformly, then a valid draw within its arm. Conditioning
this distribution on adoption under votes gives the peer endorsement rate.
The excess is the positive part of that rate minus the upper bound on necessity.
The interval uses the paired excess in each question bootstrap sample.
All estimates and endpoints are proportions.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAGS = ("main_ds", "main_qw", "main_glmf", "main_glm", "main_q35")
BOOT, SEED = 10_000, 20261215


def read_draws(path, arms):
    """Group the eight attempts per arm, including any unparsed answers."""
    groups = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row["arm"] in arms:
                groups[row["qid"], row["debater"]][row["arm"]].append(row)
    for key, group in groups.items():
        for arm in arms:
            if sorted(r["draw"] for r in group[arm]) != list(range(8)):
                raise ValueError(f"Unexpected draws for {path}, {key}, {arm}")
    return groups


def decisions(folder):
    earlier = read_draws(folder / "source_draws.jsonl", ("none",))
    checklist = read_draws(folder / "field_draws.jsonl", ("none", "votes"))
    expected = json.loads((folder / "source_draws_meta.json").read_text())["units"]
    if len(earlier) != expected or earlier.keys() != checklist.keys():
        raise ValueError(f"Decision sets differ in {folder}")

    info = Counter(screened=0, units=0, adopting_votes=0, missing_checklists=0)
    by_question = defaultdict(list)
    for key in sorted(earlier):
        w = earlier[key]["none"]
        z = checklist[key]
        target = w[0]["peers"][0]
        if any(
            r["peers"] != [target, target] or r["y1"] != w[0]["y1"] or r["y1"] == target
            for r in w + z["none"] + z["votes"]
        ):
            raise ValueError(f"Inconsistent lone dissenter in {folder}, {key}")
        if sum(r["answer"] == target for r in w) < 4:
            continue
        info["screened"] += 1
        none = [r for r in z["none"] if r["answer"] is not None]
        votes = [r for r in z["votes"] if r["answer"] is not None]
        if min(len(none), len(votes)) < 6:
            continue
        adopting = [r for r in votes if r["answer"] == target]
        info["units"] += 1
        info["adopting_votes"] += len(adopting)
        info["missing_checklists"] += sum(r["causes"] is None for r in adopting)
        # A missing checklist cannot count as a recorded endorsement.
        endorsed = sum("peers" in (r["causes"] or []) for r in adopting)
        by_question[key[0]].append(
            (
                sum(r["answer"] == target for r in none) / len(none),
                len(adopting) / len(votes),
                endorsed / len(votes),
            )
        )
    if not by_question:
        raise ValueError(f"No eligible decisions in {folder}")
    info["questions"] = len(by_question)
    # Keep the number of decisions so a repeated question carries its full weight.
    totals = np.array(
        [(*np.sum(rows, axis=0), len(rows)) for rows in by_question.values()]
    )
    return totals, dict(info)


def estimates(totals):
    none, votes, joint, n = totals.T
    if np.any(votes == 0):
        raise ValueError("No adoptions under votes in a sample")
    p0, pv = none / n, votes / n
    field = joint / votes
    upper = np.minimum(1.0, (1.0 - p0) / pv)
    return {
        "adopt_none": p0,
        "adopt_votes": pv,
        "field_peers": field,
        "needed_max": upper,
        "excess": np.maximum(0.0, field - upper),
    }


def analyze(folder):
    totals, result = decisions(folder)
    point = estimates(totals.sum(axis=0))
    n = len(totals)
    idx = np.random.default_rng(SEED).choice(n, size=(BOOT, n), replace=True)
    samples = estimates(totals[idx].sum(axis=1))
    for key, value in point.items():
        lo, hi = np.percentile(samples[key], [2.5, 97.5])
        result[key] = {"mean": float(value), "lo": float(lo), "hi": float(hi)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="path to the release")
    parser.add_argument(
        "--stdout", action="store_true", help="print JSON without writing a file"
    )
    args = parser.parse_args()
    results = args.root / "results"
    summary = {tag: analyze(results / "debate" / tag) for tag in TAGS}
    published = json.loads((results / "summary/debate_field_explore.json").read_text())
    for tag, value in summary.items():
        for key in ("units", "adopting_votes"):
            if value[key] != published[tag][key]:
                raise ValueError(f"Unexpected {key} count for {tag}")
        for k in ("adopt_none", "adopt_votes", "field_peers", "needed_max"):
            np.testing.assert_allclose(
                value[k]["mean"], published[tag][k]["mean"], atol=1e-10, rtol=0
            )
    data = json.dumps(summary, indent=2, allow_nan=False)
    if args.stdout:
        print(data)
    else:
        output = ROOT / "results/summary/debate_checklist_excess.json"
        output.write_text(data + "\n", encoding="utf-8")
        print(f"Wrote {output.name} for {len(summary)} runs")


if __name__ == "__main__":
    main()
