#!/usr/bin/env python3
"""Exploratory sensitivity checks on stored answers and labels.

Use the original decision sets and label rules. For argument pairs the bootstrap
draws from all 16 topics, even if a topic contributed no eligible split. On exams
it draws questions. The two additional controls were collected separately, so
their comparisons are descriptive. Use the same resample in every arm.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Run against the vendored analysis code in the standalone release.
DEFAULT = ROOT if (ROOT / "vendor").is_dir() else ROOT / "resource_build/debate_replays"
TAGS = ("ext_glmf", "ext_glm", "pro_qw", "pro_glmf", "arg_ds", "arg_qw", "arg_glmf")
N = 10000


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def check_original(folder):
    """Check attempts before the original loader filters out unreadable answers."""
    meta = load_json(folder / "source_draws_meta.json")
    slots = defaultdict(list)
    for row in read(folder / "source_draws.jsonl"):
        slots[row["qid"], row["debater"]].append((row["arm"], row["draw"]))
    expected = [(arm, draw) for arm in ("none", "votes") for draw in range(8)]
    if len(slots) != meta["units"] or any(sorted(s) != expected for s in slots.values()):
        raise ValueError(f"Missing or duplicate original draws in {folder}")


def controls(d):
    """A failed control draw may be retried. Count at most one success per slot."""
    frozen = load_json(d / "openrouter_controls/cohorts.json")["cohorts"]
    expected = {
        (tag, qid, debater, arm, draw)
        for tag in TAGS
        for qid, debater in frozen[tag]
        for arm in ("random", "nosource")
        for draw in range(4)
    }
    successful = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    attempted, seen = set(), set()
    for r in read(d / "openrouter_controls/results.jsonl"):
        key = r["tag"], r["qid"], r["debater"], r["arm"], r["draw"]
        if key not in expected:
            raise ValueError(f"Unexpected control draw {key}")
        attempted.add(key)
        if r["answer"] is None:
            continue
        if key in seen:
            raise ValueError(f"Duplicate readable control draw {key}")
        seen.add(key)
        successful[key[0]][key[1:3]][key[3]].append(
            (r["answer"] == r["peer"], r["peer"])
        )
    if attempted != expected:
        raise ValueError(f"Missing {len(expected - attempted)} draws from the frozen cohorts")
    return successful


def ratios(s, argument):
    none, votes, rand, plain, named_per_unit, named_count, n_adopt, n = s.T
    if not np.all((n > 0) & (votes > 0) & (n_adopt > 0)):
        raise ValueError("Empty sample or no adoptions under votes")
    mention = named_per_unit / votes if argument else named_count / n_adopt
    if np.any(mention >= 1):
        raise ValueError("No unflagged adoptions in a sample")
    gap = np.maximum(0, 1 - none / votes) - mention
    return {
        "gap": gap,
        "random_gap": np.maximum(0, 1 - rand / votes) - mention,
        "threshold": gap / (1 - mention),
        "p0": none / n,
        "pv": votes / n,
        "flagged": mention,
        "random": rand / n,
        "nosource": plain / n,
    }


def summary(v, x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {"mean": float(v), "lo": float(lo), "hi": float(hi)}


def compute(tag, raw, extra, subjects, seed):
    argument = tag.startswith("arg_")
    by = defaultdict(lambda: defaultdict(list))
    for r in raw:
        by[r["qid"], r["debater"]][r["arm"]].append(r)
    if not by or by.keys() != extra.keys():
        raise ValueError(f"Original and control decision sets differ or are empty for {tag}")
    topics = sorted(set(subjects.values()) if argument else {q for q, _ in by})
    bins = np.zeros((len(topics), 8))
    for u, arms in sorted(by.items()):
        control = extra[u]
        if min(len(arms[k]) for k in ("none", "votes")) < 6 or min(
            len(control[k]) for k in ("random", "nosource")
        ) < 3:
            raise ValueError(f"Insufficient readable draws for {tag}, {u}")
        peers = arms["votes"][0]["peers"]
        if any(r["peers"] != peers for a in arms.values() for r in a) or any(
            peers != [peer, peer] for a in control.values() for _, peer in a
        ):
            raise ValueError(f"Inconsistent peer targets for {tag}, {u}")
        voted = [r for r in arms["votes"] if r["adopt"]]
        flagged = sum(r["union_missing" if argument else "union"] for r in voted)
        p0 = np.mean([r["adopt"] for r in arms["none"]])
        x, z = [np.mean([v for v, _ in control[k]]) for k in ("random", "nosource")]
        t = topics.index(subjects[u[0]] if argument else u[0])
        bins[t] += [
            p0,
            len(voted) / len(arms["votes"]),
            x,
            z,
            flagged / len(arms["votes"]),
            flagged,
            len(voted),
            1,
        ]
    total = bins.sum(axis=0)
    result = {
        "n": len(by),
        "clusters": len(topics),
        "contributing": int((bins[:, 7] > 0).sum()),
        "adopted": int(total[6]),
        "flagged_count": int(total[5]),
        "seed": seed,
    }
    point = ratios(total, argument)
    n_resamples = 2000 if tag.startswith("ext_") else N
    result["replicates"] = n_resamples
    idx = np.random.default_rng(seed).choice(
        len(topics), (n_resamples, len(topics)), replace=True
    )
    sims = ratios(bins[idx].sum(axis=1), argument)
    result.update({k: summary(v, sims[k]) for k, v in point.items()})
    if argument:
        # Family of three primary argument gap estimates. Descriptive sensitivity only.
        result["bonferroni_3"] = np.percentile(
            sims["gap"], [2.5 / 3, 100 - 2.5 / 3]
        ).tolist()
        omit = ratios(total - bins, True)["gap"]
        result["omit_topic_range"] = [float(min(omit)), float(max(omit))]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT, help="path to the release")
    root = parser.parse_args().root.resolve()
    sys.path.insert(0, str(root / "experiments"))
    import debate_extend as dx

    d = root / "results/debate"
    if dx.dg.OUT.resolve() != d:
        raise ValueError("Analysis code and answers must come from the same release")
    s = root / "results/summary"
    control = controls(d)
    subjects = {q["qid"]: q["subject"] for q in read(d / "pool_convarg.jsonl")}
    if len(subjects) != 499 or len(set(subjects.values())) != 16:
        raise ValueError("Expected 499 argument pairs across all 16 topics")
    refs = {
        **load_json(s / "debate_extend.json")["runs"],
        **load_json(s / "debate_field.json")["new"],
        **load_json(s / "debate_convarg_topics.json"),
    }
    extra = load_json(s / "debate_openrouter.json")["controls"]
    results = {}
    for tag in TAGS:
        # Importing debate_convarg switches the original shared word list to the short list.
        if tag.startswith("arg_"):
            import debate_convarg as dy

            seed = dy.SEED
            key = "gap_union_missing"
        else:
            seed = dx.SEED if tag.startswith("ext") else 20261215
            key = "gap"
        check_original(d / tag)
        rows, info = dx.ds.load(tag)
        if len(info["labellers"]) != 3:
            raise ValueError(f"Missing or incomplete label files for {tag}")
        got = compute(tag, rows, control[tag], subjects, seed)
        for k in ("random", "nosource"):
            np.testing.assert_allclose(got[k]["mean"], extra[tag][k], atol=1e-10, rtol=0)
        if not (got["n"] == extra[tag]["matched_units"] == info["units"]):
            raise ValueError(f"Unexpected matched decision count for {tag}")
        for k in ("mean", "lo", "hi"):
            np.testing.assert_allclose(got["gap"][k], refs[tag][key][k], atol=1e-10, rtol=0)
        results[tag] = got
    output = ROOT / "results/summary/debate_sensitivity.json"
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output.name} for {len(results)} runs")


if __name__ == "__main__":
    main()
