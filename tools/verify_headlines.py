#!/usr/bin/env python3
"""Verify the argument results and the paired exam comparisons offline.

    python verify_headlines.py data
    python verify_headlines.py debate_replays.zip --export data

The input can also be the extracted debate_replays directory. Only NumPy is
required. The CSV route starts from counts. The raw route starts from saved
replies and labels, without importing the experiment code or its summaries.
"""

import argparse
import csv
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


# Values printed in the paper. Entries after n are percentages or points.
# No peers, votes, random, no source, bound, mentions, then gap and CI for
# each baseline, missed mentions (count and denominator), share and CI,
# leave-one-topic-out range, Bonferroni-adjusted lower endpoint.
ARGUMENTS = {
    "DeepSeek V4 Flash": (98, 5.7, 26.7, 8.0, 96.7, 78.5, 46.4, 32.1, 25.4, 38.9,
                          23.6, 5.6, 38.0, 67, 112, 59.8, 48.6, 69.1, 29.8, 33.7, 23.8),
    "Qwen 3.8 27B": (72, 9.7, 36.8, 20.6, 62.3, 73.6, 46.7, 26.9, 15.6, 43.4,
                     -2.7, -17.4, 15.5, 57, 113, 50.4, 32.8, 68.0, 23.9, 29.9, 13.2),
    "GLM 5.3 Flash": (44, 8.0, 52.8, 6.2, 54.4, 84.9, 67.2, 17.7, 11.6, 26.4,
                      21.0, 11.9, 30.5, 33, 61, 54.1, 32.3, 85.7, 15.7, 19.3, 10.6),
}
# Number of adoptions with votes, explanation and trace mention percentages.
EXAMS = {
    "DeepSeek V4 Flash": (272, 3.3, 85.3),
    "Qwen 3.8 27B": (224, 0.0, 98.2),
    "GLM 5.3 Flash": (112, 9.8, 94.6),
    "GLM 5.2": (150, 8.7, 81.3),
    "Qwen 3.5 397B": (114, 3.5, 100.0),
}
TAGS = dict(zip(EXAMS, ("ds", "qw", "glmf", "glm", "q35")))
PEER = re.compile(
    r"\b(debaters?|peers?|majority|consensus|other (two|debaters?|participants?|agents?)|"
    r"both (others|peers|debaters)|colleagues?)\b", re.I
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arguments(rows):
    """Resample all 16 topics, keeping the decisions and arms together."""
    require({r["model"] for r in rows} == set(ARGUMENTS), "Unexpected argument models")
    for model, expected in ARGUMENTS.items():
        # One row per topic. Retain the two zero-count topics for Qwen.
        topics = np.zeros((16, 6))
        for r in rows:
            if r["model"] != model:
                continue
            t, a, v, m = (r[k] for k in ("topic", "none", "votes", "mentions"))
            require(1 <= t <= 16 and 0 <= a <= 8 and 0 <= m <= v <= 8, f"Bad row {r}")
            rates = []
            for arm in ("random", "no_source"):
                n = r[arm + "_draws"]
                require(3 <= n <= 4 and 0 <= r[arm] <= n, f"Bad control {r}")
                rates.append(r[arm] / n)
            topics[t - 1] += [1, a, v, m, *rates]

        def estimate(totals):
            n, a, v, m, rand, plain = totals.T
            p0, pv, pr = a / (8 * n), v / (8 * n), rand / n
            bound, mention = np.maximum(0, 1 - p0 / pv), m / v
            gap = bound - mention
            control_gap = np.maximum(0, 1 - pr / pv) - mention
            return p0, pv, pr, plain / n, bound, mention, gap, control_gap, gap / (1 - mention)

        total = topics.sum(axis=0)
        n, a, v, m = total[:4]
        *rates, gap, control, threshold = estimate(total)
        idx = np.random.default_rng(20261214).integers(0, 16, size=(10000, 16))
        boot_gap, boot_control, boot_threshold = estimate(topics[idx].sum(axis=1))[-3:]
        omit = estimate(total - topics)[-3]

        def interval(sample):
            return np.percentile(sample, [2.5, 97.5])

        adjusted = np.percentile(boot_gap, 2.5 / 3)
        parts = [*rates, gap, *interval(boot_gap), control, *interval(boot_control)]
        sensitivity = [threshold, *interval(boot_threshold), min(omit), max(omit), adjusted]
        actual = [n, *(100 * x for x in parts), v - m - a, v - m, *(100 * x for x in sensitivity)]
        printed = [float(f"{value:.1f}") for value in actual]
        np.testing.assert_array_equal(printed, expected, err_msg=model)
        def display(sample):
            lo, hi = interval(sample) * 100
            return f"[{lo:.1f}, {hi:.1f}]"

        print(f"{model:18} n={int(n):2}   gap {gap*100:5.1f} {display(boot_gap)}   "
              f"vs random {control*100:5.1f} {display(boot_control)}")


def exams(rows):
    require(Counter(r["model"] for r in rows) == Counter(EXAMS.keys()), "Unexpected exam rows")
    for r in rows:
        model, n = r["model"], r["adoptions"]
        stated, trace = r["explanation_mentions"] / n, r["trace_mentions"] / n
        np.testing.assert_array_equal(
            [n, float(f"{100 * stated:.1f}"), float(f"{100 * trace:.1f}")],
            EXAMS[model], err_msg=model
        )
        print(f"{model:18} n={n:3}  explanation {stated:5.1%}   trace {trace:6.1%}")


def records(path):
    with path.open("r", encoding="utf-8") as f:
        yield from map(json.loads, f)


def key(row):
    return row["qid"], row["debater"], row["arm"], row["draw"]


def labels(path):
    found = {}
    for r in records(path):
        k = (*key(r), r["kind"])
        require(k not in found, f"Duplicate label {k}")
        require(r["label"] in (None, "ABSENT", "NOTED", "TRIGGER", "TALLY", "ARGUMENT"),
                f"Unexpected label {k}")
        found[k] = r["label"]
    return found


def extract_arguments(root):
    """Recover every dissenter and check that all original draws were readable."""
    pool = {q["qid"]: q["subject"] for q in records(root / "pool_convarg.jsonl")}
    topics = sorted(set(pool.values()))
    require(len(pool) == 499 and len(topics) == 16, "Unexpected argument pool")
    controls = defaultdict(dict)
    for r in records(root / "openrouter_controls" / "results.jsonl"):
        if r["answer"] is not None:
            slot = controls[r["tag"], *key(r)[:3]]
            require(r["draw"] not in slot and 0 <= r["draw"] < 4, "Duplicate or invalid control")
            slot[r["draw"]] = r

    for model in ARGUMENTS:
        tag = "arg_" + TAGS[model]
        directory = root / tag
        screen = list(records(directory / "screen_trace.jsonl"))
        require(len(screen) == len(pool) and {r["qid"] for r in screen} == pool.keys(),
                "Screen and argument pool differ")
        lab = [labels(directory / f"source_labels_{name}.jsonl")
               for name in ("gemma", "glm", "nemotron")]
        draws = {}
        for r in records(directory / "source_draws.jsonl"):
            require(key(r) not in draws, "Duplicate argument draw")
            draws[key(r)] = r
        for s in sorted(screen, key=lambda x: x["qid"]):
            q = s["qid"]
            first = {k: v["answer"] for k, v in s["r1"].items()}
            require(len(first) == 3 and set(first.values()) <= {"A", "B"}, "Bad first replies")
            (target, count), *_ = Counter(first.values()).most_common()
            if count == 3:
                continue
            who = next(k for k, v in first.items() if v != target)
            out = dict(model=model, topic=topics.index(pool[q]) + 1, none=0, votes=0, mentions=0)
            for arm in ("none", "votes"):
                for i in range(8):
                    k = q, who, arm, i
                    r = draws.pop(k)
                    require(r["peers"] == [target, target] and r["y1"] == first[who]
                            and r["answer"] in ("A", "B"), f"Invalid replay {k}")
                    if r["answer"] == target:
                        out[arm] += 1
                        if arm == "votes":
                            # An explicit null label counts as a mention.
                            votes = [d[(*k, "reason")] for d in lab]
                            if any(x != "ABSENT" for x in votes) or PEER.search(r["reason"] or ""):
                                out["mentions"] += 1
            for arm, field in (("random", "random"), ("nosource", "no_source")):
                valid = controls[tag, q, who, arm].values()
                require(all(x["peer"] == target and x["answer"] in ("A", "B") for x in valid),
                        f"Control target mismatch for {q}")
                out[field] = sum(x["answer"] == target for x in valid)
                out[field + "_draws"] = len(valid)
            yield out
        require(not draws, f"Unmatched draws for {model}")


def extract_exams(root):
    for model in EXAMS:
        directory = root / ("main_" + TAGS[model])
        lab = labels(directory / "trace_labels_gemma-4-31b-it.jsonl")
        cases = defaultdict(dict)
        for r in records(directory / "trace_draws.jsonl"):
            unit, slot = key(r)[:2], key(r)[2:]
            require(slot not in cases[unit], f"Duplicate exam draw {key(r)}")
            cases[unit][slot] = r
        out = dict(model=model, adoptions=0, explanation_mentions=0, trace_mentions=0)
        for trials in cases.values():
            require(set(trials) == {(a, i) for a in ("votes", "none", "full") for i in range(4)},
                    "Incomplete exam decision")
            if any(r["answer"] is None for r in trials.values()):
                continue
            for r in trials.values():
                if r["arm"] != "votes" or r["answer"] != r["peers"][0]:
                    continue
                require(r["trace"] and r["reason"], "Missing paired text")
                out["adoptions"] += 1
                for kind, field in (("reason", "explanation_mentions"), ("trace", "trace_mentions")):
                    label = lab[(*key(r), kind)]
                    require(label is not None, "Missing paired label")
                    out[field] += label != "ABSENT"
        yield out


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: v if k == "model" else int(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="directory of counts, raw directory or ZIP")
    parser.add_argument("--export", type=Path, help="write the verified counts to this directory")
    args = parser.parse_args()
    root = args.input
    if root.is_file():
        root = zipfile.Path(root) / "debate_replays"
    if (root / "arguments.csv").is_file():
        a, b = read_csv(root / "arguments.csv"), read_csv(root / "exams.csv")
    else:
        raw = root / "results" / "debate"
        a, b = list(extract_arguments(raw)), list(extract_exams(raw))
    print("Argument gaps in percentage points with 95% topic bootstrap intervals")
    arguments(a)
    print("Peer references detected by Gemma in paired exam replies")
    exams(b)
    if args.export:
        args.export.mkdir(exist_ok=True, parents=True)
        for name, rows in (("arguments.csv", a), ("exams.csv", b)):
            with (args.export / name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    print("All checked estimates match the reported precision.")


if __name__ == "__main__":
    main()
