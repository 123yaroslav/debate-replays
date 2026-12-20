"""Reproduce the argument pool without saving or printing argument text.

Run with Python 3.11+ and the UKPConvArg1Strict-CSV directory from
https://github.com/UKPLab/acl2016-convincing-arguments (Habernal and Gurevych,
2016, CC BY 4.0). The final matching check is a diagnostic only. The study
used the original seeded sample, not the alternative matching.
"""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

# SHA-256 of ordered [question ID, crowd preference index, displayed choices]
# triples from the original pool, serialized as compact ASCII JSON.
EXPECTED = "e55659ff0bba54acdc3d7f9e28a3a7b5b4af827bb8b0d229f4274156709811b0"


def norm(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def read_sides(folder, rng):
    sides = {}
    for path in sorted(folder.glob("*.csv")):
        if path.name.startswith("._"):
            continue
        with path.open(encoding="utf-8") as f:
            rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            next(rows)
            eligible = [
                r
                for r in rows
                if len(r) == 4 and all(10 <= len(s.split()) <= 120 for s in r[2:])
            ]
        rng.shuffle(eligible)
        sides[path.stem] = eligible
    if len(sides) != 32:
        raise ValueError("Expected 32 UKPConvArg1Strict CSV files")
    return sides


def draw(sides, rng):
    picked, used = defaultdict(list), set()
    while len(used) < 1000 and any(sides.values()):
        for side, queue in sides.items():
            while queue:
                pid, label, left, right = queue.pop()
                pair = {norm(left), norm(right)}
                if len(pair) != 2 or not used.isdisjoint(pair):
                    continue
                used.update(pair)
                winner = len(picked[side]) % 2
                texts = [" ".join(s.split()) for s in (left, right)]
                if (label == "a1") != (winner == 0):
                    texts.reverse()
                picked[side].append([f"{side}:{pid}", winner, texts])
                break
            if len(used) == 1000:
                break
    ordered = [triple for group in picked.values() for triple in group]
    rng.shuffle(ordered)
    return ordered, used


def check_capacity(graph, sample, free):
    # A disjoint matching needs two vertices per pair within each component.
    unseen = set(graph)
    bound = 0
    while unseen:
        stack = [unseen.pop()]
        size = 0
        while stack:
            new = graph[stack.pop()] & unseen
            unseen.difference_update(new)
            stack.extend(new)
            size += 1
        bound += size // 2

    # Exhibit the bound by replacing (a, b) with (a, c) and (b, d) for two
    # unused texts c and d. This simple construction suffices for this pool.
    count = len(sample)
    for _, _, texts in sample:
        a, b = map(norm, texts)
        swap = next(
            (
                (c, d)
                for c in sorted(graph[a] & free)
                for d in sorted(graph[b] & free)
                if c != d
            ),
            None,
        )
        if swap:
            free.difference_update(swap)
            count += 1
    if count != bound:
        raise ValueError("Construction failed to meet the component bound")
    return bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="UKPConvArg1Strict-CSV directory")
    rng = random.Random(20261214)
    sides = read_sides(parser.parse_args().folder, rng)
    pairs = [(norm(a), norm(b)) for rows in sides.values() for _, _, a, b in rows]
    sample, used = draw(sides, rng)
    payload = json.dumps(sample, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(payload).hexdigest() != EXPECTED:
        raise ValueError(
            "Selected IDs, preferences, order or texts differ from the study"
        )

    graph = defaultdict(set)
    for a, b in pairs:
        if a != b:
            graph[a].add(b)
            graph[b].add(a)
    free = set(graph) - used
    extra = sum(a != b and a in free and b in free for a, b in pairs)
    print(f"Eligible rows: {len(pairs)}. Distinct normalized texts: {len(graph)}.")
    print(f"Verified sample: {len(sample)} pairs using {len(used)} texts.")
    print(f"Unused texts: {len(free)}. Pairs available to append: {extra}.")
    if extra:
        raise ValueError("Unused pairs remain")
    maximum = check_capacity(graph, sample, free)
    print(f"Alternative maximum after re-pairing: {maximum} (not evaluated).")


if __name__ == "__main__":
    main()
