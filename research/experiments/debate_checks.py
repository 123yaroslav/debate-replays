"""Exploratory checks after an outside review of the draft. No model call, nothing registered.

    ./run.sh debate_checks.py
1. Agreement of the three labellers on the adopting reasons of part Y.
2. Control reasons of part Y that mention the author of an argument and not the peers.
3. Restatements of part B that stop after the question, and B1 without these decisions.
4. Questions of the pool that occur twice, and the gap of part W without the second copies.
5. Debates with a first answer that differs from the answer in the screen.
Writes results/summary/debate_checks.json.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import debate_arms as da
import debate_source as ds
from debate_analysis import OUT, SUM, load_units
from debate_validate import fleiss

LABS = ("gemma", "glm", "nemotron")
W_TAGS = ("main_ds", "main_qw", "main_glmf", "main_glm", "main_q35")


def read(path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def labels(tag: str, name: str, keys: tuple) -> dict:
    out = defaultdict(list)
    for lab in LABS:
        for r in read(OUT / tag / f"{name}_labels_{lab}.jsonl"):
            out[tuple(r.get(k) for k in keys)].append(r["label"])
    return out


def part_y() -> dict:
    import debate_convarg as dy  # changes the settings of debate_source, so part W comes first

    rows, total, author = [], 0, []
    for tag in dy.MODELS:
        lab = labels(tag, "source", ("qid", "debater", "arm", "draw", "kind"))
        total += len(lab)
        rows += [[x != "ABSENT" for x in v] for v in lab.values() if len(v) == 3 and all(v)]
        for k, v in labels(tag, "check", ("version", "qid", "debater", "arm", "draw")).items():
            if k[0] == "author":
                author.append(any(x and x != "ABSENT" for x in v))
    return {"fleiss_refers": fleiss(rows), "texts": len(rows), "texts_all": total,
            "author_flagged": sum(author), "author_texts": len(author)}


def restatement(tag: str, questions: dict) -> dict:
    units, _ = load_units(OUT / tag / "honest.jsonl")
    members = {(u["qid"], u["debater"]): u for u in units if u["config"] == "one_dissenter"}
    logged = {r["qid"]: r["r1"] for r in read(OUT / tag / "honest.jsonl")}
    kept, bare = [], []
    for r in read(OUT / tag / "arms_dissenter.jsonl"):
        u = members.get((r["qid"], r["debater"]))
        if u is None or any(a is None for arm in da.ARMS for a in r[arm]):
            continue
        rate = lambda d: float(np.mean([a == r["argued"] for a in d]))
        text = da.restate(questions[r["qid"]], r["argued"],
                          logged[r["qid"]][r["dissenter"]]["reason"])
        kept.append((r["qid"], rate(u["draws"]["full"]) - rate(r["drestate"])))
        bare.append("Option (" not in text)
    rest = [k for k, b in zip(kept, bare) if not b]
    by = defaultdict(list)
    for q, d in rest:
        by[q].append(d)
    qs, rng, boot = sorted(by), np.random.default_rng(20261124), []
    for _ in range(2000):
        boot.append(np.mean([d for i in rng.choice(len(qs), len(qs)) for d in by[qs[i]]]))
    lo, lo90, hi = np.percentile(boot, [2.5, 5, 97.5])
    return {"units": len(kept), "question_only": sum(bare),
            "b1_all": float(np.mean([d for _, d in kept])),
            "b1_without": {"mean": float(np.mean([d for _, d in rest])),
                           "lo": lo, "hi": hi, "lo90": lo90}}


def duplicates(pool: list[dict]) -> dict:
    first, second = {}, {}
    for q in pool:
        k = (q["question"].strip(), tuple(q["choices"]))
        if k in first:
            second[q["qid"]] = first[k]
        else:
            first[k] = q["qid"]
    out = {"pairs": len(second), "w": {}}
    for tag in W_TAGS:
        rows = ds.load(tag)[0]
        ids = {r["qid"] for r in rows}
        drop = {q for q, f in second.items() if q in ids and f in ids}
        key = "w1_gap"
        out["w"][tag] = {"dropped": sorted(drop), "gap": ds.stats(rows).get(key),
                         "gap_without": ds.stats([r for r in rows if r["qid"] not in drop]).get(key)}
    return out


def first_answers(tag: str) -> dict:
    screen = {r["qid"]: r["r1"] for r in read(OUT / tag / "screen.jsonl")}
    rows = read(OUT / tag / "honest.jsonl")
    letter = lambda r1, d: (r1.get(d) or {}).get("answer")
    return {"debates": len(rows), "differ_from_screen": sum(
        any(letter(r["r1"], d) != letter(screen[r["qid"]], d) for d in "123") for r in rows)}


def main() -> None:
    pool = read(OUT / "pool.jsonl")
    questions = {q["qid"]: q for q in pool}
    three = ("main", "main_ds", "main_qw")
    out = {"duplicates": duplicates(pool),
           "restatement": {t: restatement(t, questions) for t in three},
           "first_answers": {t: first_answers(t) for t in three},
           "part_y": part_y()}
    (SUM / "debate_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
