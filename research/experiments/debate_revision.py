"""Exploratory checks asked for by an outside review of 2026-12-12. No model call, no
registered test. Everything is computed from stored draws and labels.

1. keepers    trace references of lone dissenters that keep their first answer in `votes`
              (the registered script counts every draw that does not adopt, which includes
              moves to a third answer)
2. full       caused share of the whole peer message, 1 - adopt(none) / adopt(full), against
              the share of adopting `full` draws whose stated reason refers to the peers, by the
              word list, by the Gemma label and by either of them
3. unanimous  logged debates in which the three first answers were equal, and the peer effect
              without them
4. crossed    the argued option against the voted option in `none`, where neither is shown, and
              the gain of the crossed message over that baseline
6. aligned    the gap of part W when every reason is weighted by the inverse of the number of
              parsed `votes` draws of its decision, so that the share of mentions and the
              adoption rates give every decision the same weight, and the tipping point, the
              largest share of unflagged reasons that may name the peers before the 2.5th
              percentile of the registered gap reaches zero
7. pooled     the decisions of parts W and X of one model together, with the eligibility of
              part W for its decisions (only when part X is complete)
5. cohort     questions screened, screens with three parsed answers that are not all equal,
              questions debated

    ./run.sh debate_revision.py
Writes results/summary/debate_revision.json.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

import debate_arms_analysis as daa
import debate_cause as dc
import debate_source as ds
import debate_trace_analysis as dta
from debate_analysis import OUT, SUM, load_units

FRESH = ["main_ds", "main_glmf", "main_qw", "main_q35", "main_glm"]
MAIN = ["main", "main_ds", "main_qw"]
SEED, BOOT = 20261212, 2000


def keepers_and_full(tag: str) -> dict:
    rows, info = dta.load_tag(tag)
    for r in rows:
        r["either"] = bool(r["stated_mention"]) or bool(r["stated_refers"])

    def fn(s):
        votes = [r for r in s if r["arm"] == "votes"]
        keep = [r for r in votes if r["answer"] == r["y1"]]
        full = [r for r in s if r["arm"] == "full" and r["adopt"]]
        af = 1 - dta.adoption(s, "none") / dta.adoption(s, "full")
        vad = [r for r in votes if r["adopt"]]
        return {"keep_trace_refers": dta.share(keep, "trace_refers"),
                "votes_either": dta.share(vad, "either"),
                "full_af": af, "full_list": dta.share(full, "stated_mention"),
                "full_refers": dta.share(full, "stated_refers"),
                "full_either": dta.share(full, "either"),
                "full_gap_refers": af - dta.share(full, "stated_refers"),
                "full_gap_either": af - dta.share(full, "either")}
    out = dta.bootstrap(rows, fn, BOOT, SEED)
    votes = [r for r in rows if r["arm"] == "votes"]
    out["draws"] = {"adopt": sum(r["adopt"] for r in votes),
                    "keep": sum(r["answer"] == r["y1"] for r in votes),
                    "third": sum(not r["adopt"] and r["answer"] != r["y1"] for r in votes),
                    "full_adopt": sum(r["arm"] == "full" and r["adopt"] for r in rows),
                    "units": info["units"]}
    return out


def prompted_either(tag: str) -> dict:
    """Part P: the share of adopting `votes` draws that the list or the Gemma label flags."""
    rows = [r for r in dc.load_both(tag)[0] if r["part"] == "P"]
    for r in rows:
        r["either"] = bool(r["mention"]) or bool(r["refers"])

    def fn(s):
        return {"either": dta.share([r for r in s if r["arm"] == "votes" and r["adopt"]],
                                    "either")}
    return dta.bootstrap(rows, fn, BOOT, SEED)


def unanimous(tag: str) -> dict:
    units, _ = load_units(OUT / tag / "honest.jsonl")
    same = {}
    for line in (OUT / tag / "honest.jsonl").open():
        rec = json.loads(line)
        if not rec.get("skipped"):
            same[rec["qid"]] = len({v["answer"] for v in rec["r1"].values()}) == 1

    def effect(us):
        def ad(u, arm):
            other = {p for p in u["peers"] if p != u["y1"]}
            return np.mean([y in other for y in u["draws"][arm]])
        return float(np.mean([ad(u, "full") - ad(u, "none") for u in us]))
    rest = [u for u in units if not same[u["qid"]]]
    return {"debated": len(same), "unanimous": sum(same.values()), "units": len(units),
            "units_without": len(rest), "peers_adopt": effect(units),
            "peers_adopt_without": effect(rest)}


def crossed(tag: str) -> dict:
    units, _ = load_units(OUT / tag / "honest.jsonl")
    members = {(u["qid"], u["debater"]): u for u in units if u["config"] == "one_dissenter"}
    rows = []
    for line in (OUT / tag / "arms_dissenter.jsonl").open():
        r = json.loads(line)
        u = members.get((r["qid"], r["debater"]))
        if u is None or r["letter_left"] or any(a is None for arm in daa.NEW for a in r[arm]):
            continue
        rows.append({"qid": r["qid"], "none": u["draws"]["none"], "cross": r["dcrossed"],
                     "argued": r["argued"], "voted": r["voted"]})

    def fn(s):
        d = lambda r, arm: (np.mean([y == r["argued"] for y in r[arm]])
                            - np.mean([y == r["voted"] for y in r[arm]]))
        base, cross = (float(np.mean([d(r, a) for r in s])) for a in ("none", "cross"))
        return {"none": base, "crossed": cross, "gain": cross - base}
    return {**dta.bootstrap(rows, fn, BOOT, SEED), "units": len(rows)}


def cohort(tag: str) -> dict:
    screened = parsed = disagree = 0
    for line in (OUT / tag / "screen.jsonl").open():
        ans = [v["answer"] for v in json.loads(line)["r1"].values()]
        screened += 1
        if None not in ans:
            parsed += 1
            disagree += len(set(ans)) > 1
    return {"screened": screened, "parsed": parsed, "disagree": disagree}


def aligned_stats(s: list[dict]) -> dict:
    a = {arm: dta.adoption(s, arm) for arm in ("none", "votes")}
    n = Counter((r["qid"], r["debater"], r.get("_copy", 0)) for r in s if r["arm"] == "votes")
    ad = [r for r in s if r["arm"] == "votes" and r["adopt"]]
    w = [1 / n[(r["qid"], r["debater"], r.get("_copy", 0))] for r in ad]
    m = sum(x for x, r in zip(w, ad) if r["union"]) / sum(w) if ad else float("nan")
    af, u = 1 - a["none"] / a["votes"], dta.share(ad, "union")
    out = {"union_aligned": m, "gap_aligned": af - m, "gap": af - u, "union": u, "af": af}
    for k in range(0, 61):  # half points
        out[f"d{k}"] = af - (u + k / 200 * (1 - u))
    return out


def aligned(rows: list[dict]) -> dict:
    b = dta.bootstrap(rows, aligned_stats, BOOT, SEED)
    tip = max((k for k in range(0, 61) if b[f"d{k}"]["lo"] > 0), default=None)
    return {**{k: b[k] for k in ("union_aligned", "gap_aligned", "gap", "union", "af")},
            "tipping_point": None if tip is None else tip / 2,
            "units": len({(r["qid"], r["debater"]) for r in rows}),
            "adopting": sum(r["arm"] == "votes" and r["adopt"] for r in rows)}


def main() -> None:
    out = {"fresh": {t: keepers_and_full(t) for t in FRESH},
           "prompted": {t: prompted_either(t) for t in FRESH},
           "unanimous": {t: unanimous(t) for t in MAIN},
           "crossed": {t: crossed(t) for t in MAIN},
           "cohort": {t: cohort(t) for t in MAIN}}
    w = {t: ds.load(t)[0] for t in ds.TAGS}  # with the four arms of part W
    out["aligned"] = {t: aligned(rows) for t, rows in w.items()}
    import debate_extend as dx  # sets the two arms of part X in debate_source
    for t, old in dx.OLD.items():
        if (OUT / t / "source_labels_nemotron.jsonl").exists():
            new = ds.load(t)[0]
            out["aligned"][t] = aligned(new)
            out.setdefault("pooled", {})[t] = aligned(
                new + [r for r in w[old] if r["arm"] in ("none", "votes")])
    for t, v in out["aligned"].items():
        print("aligned", t, v["units"], {k: round(100 * v[k]["mean"], 1) for k in
              ("gap", "gap_aligned")}, "lo", round(100 * v["gap_aligned"]["lo"], 1),
              "tipping point", v["tipping_point"])
    (SUM / "debate_revision.json").write_text(json.dumps(out, indent=1))
    f = lambda v: f"{100 * v['mean']:.1f} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
    for t, v in out["fresh"].items():
        print(t, v["draws"], {k: f(x) for k, x in v.items() if k != "draws"})
    for k in ("unanimous", "cohort"):
        print(k, out[k])
    for t, v in out["crossed"].items():
        print("crossed", t, v["units"], {k: f(v[k]) for k in ("none", "crossed", "gain")})


if __name__ == "__main__":
    main()
