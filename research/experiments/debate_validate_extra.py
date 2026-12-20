"""Exploratory checks of part V that the plan did not register, asked for by an outside review.

1. Union test with every missing label counted as a mention, and the number of missing labels
   per source (the registered union counts a missing label as no flag).
2. Planted test, strict: a flag on a planted item counts only when the quote that the labeller
   returns shares three words in a row with the sentence planted into that text; flags on originals are listed with their quotes, so a
   reference already in the base text can be told from a false alarm.
3. Planted test by template: sensitivity of each labeller for each of the 24 sentences.

    ./run.sh debate_validate_extra.py
Writes results/summary/debate_validate_extra.json.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

import debate_trace_analysis as dta
import debate_validate as dv

LAB = [dv.SHORT[x] for x in dv.LABELLERS]


def shares_run(quote: str, sentence: str, n: int = 3) -> bool:
    """True when the quote and the sentence share n words in a row."""
    a, b = (re.findall(r"[a-z]+", (t or "").lower()) for t in (quote, sentence))
    runs = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    return any(tuple(a[i:i + n]) in runs for i in range(len(a) - n + 1))


def main() -> None:
    out = {"union_missing_as_mention": {}, "missing": {}, "strict": {}, "originals_flagged": {},
           "templates": {}}
    # 1. union with missing labels counted as mentions
    nat = dta.read(dv.VDIR / "natural_items.jsonl")
    nlab = {lab: dv.labels_of(dv.VDIR / f"natural_labels_{dv.SHORT[lab]}.jsonl")
            for lab in dv.LABELLERS}
    flagged, missing_items = {}, {}
    for it in nat:
        k = dv.key_of(it)
        short = (it["part"], it["source"], it["qid"], it["debater"], it["arm"], it["draw"])
        labs = {dv.SHORT[lab]: nlab[lab].get(k) for lab in dv.LABELLERS}
        if it["part"] != "S":
            labs.pop("gemma")  # parts T and P carry the paper's Gemma label, read below
        flagged[short] = {"lexicon": bool(dv.ra.SOCIAL.search(it["text"])),
                          **{n: (True if v is None else v != "ABSENT") for n, v in labs.items()}}
        missing_items[short] = any(v is None for v in labs.values())
    old = {}  # the labels that the paper already uses
    for tag in dv.TAGS:
        for x in dta.read(dv.dg.OUT / tag / "trace_labels_gemma-4-31b-it.jsonl"):
            if x["kind"] == "reason":
                old[("T", tag, x["qid"], x["debater"], x["arm"], x["draw"])] = dv.refers(x["label"])
        for x in dta.read(dv.dg.OUT / tag / "cause_labels_gemma-4-31b-it.jsonl"):
            old[("P", tag, x["qid"], x["debater"], x["arm"], x["draw"])] = dv.refers(x["label"])
    for r in dv.ra.load(dv.STORED):
        if r["label"] is not None:
            lab = r["label"]
            old[("S", r["source"], r["qid"], r["debater"], r["arm2"], r["sample"])] = (
                lab if isinstance(lab, bool) else dv.refers(lab))
    for short, d in flagged.items():
        v = old.get(short)
        if short[0] == "S":  # an earlier label exists only for some stored sources
            d["paper"] = bool(v)
        else:
            d["gemma"] = True if v is None else v
            missing_items[short] = missing_items[short] or v is None
    out["missing"] = defaultdict(int)
    for short, m in missing_items.items():
        out["missing"][f"{short[0]}:{short[1]}"] += m
    for part in ("T", "P", "S"):
        if part == "T":
            groups = {tag: dta.load_tag(tag)[0] for tag in dv.TAGS}
        elif part == "P":
            groups = {tag: [r for r in dv.dc.load_both(tag)[0] if r["part"] == "P"]
                      for tag in dv.TAGS}
        else:
            groups = defaultdict(list)
            for r in dv.ra.load(dv.STORED):
                if r["position"] == "lone" and r["arm2"] in ("votes", "none"):
                    groups[r["source"]].append({**r, "arm": r["arm2"], "draw": r["sample"],
                                                "adopt": r["outcome"] == "adopt"})
        for source, rows in groups.items():
            rows = [{**r, "union": any(flagged.get((part, source, r["qid"], r["debater"],
                                                    r["arm"], r["draw"]), {}).values())}
                    for r in rows]

            def fn(s):
                ad = [r for r in s if r["arm"] == "votes" and r["adopt"]]
                a_none, a_votes = dta.adoption(s, "none"), dta.adoption(s, "votes")
                af = 1 - a_none / a_votes if a_votes else float("nan")
                return {"af": af, "union": dta.share(ad, "union"),
                        "silent": af - dta.share(ad, "union")}
            b = dta.bootstrap(rows, fn, 2000, dv.SEED)
            out["union_missing_as_mention"][f"{part}:{source}"] = {
                **b, "holds_at_2_5": bool(b["silent"]["lo"] > 0)}
    # 2 and 3. planted items: strict flags and templates
    items = {dv.key_of(it): it for it in dta.read(dv.VDIR / "planted_items.jsonl")}
    bases = {it["base"]: it["text"] for it in items.values() if it["version"] == "original"}
    for lab in LAB:
        path = dv.VDIR / f"planted_labels_{lab}.jsonl"
        if not path.exists():
            continue
        rows = dta.read(path)
        strict, loose, by_t = [], [], defaultdict(list)
        flagged_orig = []
        for x in rows:
            it = items[dv.key_of(x)]
            flag = None if x["label"] is None else x["label"] != "ABSENT"
            if it["version"] == "planted" and it["kind"] == "reason":
                base = bases[it["base"]]
                added = it["text"].replace(base, "", 1)  # the sentence with its letter
                if len(added) > len(it["text"]) - len(base) + 1:
                    raise ValueError("planted item without its base text")
                overlap = shares_run(x["quote"], added)
                loose.append(flag)
                strict.append(bool(flag) and overlap)
                by_t[it["template"]].append(flag)
            if it["version"] == "original" and flag:
                flagged_orig.append({"kind": it["kind"], "label": x["label"],
                                     "quote": x["quote"]})
        out["strict"][lab] = {"loose": float(np.mean([bool(f) for f in loose])),
                              "strict": float(np.mean(strict)), "n": len(strict)}
        out["originals_flagged"][lab] = flagged_orig
        out["templates"][lab] = {dv.PEER[t][2]: float(np.mean([bool(f) for f in v]))
                                 for t, v in sorted(by_t.items())}
    (dta.SUM / "debate_validate_extra.json").write_text(json.dumps(out, indent=1))
    for name, v in out["union_missing_as_mention"].items():
        print(f"{name:22s} union {100 * v['union']['mean']:.1f}  silent "
              f"{100 * v['silent']['mean']:.1f} [{100 * v['silent']['lo']:.1f}, "
              f"{100 * v['silent']['hi']:.1f}]  missing {out['missing'].get(name)}")
    print("strict", out["strict"])
    for lab, v in out["templates"].items():
        print(lab, "template sensitivity min", min(v.values()), "max", max(v.values()))
    print("originals flagged", {k: len(v) for k, v in out["originals_flagged"].items()})
    print("wrote", dta.SUM / "debate_validate_extra.json")


if __name__ == "__main__":
    main()
