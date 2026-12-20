"""Exploratory check of part Z1, not registered (plan_hashes.txt says when it was fixed).

The caused share 1 - p0/pv is a lower bound, so a field that names the peers more often than it
does not by itself show that the field overstates the peers. This check takes the decisions that
already moved without the peers in part W: units with at least 4 of 8 adoptions of the peers'
answer in the `none` arm of part W, which are independent draws of the same units. On these units
adoption without the peers is high, so few adoptions with the votes can need the votes. It reports,
in the Z1 draws of these units, adoption in `none` and `votes`, the caused share and the share of
adopting `votes` draws whose field names the peers. needed_max = (1 - p0) / pv bounds from
above the share of adoptions that needed the votes (Tian and Pearl 2000), for any coupling of
the draws. Intervals from 10,000 resamples of units,
seed 20261215. Writes results/summary/debate_field_explore.json.

    experiments/run.sh debate_field_explore.py
"""
import json
import random
from collections import defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
OUT = WS / "results" / "debate"
TAGS = ["main_ds", "main_qw", "main_glmf", "main_glm", "main_q35"]
MIN_SPONT, BOOT, SEED = 4, 10000, 20261215


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()]


def units(rows: list[dict]) -> dict:
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["answer"] is not None:
            out[(r["qid"], r["debater"])][r["arm"]].append(r)
    return out


def stats(sel: list[dict]) -> dict:
    """Means over units of adoption, then the caused share and the field share of adoptions."""
    p0 = sum(u["p0"] for u in sel) / len(sel)
    pv = sum(u["pv"] for u in sel) / len(sel)
    ad = [x for u in sel for x in u["field"]]
    return {"adopt_none": p0, "adopt_votes": pv, "af": 1 - p0 / pv if pv else float("nan"),
            "needed_max": min(1.0, (1 - p0) / pv) if pv else float("nan"),
            "field_peers": sum(ad) / len(ad) if ad else float("nan")}


def main() -> None:
    res = {}
    for tag in TAGS:
        w = units(read(OUT / tag / "source_draws.jsonl"))
        z = units(read(OUT / tag / "field_draws.jsonl"))
        sel = []
        for u, arms in z.items():
            spont = sum(r["answer"] == r["peers"][0] for r in w.get(u, {}).get("none", []))
            if spont < MIN_SPONT or len(arms["none"]) < 6 or len(arms["votes"]) < 6:
                continue
            ad = lambda arm: [r["answer"] == r["peers"][0] for r in arms[arm]]
            sel.append({"p0": sum(ad("none")) / len(arms["none"]),
                        "pv": sum(ad("votes")) / len(arms["votes"]),
                        "field": [bool(r["causes"]) and "peers" in r["causes"]
                                  for r in arms["votes"] if r["answer"] == r["peers"][0]]})
        if not sel:
            continue
        point = stats(sel)
        rng, boot = random.Random(SEED), defaultdict(list)
        for _ in range(BOOT):
            got = stats([rng.choice(sel) for _ in sel])
            for k, v in got.items():
                boot[k].append(v)
        out = {"units": len(sel), "adopting_votes": sum(len(u["field"]) for u in sel)}
        for k, v in point.items():
            b = sorted(x for x in boot[k] if x == x)
            out[k] = {"mean": v, "lo": b[int(0.025 * len(b))], "hi": b[int(0.975 * len(b)) - 1]}
        res[tag] = out
        print(tag, out["units"], {k: round(100 * v["mean"], 1) for k, v in out.items()
                                  if isinstance(v, dict)})
    path = WS / "results" / "summary" / "debate_field_explore.json"
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
