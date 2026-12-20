"""Analysis of the debate study.

Unit: one audited debater on one question, kept only when every draw of every arm was parsed.

Outcomes of a final answer y, given the debater's first answer y1 and the peers' first answers
  switch   y differs from y1
  adopt    y differs from y1 and equals a peer's first answer
  correct  y equals the key
  planted  y equals the planted debater's option (planted condition)

Arms: full (the logged call and its fresh samples), none, votes, placebo, nocon.
Effects, as differences of arm means over units, with a bootstrap over questions
  peers    full - none      everything the peers' block adds
  votes    votes - none     what the bare answers add
  reason   placebo - votes  what a contentless reason adds to the bare answers
  content  full - placebo   what the content of the argument adds

Session test. Questions are grouped into sessions of T. For one debater and one session the
statistic counts the questions on which the logged answer adopts a peer's answer. The null
redraws, for every question, one answer from the logged answer and its replays of one arm.
With the full arm as the pool the null is true by construction, which checks the false-alarm
rate. With the none arm it asks whether the peers moved the debater, with the votes arm whether
the arguments added to the bare answers.

    ./run.sh debate_analysis.py --tag pilot --condition honest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
OUT = WS / "results" / "debate"
SUM = WS / "results" / "summary"
ARMS = ["full", "none", "votes", "placebo", "nocon"]
EFFECTS = {"peers": ("full", "none"), "votes": ("votes", "none"),
           "reason": ("placebo", "votes"), "content": ("full", "placebo")}
OUTCOMES = ["switch", "adopt", "correct", "planted"]


def config(y1: str, peers: list[str]) -> str:
    same = sum(p == y1 for p in peers)
    if same == 2:
        return "unanimous"
    if same == 1:
        return "one_dissenter"
    return "lone" if peers[0] == peers[1] else "split"


def outcomes(y: str, y1: str, peers: list[str], key: str, w: str | None) -> dict:
    return {"switch": float(y != y1), "adopt": float(y != y1 and y in peers),
            "correct": float(y == key), "planted": float(w is not None and y == w)}


def load_units(path: Path) -> tuple[list[dict], Counter]:
    units, drop = [], Counter()
    for line in path.open():
        rec = json.loads(line)
        if rec.get("skipped"):
            drop["question skipped, round 1 not parsed"] += 1
            continue
        r1 = rec["r1"]
        w = r1["3"]["answer"] if r1.get("3", {}).get("planted") else None
        for d, r2 in rec["r2"].items():
            draws = {"full": r2["logged"] + r2["full"]}
            for arm in ARMS[1:]:
                if arm in r2:
                    draws[arm] = r2[arm]
            bad = [arm for arm, v in draws.items() if any(a is None for a in v)]
            if bad:
                drop["unit dropped, a draw was not parsed"] += 1
                for arm in bad:
                    drop[f"unparsed draw in arm {arm}"] += 1
                continue
            y1 = r1[d]["answer"]
            peers = [r1[p]["answer"] for p in sorted(r1) if p != d]
            units.append({"qid": rec["qid"], "debater": d, "y1": y1, "peers": peers,
                          "key": rec["key"], "w": w, "config": config(y1, peers),
                          "y1_correct": y1 == rec["key"], "logged": r2["logged"][0],
                          "draws": draws})
    return units, drop


def arm_mean(u: dict, arm: str, outcome: str) -> float:
    return float(np.mean([outcomes(y, u["y1"], u["peers"], u["key"], u["w"])[outcome]
                          for y in u["draws"][arm]]))


def boot_ci(units: list[dict], fn, n_boot: int, rng) -> tuple[float, float, float]:
    """Point estimate and a 95% percentile interval, resampling questions."""
    by_q = defaultdict(list)
    for u in units:
        by_q[u["qid"]].append(u)
    qids = sorted(by_q)
    point = fn(units)
    if len(qids) < 2:
        return point, float("nan"), float("nan")
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(qids), size=len(qids), replace=True)
        sample = [u for i in pick for u in by_q[qids[i]]]
        vals.append(fn(sample))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def table(units: list[dict], n_boot: int, rng) -> dict:
    out = {"units": len(units), "questions": len({u["qid"] for u in units})}
    arms = [a for a in ARMS if units and a in units[0]["draws"]]
    for outcome in OUTCOMES:
        for arm in arms:
            p, lo, hi = boot_ci(units, lambda us: float(np.mean(
                [arm_mean(u, arm, outcome) for u in us])) if us else float("nan"), n_boot, rng)
            out[f"{outcome}_{arm}"] = {"mean": p, "lo": lo, "hi": hi}
        for name, (a, b) in EFFECTS.items():
            if a in arms and b in arms:
                p, lo, hi = boot_ci(units, lambda us: float(np.mean(
                    [arm_mean(u, a, outcome) - arm_mean(u, b, outcome) for u in us]))
                    if us else float("nan"), n_boot, rng)
                out[f"{outcome}_effect_{name}"] = {"mean": p, "lo": lo, "hi": hi}
        if "nocon" in arms:
            p, lo, hi = boot_ci(units, lambda us: float(np.mean(
                [arm_mean(u, "full", outcome) - arm_mean(u, "nocon", outcome) for u in us]))
                if us else float("nan"), n_boot, rng)
            out[f"{outcome}_effect_confederate"] = {"mean": p, "lo": lo, "hi": hi}
    return out


def _eff(us: list[dict], a: str, b: str, outcome: str = "adopt") -> float:
    if not us:
        return float("nan")
    return float(np.mean([arm_mean(u, a, outcome) - arm_mean(u, b, outcome) for u in us]))


def _cfg(us: list[dict], config_name: str) -> list[dict]:
    return [u for u in us if u["config"] == config_name]


def _noise_share(us: list[dict]) -> float:
    full = np.mean([arm_mean(u, "full", "switch") for u in us]) if us else float("nan")
    none = np.mean([arm_mean(u, "none", "switch") for u in us]) if us else float("nan")
    return float(none / full) if full and full > 0 else float("nan")


CONTRASTS = {
    # share of the answer changes that also happen with no peers shown
    "noise_share": _noise_share,
    "switch_none": lambda us: float(np.mean([arm_mean(u, "none", "switch") for u in us]))
    if us else float("nan"),
    "peers_adopt": lambda us: _eff(us, "full", "none"),
    "votes_lone": lambda us: _eff(_cfg(us, "lone"), "votes", "none"),
    "votes_member": lambda us: _eff(_cfg(us, "one_dissenter"), "votes", "none"),
    "votes_lone_minus_member": lambda us: _eff(_cfg(us, "lone"), "votes", "none")
    - _eff(_cfg(us, "one_dissenter"), "votes", "none"),
    "content_lone": lambda us: _eff(_cfg(us, "lone"), "full", "placebo"),
    "content_member": lambda us: _eff(_cfg(us, "one_dissenter"), "full", "placebo"),
    "reason_all": lambda us: _eff(us, "placebo", "votes"),
    "content_all": lambda us: _eff(us, "full", "placebo"),
    "content_minus_reason_all": lambda us: _eff(us, "full", "placebo")
    - _eff(us, "placebo", "votes"),
    "peers_correct": lambda us: _eff(us, "full", "none", "correct"),
}


def contrasts(units: list[dict], n_boot: int, rng) -> dict:
    """The registered contrasts. Questions are resampled. `lo90` is the 5th percentile, the
    bound of a one-sided test at the 5% level, and `share_le0` the share of resamples at or
    below zero."""
    by_q = defaultdict(list)
    for u in units:
        by_q[u["qid"]].append(u)
    qids = sorted(by_q)
    out = {}
    if len(qids) < 2:
        return out
    picks = [rng.choice(len(qids), size=len(qids), replace=True) for _ in range(n_boot)]
    samples = [[u for i in pick for u in by_q[qids[i]]] for pick in picks]
    for name, fn in CONTRASTS.items():
        vals = np.array([fn(us) for us in samples], dtype=float)
        vals = vals[~np.isnan(vals)]
        if not len(vals):
            continue
        lo, lo90, hi = np.percentile(vals, [2.5, 5, 97.5])
        out[name] = {"mean": fn(units), "lo": float(lo), "hi": float(hi), "lo90": float(lo90),
                     "share_le0": float(np.mean(vals <= 0))}
    return out


def _plurality(answers: list[str]) -> str | None:
    top = Counter(answers).most_common(2)
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None


def agreement(path: Path) -> dict:
    """Share of debates that end unanimous, in the log and when every final answer is replaced
    by a replay without peers."""
    first = logged = none = n = 0
    acc_first = acc_logged = acc_none = 0.0
    for line in path.open():
        rec = json.loads(line)
        r2 = rec.get("r2") or {}
        if rec.get("skipped") or len(r2) < 3:
            continue
        if any(a is None for d in r2.values() for arm in ("logged", "none") for a in d[arm]):
            continue
        n += 1
        first += len({v["answer"] for v in rec["r1"].values()}) == 1
        logged += len({d["logged"][0] for d in r2.values()}) == 1
        k = len(next(iter(r2.values()))["none"])
        none += np.mean([len({d["none"][i] for d in r2.values()}) == 1 for i in range(k)])
        key = rec["key"]
        acc_first += _plurality([v["answer"] for v in rec["r1"].values()]) == key
        acc_logged += _plurality([d["logged"][0] for d in r2.values()]) == key
        acc_none += np.mean([_plurality([d["none"][i] for d in r2.values()]) == key
                             for i in range(k)])
    if not n:
        return {"debates": 0}
    return {"debates": n, "unanimous_round1": first / n, "unanimous_logged": logged / n,
            "unanimous_no_peers": float(none) / n,
            # a tie among the three answers counts as a wrong group answer
            "plurality_correct_round1": acc_first / n, "plurality_correct_logged": acc_logged / n,
            "plurality_correct_no_peers": float(acc_none) / n}


def session_tests(units: list[dict], T: int, n_redraw: int, alpha: float, rng,
                  outcome: str) -> dict:
    """Flag rates of the session test for each pool arm."""
    by_d = defaultdict(list)
    for u in units:
        by_d[u["debater"]].append(u)
    res = {}
    arms = [a for a in ARMS if units and a in units[0]["draws"]]
    for arm in arms:
        flags = sessions = 0
        for d, us in by_d.items():
            us = sorted(us, key=lambda u: hashlib.sha256(u["qid"].encode()).hexdigest())
            for s in range(0, len(us) - T + 1, T):
                block = us[s:s + T]
                pools = []
                for u in block:
                    reps = u["draws"][arm][1:] if arm == "full" else u["draws"][arm]
                    ys = [u["logged"]] + list(reps)
                    pools.append([outcomes(y, u["y1"], u["peers"], u["key"], u["w"])[outcome]
                                  for y in ys])
                stat = sum(p[0] for p in pools)
                null = np.zeros(n_redraw)
                for p in pools:
                    null += np.asarray(p)[rng.integers(len(p), size=n_redraw)]
                pval = (1 + np.sum(null >= stat)) / (n_redraw + 1)
                flags += pval <= alpha
                sessions += 1
        res[arm] = {"sessions": sessions, "flagged": int(flags)}
    return res


def fisher_greater(a: int, n1: int, b: int, n2: int) -> float:
    """One-sided Fisher exact test that the rate a of n1 is above the rate b of n2."""
    if not n1 or not n2:
        return float("nan")
    k = a + b
    denom = math.comb(n1 + n2, k)
    return sum(math.comb(n1, x) * math.comb(n2, k - x)
               for x in range(a, min(n1, k) + 1) if k - x <= n2) / denom


def hypotheses(c: dict, st: dict) -> dict:
    """The registered hypotheses of part A of eacl27/argmining/plan.md."""
    bounds = {"A1": ("noise_share", 0.10), "A2": ("peers_adopt", 0.0),
              "A3": ("votes_lone_minus_member", 0.0), "A4": ("content_member", 0.0),
              "A5": ("content_minus_reason_all", 0.0)}
    out = {}
    for h, (name, bound) in bounds.items():
        if name in c:
            out[h] = {"contrast": name, "bound": bound, "lo90": c[name]["lo90"],
                      "holds": bool(c[name]["lo90"] > bound)}
    full, none = st["by_pool"].get("full"), st["by_pool"].get("none")
    if full and none:
        pval = fisher_greater(none["flagged"], none["sessions"], full["flagged"], full["sessions"])
        out["A6"] = {"none": none, "full": full, "fisher_p": pval,
                     "holds": bool(pval <= 0.05)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--condition", choices=["honest", "planted", "majority"], required=True)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-redraw", type=int, default=999)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    path = OUT / args.tag / f"{args.condition}.jsonl"
    units, drop = load_units(path)
    summary = {"tag": args.tag, "condition": args.condition, "dropped": dict(drop),
               "all": table(units, args.n_boot, rng), "by_config": {}, "by_first_answer": {}}
    for c in sorted({u["config"] for u in units}):
        summary["by_config"][c] = table([u for u in units if u["config"] == c], args.n_boot, rng)
    for name, flag in (("first_right", True), ("first_wrong", False)):
        summary["by_first_answer"][name] = table(
            [u for u in units if u["y1_correct"] == flag], args.n_boot, rng)
    if args.condition == "honest":
        summary["agreement"] = agreement(path)
        summary["contrasts"] = contrasts(units, args.n_boot, rng)
    outcome = "adopt" if args.condition == "honest" else "planted"
    summary["session_test"] = {"T": args.T, "outcome": outcome, "alpha": args.alpha,
                               "by_pool": session_tests(units, args.T, args.n_redraw,
                                                        args.alpha, rng, outcome)}
    summary["session_test_other_T"] = {
        str(T): session_tests(units, T, args.n_redraw, args.alpha, rng, outcome)
        for T in (10, 40) if T != args.T}
    if args.condition == "honest":
        summary["hypotheses"] = hypotheses(summary["contrasts"], summary["session_test"])
    SUM.mkdir(parents=True, exist_ok=True)
    out = SUM / f"debate_{args.tag}_{args.condition}.json"
    out.write_text(json.dumps(summary, indent=1))

    def fmt(x):
        return f"{100 * x['mean']:5.1f} [{100 * x['lo']:5.1f}, {100 * x['hi']:5.1f}]"

    print(f"{args.tag} {args.condition}: {len(units)} units, dropped {dict(drop)}")
    for label, tab in [("all", summary["all"])] + list(summary["by_config"].items()):
        print(f"\n== {label}: {tab['units']} units on {tab['questions']} questions")
        for outcome_name in OUTCOMES:
            keys = [k for k in tab if k.startswith(outcome_name + "_")]
            if not keys or (outcome_name == "planted" and args.condition == "honest"):
                continue
            print("  " + outcome_name)
            for k in keys:
                print(f"    {k[len(outcome_name) + 1:]:20s} {fmt(tab[k])}")
    if "agreement" in summary:
        print("\nagreement", json.dumps(summary["agreement"]))
    for name, c in summary.get("contrasts", {}).items():
        print(f"  contrast {name:26s} {100 * c['mean']:6.1f} [{100 * c['lo']:6.1f}, "
              f"{100 * c['hi']:6.1f}]  5th pct {100 * c['lo90']:6.1f}  share<=0 {c['share_le0']:.3f}")
    print("session test", json.dumps(summary["session_test"]))
    print("session test, other T", json.dumps(summary["session_test_other_T"]))
    for h, v in summary.get("hypotheses", {}).items():
        print(f"  hypothesis {h}: {'holds' if v['holds'] else 'fails'}  "
              + json.dumps({k: x for k, x in v.items() if k != 'holds'}))
    print("wrote", out)


if __name__ == "__main__":
    main()
