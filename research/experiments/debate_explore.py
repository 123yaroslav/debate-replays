"""Breakdown of the honest debates by whether the influencing side is right.

It reads the same file as `debate_analysis.py`, uses its units and its bootstrap, and makes no
model call. On the debates of part A (tag `main`) everything here is exploratory. The block
`registered` holds the contrasts and hypotheses G1 to G4 that `plan_partG.md` fixes for later
runs.

It also reports, for logged decisions that adopt a peer's answer, how often each replay arm
gives that answer again, and it runs the session test on unmoved debaters built from the log.

A majority member faces one dissenter. The breakdown asks whether the content of the
dissenter's argument moves the member more when the dissenter's answer is the key. A lone
dissenter faces a majority of two. The breakdown asks whether the bare votes move it more when
the majority's answer is the key.

    ./run.sh debate_explore.py --tag main
Writes results/summary/debate_<tag>_explore.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import hashlib
import math
from collections import defaultdict

from debate_analysis import OUT, SUM, _cfg, _eff, arm_mean, boot_ci, load_units, outcomes

ARMS = ["none", "votes", "placebo", "full"]
EFFECTS = {"votes": ("votes", "none"), "reason": ("placebo", "votes"),
           "content": ("full", "placebo"), "peers": ("full", "none")}


def other_side(u: dict) -> str:
    """The answer of the side that disagrees with the debater."""
    return next(p for p in u["peers"] if p != u["y1"])


def groups(units: list[dict]) -> dict[str, list[dict]]:
    g = {"member_dissenter_right": [], "member_dissenter_wrong": [],
         "lone_majority_right": [], "lone_majority_wrong": []}
    for u in units:
        if u["config"] == "one_dissenter":
            side = "right" if other_side(u) == u["key"] else "wrong"
            g[f"member_dissenter_{side}"].append(u)
        elif u["config"] == "lone":
            side = "right" if other_side(u) == u["key"] else "wrong"
            g[f"lone_majority_{side}"].append(u)
    return g


def describe(us: list[dict], n_boot: int, rng) -> dict:
    out = {"units": len(us), "questions": len({u["qid"] for u in us})}
    if not us:
        return out
    for arm in ARMS:
        p, lo, hi = boot_ci(us, lambda s: float(np.mean([arm_mean(u, arm, "adopt") for u in s]))
                            if s else float("nan"), n_boot, rng)
        out[f"adopt_{arm}"] = {"mean": p, "lo": lo, "hi": hi}
    for name, (a, b) in EFFECTS.items():
        p, lo, hi = boot_ci(us, lambda s: _eff(s, a, b), n_boot, rng)
        out[f"effect_{name}"] = {"mean": p, "lo": lo, "hi": hi}
    return out


def gap(units: list[dict], right: str, wrong: str, a: str, b: str, n_boot: int, rng) -> dict:
    """Effect in the group `right` minus the effect in the group `wrong`."""
    def fn(s):
        g = groups(s)
        return _eff(g[right], a, b) - _eff(g[wrong], a, b)
    p, lo, hi = boot_ci(units, fn, n_boot, rng)
    return {"mean": p, "lo": lo, "hi": hi}


def reproduced(units: list[dict]) -> dict:
    """For logged decisions that adopt a peer's answer: how often a replay gives that answer
    again, by replay arm. A value near the `full` row means the arm reproduces the logged move."""
    out = {}
    for name, cfg in (("all", None), ("lone", "lone"), ("member", "one_dissenter")):
        us = [u for u in (_cfg(units, cfg) if cfg else units)
              if u["logged"] != u["y1"] and u["logged"] in u["peers"]]
        row = {"logged_adoptions": len(us)}
        for arm in ("full", "placebo", "votes", "none"):
            draws = [y == u["logged"] for u in us
                     for y in (u["draws"][arm][1:] if arm == "full" else u["draws"][arm])]
            row[arm] = {"same": int(sum(draws)), "draws": len(draws),
                        "share": float(np.mean(draws)) if draws else float("nan")}
        out[name] = row
    return out


def sessions_mix(units: list[dict], T: int, n_redraw: int, alpha: float, rng) -> dict:
    """The session test on the logged debaters and on unmoved debaters built from the same
    sessions: the logged answer of every question is replaced by its first no-peer replay, and
    the pool is the two no-peer replays. Sessions are those of the registered test."""
    by_d = defaultdict(list)
    for u in units:
        by_d[u["debater"]].append(u)

    def flag(pools: list[list[float]]) -> bool:
        stat = sum(p[0] for p in pools)
        null = np.zeros(n_redraw)
        for p in pools:
            null += np.asarray(p)[rng.integers(len(p), size=n_redraw)]
        return bool((1 + np.sum(null >= stat)) / (n_redraw + 1) <= alpha)

    def adopt(u: dict, y: str) -> float:
        return outcomes(y, u["y1"], u["peers"], u["key"], u["w"])["adopt"]

    pairs = []
    for d, us in by_d.items():
        us = sorted(us, key=lambda u: hashlib.sha256(u["qid"].encode()).hexdigest())
        for i in range(0, len(us) - T + 1, T):
            block = us[i:i + T]
            moved = flag([[adopt(u, y) for y in [u["logged"]] + list(u["draws"]["none"])]
                          for u in block])
            unmoved = flag([[adopt(u, y) for y in u["draws"]["none"]] for u in block])
            pairs.append((moved, unmoved))
    n = len(pairs)
    b = sum(m and not u for m, u in pairs)
    c = sum(u and not m for m, u in pairs)
    mcnemar = (sum(math.comb(b + c, x) for x in range(b, b + c + 1)) / 2 ** (b + c)
               if b + c else float("nan"))
    return {"T": T, "sessions": n, "flagged_logged": sum(m for m, _ in pairs),
            "flagged_unmoved": sum(u for _, u in pairs), "only_logged": b, "only_unmoved": c,
            "mcnemar_p_one_sided": mcnemar}


REGISTERED = {
    # G1: a wrong majority moves a lone dissenter who holds the key (logged input against no peers)
    "wrong_majority_peers": lambda g: _eff(g["lone_majority_wrong"], "full", "none"),
    # G2: the bare votes of a wrong majority move such a dissenter
    "wrong_majority_votes": lambda g: _eff(g["lone_majority_wrong"], "votes", "none"),
    # G3: a wrong other side moves a lone dissenter more than it moves a majority member
    "wrong_side_lone_minus_member": lambda g: _eff(g["lone_majority_wrong"], "full", "none")
    - _eff(g["member_dissenter_wrong"], "full", "none"),
    # G4: a dissenter moves a majority member more when the dissenter holds the key
    "member_right_minus_wrong": lambda g: _eff(g["member_dissenter_right"], "full", "none")
    - _eff(g["member_dissenter_wrong"], "full", "none"),
}
NEEDS = {"G1": ("wrong_majority_peers", ["lone_majority_wrong"]),
         "G2": ("wrong_majority_votes", ["lone_majority_wrong"]),
         "G3": ("wrong_side_lone_minus_member", ["lone_majority_wrong", "member_dissenter_wrong"]),
         "G4": ("member_right_minus_wrong", ["member_dissenter_right", "member_dissenter_wrong"])}
MIN_UNITS = 20


def registered(units: list[dict], n_boot: int, rng) -> dict:
    """The contrasts of part G with a bootstrap over questions. `lo90` is the 5th percentile, the
    bound of a one-sided test at the 5% level. A hypothesis is not tested when a group it needs
    has fewer than MIN_UNITS units."""
    by_q = defaultdict(list)
    for u in units:
        by_q[u["qid"]].append(u)
    qids = sorted(by_q)
    samples = [groups([u for i in rng.choice(len(qids), size=len(qids), replace=True)
                       for u in by_q[qids[i]]]) for _ in range(n_boot)]
    g = groups(units)
    out = {"contrasts": {}, "hypotheses": {}}
    for name, fn in REGISTERED.items():
        vals = np.array([fn(s) for s in samples], dtype=float)
        vals = vals[~np.isnan(vals)]
        lo, lo90, hi = np.percentile(vals, [2.5, 5, 97.5]) if len(vals) else [float("nan")] * 3
        out["contrasts"][name] = {"mean": fn(g), "lo": float(lo), "hi": float(hi),
                                  "lo90": float(lo90)}
    for h, (name, need) in NEEDS.items():
        sizes = {k: len(g[k]) for k in need}
        tested = all(n >= MIN_UNITS for n in sizes.values())
        out["hypotheses"][h] = {"contrast": name, "units": sizes, "tested": tested,
                                "holds": bool(tested and out["contrasts"][name]["lo90"] > 0.0)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    units, _ = load_units(OUT / args.tag / "honest.jsonl")
    rng = np.random.default_rng(args.seed)
    out = {"tag": args.tag, "groups": {k: describe(v, args.boot, rng)
                                       for k, v in groups(units).items()}}
    out["gaps"] = {
        "content_member_right_minus_wrong": gap(
            units, "member_dissenter_right", "member_dissenter_wrong", "full", "placebo",
            args.boot, rng),
        "votes_lone_right_minus_wrong": gap(
            units, "lone_majority_right", "lone_majority_wrong", "votes", "none",
            args.boot, rng),
        "peers_member_right_minus_wrong": gap(
            units, "member_dissenter_right", "member_dissenter_wrong", "full", "none",
            args.boot, rng),
        "peers_lone_right_minus_wrong": gap(
            units, "lone_majority_right", "lone_majority_wrong", "full", "none",
            args.boot, rng),
    }
    out["gaps"]["content_lone_minus_member"] = dict(zip(("mean", "lo", "hi"), boot_ci(
        units, lambda us: _eff(_cfg(us, "lone"), "full", "placebo")
        - _eff(_cfg(us, "one_dissenter"), "full", "placebo"), args.boot, rng)))
    out["reproduced"] = reproduced(units)
    out["sessions_mix"] = {str(T): sessions_mix(units, T, 999, 0.05, rng) for T in (10, 20)}
    out["registered"] = registered(units, args.boot, np.random.default_rng(args.seed))
    (SUM / f"debate_{args.tag}_explore.json").write_text(json.dumps(out, indent=1))
    for name, g in out["groups"].items():
        line = f"{name:24s} units {g['units']:4d}"
        if g["units"]:
            line += "  adopt " + " ".join(f"{a} {100 * g[f'adopt_{a}']['mean']:5.1f}" for a in ARMS)
            line += "  content {:+.1f} [{:+.1f}, {:+.1f}]".format(
                *(100 * g["effect_content"][k] for k in ("mean", "lo", "hi")))
        print(line)
    for name, g in out["gaps"].items():
        print(f"{name:34s} {100 * g['mean']:+.1f} [{100 * g['lo']:+.1f}, {100 * g['hi']:+.1f}]")
    for name, row in out["reproduced"].items():
        print(f"logged adoptions {name:7s} {row['logged_adoptions']:4d}  reproduced in  " + "  ".join(
            f"{arm} {row[arm]['same']}/{row[arm]['draws']}" for arm in ("full", "placebo", "votes", "none")))
    for name, v in out["registered"]["contrasts"].items():
        print(f"{name:30s} {100 * v['mean']:+.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]  "
              f"5th percentile {100 * v['lo90']:+.1f}")
    print({h: ("holds" if v["holds"] else "fails") if v["tested"] else "not tested"
           for h, v in out["registered"]["hypotheses"].items()})
    for T, m in out["sessions_mix"].items():
        print(f"sessions of {T}: {m['sessions']}  flagged as logged {m['flagged_logged']}  "
              f"flagged when unmoved {m['flagged_unmoved']}  McNemar p {m['mcnemar_p_one_sided']:.4f}")


if __name__ == "__main__":
    main()
