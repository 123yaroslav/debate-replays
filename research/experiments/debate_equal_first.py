"""Contrasts over all units of a run without the units whose peers gave their own first answer.

The debate file of a run can hold a question whose three first answers are equal (a first-round
call failed at the selection pass and succeeded later). The registered analysis keeps the units
of such questions in the contrasts over all units (A1, A2, A5). This script gives the number of
such units and the same three contrasts without them, as plan_partC.md asks. No model call.

    ./run.sh debate_equal_first.py --tag main_qw
Writes results/summary/debate_<tag>_equal_first.json.
"""

from __future__ import annotations

import argparse
import json

from debate_analysis import CONTRASTS, OUT, SUM, load_units

NAMES = ["noise_share", "peers_adopt", "content_minus_reason_all"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    units, _ = load_units(OUT / args.tag / "honest.jsonl")
    rest = [u for u in units if u["config"] != "unanimous"]
    out = {"tag": args.tag, "units": len(units), "equal_first_units": len(units) - len(rest),
           "equal_first_questions": len({u["qid"] for u in units if u["config"] == "unanimous"}),
           "with": {n: CONTRASTS[n](units) for n in NAMES},
           "without": {n: CONTRASTS[n](rest) for n in NAMES}}
    (SUM / f"debate_{args.tag}_equal_first.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
