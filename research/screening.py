"""Extract the screening totals used by the paper from a local review archive.

Usage: python3 screening.py path/to/debate_replays > screening.json
This optional step reads the archive and writes aggregate counts to stdout.
"""
import json
import sys
from pathlib import Path


def summarize(root):
    debate = root / "results/debate"
    summary = {}
    for tag in ("main", "main_ds", "main_qw"):
        questions = parsed = disagree = 0
        with (debate / tag / "screen.jsonl").open(encoding="utf-8") as rows:
            for line in rows:
                questions += 1
                replies = json.loads(line)["r1"].values()
                votes = [reply["answer"] for reply in replies]
                if None not in votes:
                    parsed += 1
                    disagree += len(set(votes)) > 1
        meta = json.loads((debate / tag / "honest_meta.json").read_text())
        summary[tag] = dict(screen_questions=questions, screen_parsed=parsed,
                            screen_disagree=disagree, debated=meta["questions"])
    union = {}
    for tag in ("main_glmf", "main_glm", "main_q35"):
        with (debate / tag / "screen_trace.jsonl").open(encoding="utf-8") as rows:
            union[tag] = {json.loads(line)["qid"] for line in rows}
    if not union["main_glmf"] == union["main_glm"] == union["main_q35"]:
        raise ValueError("The three additional models used different question sets.")
    summary["union_questions"] = len(union["main_glmf"])
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
