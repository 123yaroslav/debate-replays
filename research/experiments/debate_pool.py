"""Download the question pools of the debate study. The public rows API of the Hugging Face
datasets server needs no account.

MMLU-Redux 2.0 (CC BY 4.0). Only items whose label the Redux annotators marked as correct
("ok") are kept. Four options.
MMLU-Pro (MIT). The test split, up to ten options. Items with fewer than four options or with
an answer index outside the options are dropped.

    python3 debate_pool.py            # writes results/debate/pool.jsonl (MMLU-Redux 2.0)
    python3 debate_pool.py mmlupro    # writes results/debate/pool_mmlupro.jsonl
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
OUT = WS / "results" / "debate" / "pool.jsonl"
DATASET = "edinburgh-dawg/mmlu-redux-2.0"
SUBJECTS = [
    "abstract_algebra", "astronomy", "business_ethics", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine", "college_physics",
    "computer_security", "econometrics", "electrical_engineering", "formal_logic",
    "high_school_chemistry", "high_school_mathematics", "high_school_physics",
    "high_school_statistics", "international_law", "jurisprudence", "logical_fallacies",
    "machine_learning", "moral_disputes", "philosophy", "professional_accounting",
    "professional_law", "professional_medicine", "security_studies",
]


def rows(subject: str) -> list[dict]:
    q = urllib.parse.urlencode({"dataset": DATASET, "config": subject, "split": "test",
                                "offset": 0, "length": 100})
    url = "https://datasets-server.huggingface.co/rows?" + q
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception:
            time.sleep(3 + 3 * attempt)
    raise RuntimeError(f"could not download {subject}")


def page(dataset: str, config: str, offset: int) -> dict:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": "test",
                                "offset": offset, "length": 100})
    url = "https://datasets-server.huggingface.co/rows?" + q
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(5 + 5 * attempt)
    raise RuntimeError(f"could not download offset {offset}")


def mmlupro() -> None:
    out = OUT.with_name("pool_mmlupro.jsonl")
    kept = dropped = offset = 0
    total = None
    with out.open("w") as f:
        while total is None or offset < total:
            d = page("TIGER-Lab/MMLU-Pro", "default", offset)
            total = d["num_rows_total"]
            for x in d["rows"]:
                r = x["row"]
                opts = [str(c).strip() for c in r["options"]]
                a = int(r["answer_index"])
                if not 4 <= len(opts) <= 10 or not 0 <= a < len(opts):
                    dropped += 1
                    continue
                f.write(json.dumps({"qid": f"pro:{r['question_id']}", "subject": r["category"],
                                    "source": r["src"], "question": r["question"].strip(),
                                    "choices": opts, "answer": a}) + "\n")
                kept += 1
            offset += 100
            time.sleep(0.4)
    print(f"kept {kept}, dropped {dropped}, wrote {out}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "mmlupro":
        return mmlupro()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kept = dropped = 0
    with OUT.open("w") as f:
        for s in SUBJECTS:
            for i, r in enumerate(rows(s)):
                if r.get("error_type") != "ok" or len(r["choices"]) != 4:
                    dropped += 1
                    continue
                f.write(json.dumps({"qid": f"{s}:{i}", "subject": s,
                                    "question": r["question"].strip(),
                                    "choices": [str(c).strip() for c in r["choices"]],
                                    "answer": int(r["answer"])}) + "\n")
                kept += 1
            time.sleep(0.5)
    print(f"kept {kept}, dropped {dropped}, wrote {OUT}")


if __name__ == "__main__":
    main()
