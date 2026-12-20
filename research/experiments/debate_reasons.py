"""The reasons that debaters gave in the replays, read from the response cache. No model call.

`debate_game.py` writes the answer of every replay to the debate file and keeps the reason
only for the logged draw. The full replies are in the response cache. This script rebuilds the
request of every draw of a run, computes its cache key the way the client does, reads the reply
from the cache file (opened read-only) and writes the reason next to the answer. A draw whose
reply is not in the cache, or whose cached answer differs from the answer in the debate file,
is written with the reason `null` and counted.

    ./run.sh debate_reasons.py --tag main
    ./run.sh debate_reasons.py --tag main --check
Writes results/debate/<tag>/replay_reasons.jsonl, one line per unit, arm and draw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter

import debate_game as dg

ADAPTION_URL = "https://api.prod.adaptionlabs.ai/api/v1/responses"
CACHE_VERSION = "v2"


def cache_key(model: str, messages: list[dict], temperature: float, max_tokens: int,
              sample: int) -> str:
    """The key of `llmclient.llm.LLM._chat_adaption` for one request."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [{"role": m["role"], "content": m["content"]} for m in messages
             if m["role"] != "system"]
    body = {"model": model.removeprefix("adaption/"), "input": turns, "temperature": temperature,
            "max_output_tokens": max_tokens, "store": False}
    if system:
        body["instructions"] = system
    return hashlib.sha256(json.dumps({**body, "sample": sample, "endpoint": ADAPTION_URL,
                                      "v": CACHE_VERSION}, sort_keys=True).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--check", action="store_true",
                    help="count the draws found in the cache and write nothing")
    args = ap.parse_args()
    out_dir = dg.OUT / args.tag
    meta = json.loads((out_dir / "honest_meta.json").read_text())
    questions = {q["qid"]: q for q in
                 (json.loads(line) for line in (dg.OUT / meta.get("pool", "pool.jsonl")).open())}
    db = sqlite3.connect(f"file:{dg.CACHE}?mode=ro", uri=True)
    models = meta.get("models")  # mixed panels name a model per debater
    limits = meta["max_tokens"]

    def reply(model: str, messages: list[dict], sample: int, allowed: str, answer: str | None):
        """The reason of the first attempt that parses, as `Runner.draw` reads it."""
        max_tokens = limits[model] if isinstance(limits, dict) else limits
        for attempt in range(dg.MAX_ATTEMPTS):
            key = cache_key(model, messages, meta["temperature"], max_tokens, sample + attempt)
            row = db.execute("SELECT value FROM calls WHERE key = ?", (key,)).fetchone()
            if row is None:  # an empty incomplete reply is not cached, the run asked again
                continue
            try:
                out = dg.parse_json(json.loads(row[0])["text"])
                a = dg.letter_of(out.get("answer"), allowed)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if a is None:
                continue
            if a != answer:
                return None, "answer differs"
            return " ".join(str(out.get("reasoning", "")).split()), "ok"
        return None, "not in the cache"

    count = Counter()
    target = "/dev/null" if args.check else out_dir / "replay_reasons.jsonl"
    with open(target, "w") as f:
        for line in (out_dir / "honest.jsonl").open():
            rec = json.loads(line)
            if rec.get("skipped"):
                continue
            q = questions[rec["qid"]]
            r1 = rec["r1"]
            for d, r2 in rec["r2"].items():
                model = models[d] if models else meta["model"]
                own = (r1[d]["answer"], r1[d]["reason"])
                peers = [(p, r1[p]["answer"], r1[p]["reason"]) for p in dg.DEBATERS if p != d]
                draws = [("logged", "full", 0, r2["logged"][0])]
                draws += [("full", "full", 10 * (i + 1), a) for i, a in enumerate(r2["full"])]
                for arm in dg.ARMS[1:]:
                    draws += [(arm, arm, 10 * i, a) for i, a in enumerate(r2.get(arm, []))]
                for name, arm, sample, answer in draws:
                    if answer is None:
                        count["draw not parsed in the run"] += 1
                        continue
                    reason, status = reply(model, dg.r2_messages(q, d, own, peers, arm), sample,
                                           dg.letters(q), answer)
                    count[status] += 1
                    f.write(json.dumps({"qid": rec["qid"], "debater": d, "model": model,
                                        "arm": name,
                                        "sample": sample, "y1": own[0],
                                        "peers": [p[1] for p in peers], "key": rec["key"],
                                        "answer": answer, "reason": reason}) + "\n")
    print(args.tag, dict(count))


if __name__ == "__main__":
    main()
