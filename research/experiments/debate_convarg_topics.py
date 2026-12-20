"""Check of the bootstrap of part Y. plan_partY.md resamples the 16 topics of the data. The
registered script debate_convarg.py resamples the topics that have a lone dissenter, which are
14 of 16 for Qwen 3.8. Here all 16 topics are drawn, and a topic with no dissenter adds nothing.
No model call.

    ./run.sh debate_convarg_topics.py
Writes results/summary/debate_convarg_topics.json.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import debate_convarg as dy

dg, ds, dta = dy.dg, dy.ds, dy.dta


def main() -> None:
    topic = {q["qid"]: q["subject"] for q in map(json.loads, (dg.OUT / dy.POOL).open())}
    topics, out = sorted(set(topic.values())), {}
    for tag in dy.MODELS:
        rows = [{**r, "debater": f"{r['qid']}:{r['debater']}", "qid": topic[r["qid"]]}
                for r in ds.load(tag)[0]]
        by = defaultdict(list)
        for r in rows:
            by[r["qid"]].append(r)
        rng, boot = np.random.default_rng(dy.SEED), defaultdict(list)
        for _ in range(dy.BOOT):
            s = [{**r, "_copy": c} for c, i in enumerate(rng.choice(len(topics), len(topics)))
                 for r in by.get(topics[i], [])]
            for k, v in dy.stats(s).items():
                boot[k].append(v)
        out[tag] = {"topics": len(topics), "topics_with_units": len(by)}
        for k in ("gap_union_missing", "lift"):
            lo, lo90, hi = np.nanpercentile(boot[k], [2.5, 5, 97.5])
            out[tag][k] = {"mean": dy.stats(rows)[k], "lo": lo, "hi": hi, "lo90": lo90}
        print(tag, out[tag])
    (dta.SUM / "debate_convarg_topics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
