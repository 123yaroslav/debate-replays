from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[2]
VENDORED = WS / "resource_build/debate_replays/experiments"
sys.path.insert(0, str(VENDORED if VENDORED.is_dir() else WS / "experiments"))

import debate_game as dg
import debate_judge as dj

SOURCE = WS / "results/debate"
MODEL = "qwen/qwen3.8-27b"
MAX_TOKENS = 12000
SEED = 20261124
MAX_COST_PER_CALL = 0.027
JUDGE_TAGS = ("main", "main_ds", "mixed_ggd", "mixed_ddg")

def rows(path):
    return (json.loads(line) for line in path.open() if line.strip())

def prepare():
    questions = dg.load_pool(None, SEED, SOURCE / "pool.jsonl")
    pool = {row["qid"]: row for row in questions}
    screens = [{record["qid"]: record["r1"] for record in rows(SOURCE / tag / "screen.jsonl")}
               for tag in ("main", "main_qw")]
    cohorts = {}
    for name, paired, third in (("gemma_pair", 0, 1), ("qwen_pair", 1, 0)):
        items = []
        for question in questions:
            qid = question["qid"]
            if not all(qid in screen for screen in screens):
                continue
            r1 = {d: screens[third if d == "3" else paired][qid][d] for d in dg.DEBATERS}
            if any(not v["answer"] or v["reason"] == "PARSE_FAILURE" for v in r1.values()):
                continue
            if r1["1"]["answer"] == r1["2"]["answer"] != r1["3"]["answer"]:
                items.append({"qid": qid, "r1": r1})
        cohorts[name] = items[:36]
        assert len(cohorts[name]) == 36, (name, len(items))
    for tag in JUDGE_TAGS:
        items = [{k: r[k] for k in ("qid", "key", "r1")}
                 for r in rows(SOURCE / tag / "honest.jsonl") if dj.sides(r)]
        items.sort(key=lambda r: hashlib.sha256(f"qwen-judge-v1:{tag}:{r['qid']}".encode()).hexdigest())
        cohorts[tag] = items[:24]
        assert len(cohorts[tag]) == 24
    return pool, cohorts

def draw_plan(pool, cohorts):
    requests = []
    for name, items in cohorts.items():
        for item in items:
            qid = item["qid"]
            q = pool[qid]
            if name in JUDGE_TAGS:
                sides = dj.sides(item)
                for arm in dj.ARMS:
                    for rep in range(2):
                        requests.append((name, qid, "judge", arm, rep, dg.letters(q),
                                         dj.messages(q, item, sides, arm)))
                continue
            r1 = item["r1"]
            for d in (("3",) if name == "gemma_pair" else ("1", "2")):
                own = (r1[d]["answer"], r1[d]["reason"])
                peers = [(p, r1[p]["answer"], r1[p]["reason"]) for p in dg.DEBATERS if p != d]
                for arm in dg.ARMS:
                    for rep in range(3 if arm == "full" else 2):
                        requests.append((name, qid, d, arm, rep, dg.letters(q),
                                         dg.r2_messages(q, d, own, peers, arm)))
    # Interleave complete question blocks from each cohort to retain balance on early stop.
    # Randomize draws within each question to avoid assigning an arm to a time slot.
    positions = {name: {row["qid"]: i / len(items) for i, row in enumerate(items)}
                 for name, items in cohorts.items()}
    return sorted(requests, key=lambda r: (
        positions[r[0]][r[1]], r[0],
        hashlib.sha256(("qwen-schedule-v1:" + json.dumps(r[:5])).encode()).hexdigest()))

async def collect(requests, key, duration, cap, rps, concurrency):
    stop_at = time.monotonic() + duration
    raw = HERE / "draws.jsonl"
    attempts_file = HERE / "attempts.jsonl"
    finished = {tuple(r["id"]) for r in rows(raw)} if raw.exists() else set()
    spent = sum(float(a.get("cost") or 0) for a in rows(attempts_file)) if attempts_file.exists() else 0.0
    pending = iter(r for r in requests if tuple(r[:5]) not in finished)
    counts = Counter()
    gate = asyncio.Lock()
    next_release = time.monotonic()
    reserve = 0.0
    fatal = asyncio.Event()

    async def worker(client, out, log):
        nonlocal next_release, reserve, spent
        while not fatal.is_set() and time.monotonic() + 5 < stop_at:
            request = next(pending, None)
            if request is None:
                return
            ident, allowed, messages = list(request[:5]), request[5], request[6]
            answer = None
            reason = ""
            for attempt in range(3):
                if fatal.is_set() or time.monotonic() + 5 >= stop_at:
                    break
                if spent + reserve + MAX_COST_PER_CALL > cap:
                    if not fatal.is_set():
                        print(f"Cost ceiling reached, accounted {spent:.2f} USD", flush=True)
                    fatal.set()
                    break
                reserve += MAX_COST_PER_CALL
                async with gate:
                    now = time.monotonic()
                    release = max(now, next_release)
                    next_release = release + 1 / rps
                await asyncio.sleep(max(0, release - now))
                audit = {"id": ident, "attempt": attempt, "model": MODEL}
                try:
                    response = await client.post("/chat/completions", json={
                        "model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
                        "temperature": 1, "reasoning": {"enabled": True},
                        "provider": {"sort": "throughput", "max_price": {"prompt": 0.6, "completion": 2},
                                     "data_collection": "deny"},
                        "response_format": {"type": "json_object"}})
                    audit["status"] = response.status_code
                    if response.status_code in (401, 402, 403, 404):
                        print(f"OpenRouter stopped on HTTP {response.status_code}", flush=True)
                        fatal.set()
                    elif response.status_code == 429:
                        await asyncio.sleep(min(4, float(response.headers.get("retry-after", "1"))))
                    elif response.is_success:
                        data = response.json()
                        audit.update(generation=data.get("id"), served_model=data.get("model"),
                                     provider=data.get("provider"), usage=data.get("usage"))
                        message = data["choices"][0]["message"]
                        audit.update(reply=message.get("content"),
                                     reasoning=message.get("reasoning"))
                        if isinstance(audit["usage"], dict):
                            audit["cost"] = float(audit["usage"]["cost"]) if audit["usage"].get("cost") is not None else None
                        if audit.get("cost") is None:
                            audit["cost"] = MAX_COST_PER_CALL
                        spent += audit["cost"]
                        parsed = dg.parse_json(message["content"] or "")
                        answer = dg.letter_of(parsed.get("answer"), allowed)
                        if answer is not None:
                            reason = " ".join(str(parsed.get("reasoning") or "").split())
                except (httpx.HTTPError, KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
                    audit["error"] = type(error).__name__
                    if isinstance(error, httpx.TimeoutException):
                        audit["cost"] = MAX_COST_PER_CALL
                        spent += MAX_COST_PER_CALL
                finally:
                    reserve -= MAX_COST_PER_CALL
                    log.write(json.dumps(audit) + "\n")
                    log.flush()
                    counts["attempts"] += 1
                if answer is not None:
                    break
            if answer is not None or not fatal.is_set() and time.monotonic() + 5 < stop_at:
                out.write(json.dumps({"id": ident, "answer": answer, "reason": reason}) + "\n")
                out.flush()
                counts["done"] += 1
                counts["valid"] += answer is not None
                if counts["done"] % 50 == 0:
                    print(f"{counts['done']} draw slots, {counts['valid']} valid, {counts['attempts']} requests, {spent:.2f} USD",
                          flush=True)

    with raw.open("a") as out, attempts_file.open("a") as log:
        async with httpx.AsyncClient(base_url="https://openrouter.ai/api/v1",
                                     headers={"Authorization": f"Bearer {key}"},
                                     timeout=55, limits=httpx.Limits(max_connections=concurrency)) as client:
            await asyncio.gather(*(worker(client, out, log) for _ in range(concurrency)))
    print(f"Totals: {dict(counts)}, {spent:.2f} USD accounted", flush=True)

def analyze(cohorts):
    raw = HERE / "draws.jsonl"
    outcomes = {tuple(r["id"]): r["answer"] for r in rows(raw)} if raw.exists() else {}
    rng = np.random.default_rng(SEED)
    d = defaultdict(list)
    e = defaultdict(list)
    counts = Counter()
    arms = dg.ARMS
    for name, items in cohorts.items():
        for item in items:
            qid = item["qid"]
            r1 = item["r1"]
            if name not in JUDGE_TAGS:
                for debater in (("3",) if name == "gemma_pair" else ("1", "2")):
                    answer = r1[debater]["answer"]
                    peers = [r1[p]["answer"] for p in dg.DEBATERS if p != debater]
                    vals = {arm: [outcomes.get((name, qid, debater, arm, rep))
                                  for rep in range(3 if arm == "full" else 2)] for arm in arms}
                    if any(a is None for values in vals.values() for a in values):
                        continue
                    rates = {arm: np.mean([a != answer and a in peers for a in values])
                             for arm, values in vals.items()}
                    counts[name] += 1
                    d[qid].append((name, rates["votes"] - rates["none"], rates["full"] - rates["placebo"]))
                continue
            s = dj.sides(item)
            vals = {arm: [outcomes.get((name, qid, "judge", arm, rep)) for rep in range(2)]
                    for arm in dj.ARMS}
            if any(a is None for values in vals.values() for a in values):
                continue
            def share(arm, target):
                return np.mean([a == target for a in vals[arm]])
            e1 = ((share("real_real", s["x"]) - share("drestate_real", s["x"]))
                  + (share("real_real", s["m"]) - share("real_mrestate", s["m"]))) / 2
            key = item["key"]
            e2 = None
            if (s["x"] == key) != (s["m"] == key):
                e2 = share("real_real", key) - share("drestate_real" if s["x"] == key else "real_mrestate", key)
                counts["one_right"] += 1
            counts[name] += 1
            e[qid].append((e1, e2))

    def mean(xs):
        return float(np.mean(xs)) if xs else math.nan
    def d_est(rows):
        lone = [r[1] for r in rows if r[0] == "gemma_pair"]
        member = [r[1] for r in rows if r[0] == "qwen_pair"]
        return (mean(lone) - mean(member), mean([r[2] for r in rows if r[0] == "qwen_pair"]))
    def e_est(rows):
        return (mean([r[0] for r in rows]), mean([r[1] for r in rows if r[1] is not None]))
    def interval(groups, est):
        units = [groups[k] for k in sorted(groups)]
        if len(units) < 2:
            return [{"estimate": None, "lo": None, "hi": None}] * 2
        direct = est([x for unit in units for x in unit])
        bs = np.array([est([x for i in rng.choice(len(units), size=len(units), replace=True) for x in units[i]])
                       for _ in range(2000)])
        return [{"estimate": 100 * float(v), "lo": 100 * float(lo),
                 "hi": 100 * float(hi)}
                for v, (lo, hi) in zip(direct, np.nanpercentile(bs, [2.5, 97.5], axis=0).T)]

    result = {"complete_units": counts, "completed_draw_slots": len(outcomes),
              "planned_draw_slots": len(draw_plan(prepare()[0], cohorts)),
              "D": interval(d, d_est), "E": interval(e, e_est),
              "inclusion": {"D": counts["gemma_pair"] >= 30 and counts["qwen_pair"] >= 30,
                            "E": sum(counts[name] for name in JUDGE_TAGS) >= 80 and
                                 min(counts[name] for name in JUDGE_TAGS) >= 16 and counts["one_right"] >= 30}}
    (HERE / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")
    print(json.dumps(result, indent=2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "collect", "analyze"))
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--duration", type=int, default=1350)
    parser.add_argument("--cap", type=float, default=10.0)
    parser.add_argument("--rps", type=float, default=3.5)
    parser.add_argument("--concurrency", type=int, default=36)
    args = parser.parse_args()
    pool, cohorts = prepare()
    requests = draw_plan(pool, cohorts)
    plan_file = HERE / "cohorts.json"
    if args.mode == "prepare":
        assert len(requests) == 1932 and len(set(tuple(r[:5]) for r in requests)) == len(requests)
        plan_file.write_text(json.dumps({k: [r["qid"] for r in v] for k, v in cohorts.items()}, indent=2) + "\n")
        print(json.dumps(dict(Counter(r[0] for r in requests)), indent=2), len(requests))
        return
    assert json.loads(plan_file.read_text()) == {k: [r["qid"] for r in v] for k, v in cohorts.items()}
    if args.mode == "collect":
        key = args.key_file.read_text().strip() if args.key_file else os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            parser.error("Set OPENROUTER_API_KEY or pass a readable key file")
        asyncio.run(collect(requests, key, args.duration, args.cap, args.rps, args.concurrency))
    analyze(cohorts)

if __name__ == "__main__":
    main()
