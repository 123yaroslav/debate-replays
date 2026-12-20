"""Exploratory collection from saved inputs. Original workspace is read-only."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VENDORED = ROOT / "resource_build/debate_replays/experiments"
sys.path.insert(0, str(VENDORED if VENDORED.is_dir() else ROOT / "experiments"))

import debate_followup as follow
import debate_followup_analysis2 as follow_analysis
import debate_game as game
import debate_reasons_analysis2 as reasons
import debate_trace as trace
import debate_trace_analysis as trace_analysis
import debate_trace_label as trace_label

RAW = ROOT / "results/debate"
game.OUT = reasons.OUT = trace_analysis.OUT = RAW
MODELS = {
    "adaption/gemma-4-31b-it": "google/gemma-4-31b-it",
    "adaption/deepseek-v4-flash": "deepseek/deepseek-v4-flash",
    "adaption/qwen3.8-27b": "qwen/qwen3.8-27b",
}
TOKEN_PRICES = {
    "google/gemma-4-31b-it": (0.20, 0.40),
    "deepseek/deepseek-v4-flash": (0.09, 0.18),
    "qwen/qwen3.8-27b": (0.035, 1.50),
}
GEMMA = MODELS["adaption/gemma-4-31b-it"]
STORED_TAGS = ("main", "main_ds", "main_qw", "mixed_ggd", "mixed_ddg", "long")
FRESH_TAGS = ("main_ds", "main_qw")
PATH = Path(__file__).resolve().parent
KEY_FIELDS = ("tag", "qid", "debater", "arm", "sample", "probe", "kind")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def metadata(tag, name):
    return json.loads((RAW / tag / name).read_text())


def qmap(meta):
    return trace.load_questions(meta.get("pool", "pool.jsonl"))


def job(kind, tag, row, messages, temperature, max_tokens, probe=None, reasoning=None):
    return {
        "kind": kind, "tag": tag, "qid": row["qid"], "debater": row["debater"],
        "sample": row["sample"] if "sample" in row else row["draw"], "arm": row["arm"],
        "peer_answer": row.get("peers", [None])[0], "probe": probe,
        "model": MODELS[row["model"]], "messages": messages, "temperature": temperature,
        "max_tokens": max_tokens, "reasoning": reasoning,
    }


def select(stages):
    jobs = []
    if "followup" in stages or "replay" in stages:
        for tag in STORED_TAGS:
            if "replay" not in stages and tag != "long":
                continue
            m = metadata(tag, "honest_meta.json")
            questions = qmap(m)
            recs = {r["qid"]: r for r in read(RAW / tag / "honest.jsonl")}
            limits = m["max_tokens"]
            for row in reasons.load([tag]):
                if row["position"] != "lone":
                    continue
                max_tokens = limits[row["model"]] if isinstance(limits, dict) else limits
                q = questions[row["qid"]]
                rec = recs[row["qid"]]
                if tag == "long" and "followup" in stages and row["arm"] == "votes" and follow.wanted(row):
                    for probe in follow.PROBES:
                        messages = follow.conversation(q, rec, row, probe)
                        jobs.append(job("followup", tag, row, messages, m["temperature"],
                                        max_tokens, probe, False))
                if "replay" in stages and row["arm"] == "votes":
                    u = {"debater": row["debater"], "r1": rec["r1"]}
                    messages = trace.r2_input(q, u, row["arm"])
                    # The original Gemma API did not return a trace. This is an explicitly
                    # thinking-enabled exploratory re-run, with room for its trace and answer.
                    if MODELS[row["model"]] == GEMMA:
                        max_tokens = 4000
                    out = job("replay", tag, row, messages, m["temperature"], max_tokens,
                              reasoning=True)
                    out["allowed"] = game.letters(q)
                    jobs.append(out)
    if "followup" in stages:
        for tag in FRESH_TAGS:
            data_meta = metadata(tag, "trace_draws_meta.json")
            units, source_meta = trace.lone_units(tag, data_meta["units_from"])
            by_unit = {(r["qid"], r["debater"]): r for r in units}
            questions = qmap(source_meta)
            rows, _ = trace_analysis.load_tag(tag)
            for row in rows:
                if not row["adopt"] or row["arm"] != "votes":
                    continue
                u = by_unit[(row["qid"], row["debater"])]
                prompts = trace.r2_input(questions[row["qid"]], u, row["arm"])
                assistant = json.dumps({"reasoning": row["reason"], "answer": row["answer"]})
                for probe in trace.PROBES:
                    ask = trace.HEAD.format(new=row["answer"], old=row["y1"]) + trace.PROBES[probe]
                    messages = prompts + [{"role": "assistant", "content": assistant},
                                          {"role": "user", "content": ask}]
                    jobs.append(job("followup", tag, row, messages, data_meta["temperature"],
                                    data_meta["max_tokens"], probe, True))
    if "label" in stages:
        for row in unique(read(PATH / "replay.jsonl")):
            if row.get("answer") != row["peer_answer"] or not row.get("trace") or not row.get("reason"):
                continue
            for kind in ("trace", "reason"):
                picked = job("label", row["tag"], {**row, "model": "adaption/gemma-4-31b-it"},
                             trace_label.messages(kind, row[kind]), 0.0, 4000, kind, False)
                jobs.append(picked)
    return sorted(jobs, key=lambda j: j["kind"] != "followup")


def parse(item, payload):
    choices = payload.get("choices") or []
    if not choices:
        return {}
    message = choices[0]["message"]
    content = message.get("content") or ""
    text = " ".join(content.split())
    details = message.get("reasoning_details") or []
    if details:
        reasoning = "\n".join(d.get("text") or "" for d in details
                              if d.get("type") == "reasoning.text")
    else:
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    reasoning = reasoning.strip()
    if reasoning.upper() in ("REDACTED", "[REDACTED]", "<REDACTED>"):
        reasoning = ""
    if item["kind"] == "followup" and item["probe"] == "open":
        return {"text": text, "part": None} if text else {}
    try:
        result = game.parse_json(content)
    except (ValueError, KeyError, TypeError, AttributeError):
        return {}
    if item["kind"] == "followup":
        word = str(result.get("part", "")).strip().upper()
        if word.startswith(("YES", "NO")):
            return {"text": " ".join(str(result.get("why", "")).split()),
                    "part": word.startswith("YES")}
    elif item["kind"] == "replay":
        answer = game.letter_of(result.get("answer"), item["allowed"])
        if answer is not None:
            return {"answer": answer,
                    "reason": " ".join(str(result.get("reasoning", "")).split()),
                    "trace": reasoning,
                    "reasoning_tokens": ((payload.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")}
    else:
        label = str(result.get("label", "")).strip().upper()
        if label in trace_label.LABELS:
            return {"label": label, "quote": " ".join(str(result.get("quote", "")).split())}
    return {}


class Collector:
    def __init__(self, options, client):
        self.options, self.client = options, client
        self.pace = asyncio.Lock()
        self.next_request = 0.0
        self.spent = sum(float(r.get("cost") or 0) for r in read(PATH / "spend.jsonl"))
        self.reserved = 0.0
        self.done = 0
        self.stopped = asyncio.Event()
        self.stop_reason = None

    def stop(self, reason):
        self.stop_reason = reason
        self.stopped.set()

    async def request(self, job, attempt):
        body = {k: job[k] for k in ("model", "messages", "temperature", "max_tokens")}
        body["provider"] = {"sort": "price", "data_collection": "deny"}
        if job["reasoning"] is not None:
            body["reasoning"] = {"enabled": job["reasoning"], "exclude": job["kind"] != "replay"}
        if job["kind"] == "label":
            body["reasoning"] = {"enabled": False, "exclude": True}
        body["usage"] = {"include": True}
        input_rate, output_rate = TOKEN_PRICES[job["model"]]
        estimate = (sum(len(m["content"].encode()) for m in job["messages"]) * input_rate
                    + job["max_tokens"] * output_rate) / 1_000_000
        while self.spent + self.reserved + estimate > self.options.max_cost:
            if self.spent + estimate > self.options.max_cost:
                self.stop("local budget")
                return {}
            if self.stopped.is_set():
                return {}
            await asyncio.sleep(0.1)
        self.reserved += estimate
        try:
            async with self.pace:
                wait = max(0, self.next_request - time.monotonic())
                self.next_request = max(time.monotonic(), self.next_request) + 60 / self.options.rpm
            await asyncio.sleep(wait)
            if self.stopped.is_set():
                return {}
            response = await self.client.post("https://openrouter.ai/api/v1/chat/completions", json=body)
        except httpx.RequestError:
            return {}
        finally:
            self.reserved -= estimate
        if response.status_code in (401, 402, 403):
            self.stop(f"HTTP {response.status_code}")
            return {}
        if response.status_code == 429:
            delay = response.headers.get("Retry-After", "4")
            await asyncio.sleep(min(30, max(1, int(delay))) if delay.isdigit() else 4)
            return {}
        if response.is_error:
            try:
                code = (response.json().get("error") or {}).get("code")
            except ValueError:
                code = None
            return {"http_error": response.status_code, "provider_error_code": code}
        payload = response.json()
        usage = payload.get("usage") or {}
        cost = usage.get("cost")
        if cost is None:
            cost = (usage.get("prompt_tokens", 0) * input_rate +
                    usage.get("completion_tokens", 0) * output_rate) / 1_000_000
        self.spent += float(cost)
        info = {"id": payload.get("id"), "provider": payload.get("provider"),
                "returned_model": payload.get("model"), "cost": cost, "usage": usage,
                "attempt": attempt, **{k:job[k] for k in KEY_FIELDS}, "model": job["model"]}
        with (PATH / "spend.jsonl").open("a") as stream:
            stream.write(json.dumps(info, ensure_ascii=False) + "\n")
        return payload

    async def collect_one(self, job, stream):
        info = {k: v for k, v in job.items() if k != "messages"}
        for attempt in range(1, game.MAX_ATTEMPTS + 1):
            if self.stopped.is_set():
                return
            payload = await self.request(job, attempt)
            if payload.get("http_error") is not None:
                info["http_error"] = payload["http_error"]
                info["provider_error_code"] = payload.get("provider_error_code")
                break
            parsed = parse(job, payload)
            if parsed:
                info.update(parsed, attempt=attempt, provider=payload.get("provider"),
                            returned_model=payload.get("model"))
                break
        if self.stopped.is_set():
            return
        stream.write(json.dumps(info, ensure_ascii=False) + "\n")
        stream.flush()
        self.done += 1
        if self.done % 50 == 0:
            print(f"{self.done} jobs, ${self.spent:.4f}", flush=True)


def key(r):
    return tuple(r.get(k) for k in KEY_FIELDS)


def unique(rows):
    """Keep the first terminal record; later retries cannot change failed outcomes."""
    seen = {}
    for row in rows:
        seen.setdefault(key(row), row)
    return seen.values()


async def run(jobs, options, token):
    headers = {"Authorization": f"Bearer {token}"}
    timeout = httpx.Timeout(60, connect=12)
    async with httpx.AsyncClient(headers=headers, timeout=timeout,
                                 limits=httpx.Limits(max_connections=options.concurrency)) as client:
        collector = Collector(options, client)
        streams, existing = {}, set()
        for kind in {j["kind"] for j in jobs}:
            output = PATH / f"{kind}.jsonl"
            # Recorded terminal failures remain missing. A second invocation only resumes
            # work that lacked a terminal record when the first invocation stopped.
            existing.update(key(r) for r in read(output))
            streams[kind] = output.open("a")
        queue = iter([j for j in jobs if key(j) not in existing])

        async def worker():
            while not collector.stopped.is_set():
                current = next(queue, None)
                if current is None:
                    return
                try:
                    await collector.collect_one(current, streams[current["kind"]])
                except (ValueError, TypeError, KeyError) as error:
                    print(f"Bad response for {key(current)}: {type(error).__name__}", flush=True)

        workers = [asyncio.create_task(worker()) for _ in range(options.concurrency)]
        try:
            await asyncio.wait_for(asyncio.gather(*workers), timeout=options.seconds)
        except asyncio.TimeoutError:
            collector.stop("time limit")
        finally:
            for stream in streams.values():
                stream.close()
        print(f"Done {collector.done}, prior completed {len(existing)}, cost ${collector.spent:.4f}, "
              f"stop {collector.stop_reason}", flush=True)


def proportion(observed):
    """Question-cluster percentile intervals, with the original analyses’ seed."""
    grouped = defaultdict(list)
    for qid, hit in observed:
        grouped[qid].append(bool(hit))
    if not grouped:
        return {"n": 0, "yes": 0, "rate": None, "ci95": None}
    keys = sorted(grouped)
    successes = np.array([sum(grouped[qid]) for qid in keys])
    counts = np.array([len(grouped[qid]) for qid in keys])
    sample = np.random.default_rng(20261124).integers(len(keys), size=(2000, len(keys)))
    ratios = successes[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return {"n": int(counts.sum()), "yes": int(successes.sum()),
            "rate": float(successes.sum() / counts.sum()),
            "ci95": np.percentile(ratios, [2.5, 97.5]).tolist()}


def label_summary(kind, tag, rows):
    pairs = {}
    for r in rows:
        pairs.setdefault(key(r)[:5], {})[r["probe"]] = r.get("label")
    paired = [(k[1], v) for k, v in pairs.items() if v.get("trace") and v.get("reason")]
    return {"kind": kind, "tag": tag, "attempted": len(rows), "paired_labels": len(paired),
            "trace_mentions": proportion((qid, v["trace"] != "ABSENT") for qid, v in paired),
            "stated_mentions": proportion((qid, v["reason"] != "ABSENT") for qid, v in paired)}


def summarize():
    groups, replay_models, replay_for_label = {}, {}, set()
    for kind in ("followup", "replay", "label"):
        for r in unique(read(PATH / f"{kind}.jsonl")):
            if kind == "label" and key(r)[:5] not in replay_for_label:
                continue
            groups.setdefault((kind, r["tag"]), []).append(r)
            if kind == "replay":
                k = key(r)[:5]
                replay_models[k] = r["model"]
                if r.get("trace") and r.get("reason") and r.get("answer") == r["peer_answer"]:
                    replay_for_label.add(k)
            if kind == "label" and r["tag"].startswith("mixed_"):
                debater = replay_models.get(key(r)[:5])
                if debater:
                    groups.setdefault(("mixed_pooled_label", debater), []).append(r)
    reports = []
    for (kind, tag), rows in sorted(groups.items()):
        out = {"kind": kind, "tag": tag, "attempted": len(rows)}
        if kind == "followup":
            for probe in follow.PROBES:
                wanted = [r for r in rows if r["arm"] == "votes" and r["probe"] == probe]
                observed = [r for r in wanted if "text" in r]
                metrics = proportion((r["qid"], follow_analysis.social(r["text"])
                                      if probe == "open" else r["part"]) for r in observed)
                out[probe] = {"target_completed": len(wanted), **metrics}
        elif kind == "replay":
            out["parsed"] = sum("answer" in r for r in rows)
            out["adoptions"] = sum(r.get("answer") == r["peer_answer"] for r in rows)
            out["exported_traces"] = sum(bool(r.get("trace")) for r in rows)
            out["adopting_with_trace"] = sum(r.get("answer") == r["peer_answer"] and bool(r.get("trace"))
                                              for r in rows)
            out["providers"] = dict(Counter(r.get("provider") or "missing" for r in rows))
            out["models"] = dict(Counter(r["model"] for r in rows))
        else:
            out = label_summary(kind, tag, rows)
        reports.append(out)
    print(json.dumps(reports, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("all", "followup", "replay", "label", "summary"), required=True)
    p.add_argument("--live", action="store_true")
    p.add_argument("--max-cost", type=float)
    p.add_argument("--rpm", type=int, default=240)
    p.add_argument("--concurrency", type=int, default=50)
    p.add_argument("--seconds", type=int, default=1350)
    p.add_argument("--pilot-per-group", type=int)
    args = p.parse_args()
    if args.stage == "summary":
        summarize()
        return
    if args.live:
        stage_lock = (PATH / f"{args.stage}.lock").open("a")
        fcntl.flock(stage_lock, fcntl.LOCK_EX)
    jobs = select(("followup", "replay") if args.stage == "all" else (args.stage,))
    if args.pilot_per_group is not None:
        selected = []
        counts = Counter()
        for j in jobs:
            group = (j["kind"], j["tag"], j["arm"], j["probe"])
            if counts[group] < args.pilot_per_group:
                selected.append(j)
                counts[group] += 1
        jobs = selected
    for detail, count in sorted(Counter((j["kind"], j["tag"], j["model"]) for j in jobs).items()):
        print(*detail, count)
    print("total", len(jobs), flush=True)
    if not args.live:
        return
    token = os.environ.get("OPENROUTER_API_KEY")
    if not token or not args.max_cost or args.max_cost <= 0:
        p.error("--live requires OPENROUTER_API_KEY and a positive --max-cost")
    budget_file = PATH / "budget_limit"
    if budget_file.exists():
        args.max_cost = min(args.max_cost, float(budget_file.read_text().strip()))
    deadline_file = PATH / f"{args.stage}.deadline"
    if deadline_file.exists():
        cutoff = datetime.fromisoformat(deadline_file.read_text().strip()).timestamp()
        remaining = cutoff - time.time()
        if remaining <= 0:
            print("Deadline reached before this stage", flush=True)
            return
        args.seconds = min(args.seconds, remaining)
    asyncio.run(run(jobs, args, token))


if __name__ == "__main__":
    main()
