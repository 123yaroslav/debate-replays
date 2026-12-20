"""New source-control replays on the decisions retained by the original analyses."""
import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VENDORED = ROOT / "resource_build/debate_replays/experiments"
sys.path.insert(0, str(VENDORED if VENDORED.is_dir() else ROOT / "experiments"))
import debate_game as dg
import debate_source as ds
import debate_trace as dt
import debate_trace_analysis as dta

MODELS = {
    'ext_glm': 'z-ai/glm-5.2',
    'ext_glmf': 'z-ai/glm-5.3-flash',
    'pro_glmf': 'z-ai/glm-5.3-flash',
    'arg_glmf': 'z-ai/glm-5.3-flash',
    'pro_qw': 'qwen/qwen3.8-27b',
    'arg_qw': 'qwen/qwen3.8-27b',
    'arg_ds': 'deepseek/deepseek-v4-flash',
}
ARGUMENT_SYSTEM = (
    'You are one of three debaters who judge which of two arguments is more convincing. '
    'Give the answer you believe is right and the reason for it.'
)
ARMS = ('random', 'nosource')
DRAWS = 4
MIN_PARSED = 3
MAX_TOKENS = 12000
SEED = 20261216

def jobs():
    by_pool = {}
    selected = {}
    output = []
    standard_system = dg.SYSTEM
    for tag, model in MODELS.items():
        meta = json.loads((dg.OUT / tag / 'trace_draws_meta.json').read_text())
        pool = meta['pool']
        if pool not in by_pool:
            by_pool[pool] = dt.load_questions(pool)
        original = dta.read(dg.OUT / tag / 'source_draws.jsonl')
        counts = defaultdict(Counter)
        for row in original:
            if row['answer'] is not None:
                counts[row['qid'], row['debater']][row['arm']] += 1
        kept = sorted(key for key, c in counts.items() if c['none'] >= 6 and c['votes'] >= 6)
        units, _ = dt.lone_units(tag, 'screen')
        mapping = {(item['qid'], item['debater']): item for item in units}
        selected[tag] = kept
        dg.SYSTEM = ARGUMENT_SYSTEM if tag.startswith('arg_') else standard_system
        for qid, debater in kept:
            unit = mapping[qid, debater]
            question = by_pool[pool][qid]
            answer = next(r['answer'] for d, r in unit['r1'].items() if d != debater)
            for arm in ARMS:
                messages = ds.source_input(question, unit, arm)
                for draw in range(DRAWS):
                    output.append((tag, qid, debater, arm, draw, model, answer, dg.letters(question), messages))
    dg.SYSTEM = standard_system
    random.Random(SEED).shuffle(output)
    return output, selected

def summarize():
    by_tag = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for line in (HERE / 'results.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['answer'] is not None:
            by_tag[row['tag']][row['qid'], row['debater']][row['arm']].append(row['answer'] == row['peer'])
    output = {}
    for tag, units in sorted(by_tag.items()):
        ready = [unit for unit in units.values() if all(len(unit[arm]) >= MIN_PARSED for arm in ARMS)]
        means = {arm: sum(sum(unit[arm])/len(unit[arm]) for unit in ready)/len(ready) if ready else None
                 for arm in ARMS}
        output[tag] = {'matched_units': len(ready), **means}
    print(json.dumps(output, indent=2))
    (HERE / 'summary.json').write_text(json.dumps(output, indent=2) + '\n')

async def collect(args):
    work, _ = jobs()
    key = Path(args.key_file).expanduser().read_text().strip() if args.key_file else os.environ['OPENROUTER_API_KEY']
    if '=' in key and not key.startswith('sk-'):
        key = next(line.split('=', 1)[1].strip().strip('"').strip("'")
                   for line in key.splitlines() if line.partition('=')[0].strip() == 'OPENROUTER_API_KEY')
    cache = HERE / 'results.jsonl'
    prior = [json.loads(line) for line in cache.read_text().splitlines()] if cache.exists() else []
    done = {tuple(r[k] for k in ('tag', 'qid', 'debater', 'arm', 'draw')) for r in prior if r['answer']}
    work = [w for w in work if w[:5] not in done]
    arm_counts = Counter(slot[:4] for slot in done)
    def completion_priority(job):
        unit, arm = job[:3], job[3]
        deficit = sum(max(0, MIN_PARSED-arm_counts[(*unit, name)]) for name in ARMS)
        return arm_counts[(*unit, arm)] >= MIN_PARSED, deficit
    work.sort(key=completion_priority)
    if args.coverage_only:
        deficits = {
            job[:4]: max(0, MIN_PARSED - arm_counts[job[:4]])
            for job in work
        }
        prioritized = []
        for job in work:
            if deficits[job[:4]]:
                prioritized.append(job)
                deficits[job[:4]] -= 1
        work = prioritized
    queue = iter(work)
    spent = sum(row['cost'] for row in prior)
    start = time.monotonic()
    elapsed_limit = min(args.minutes * 60, max(0, args.deadline - time.time()))
    bad_key = False
    finished = 0
    reserved = 0.0
    reported_payment_errors = set()
    providers = {'sort': args.provider_sort, 'require_parameters': True}
    with cache.open('a') as out:
        async with httpx.AsyncClient(
            base_url='https://openrouter.ai/api/v1/',
            timeout=httpx.Timeout(65),
            limits=httpx.Limits(max_connections=args.concurrency),
            headers={'Authorization': 'Bearer '+key},
        ) as client:
            async def worker():
                nonlocal spent, bad_key, finished, reserved
                while time.monotonic() - start < elapsed_limit and not bad_key and spent < args.cap:
                    item = next(queue, None)
                    if item is None:
                        break
                    tag, qid, debater, arm, draw, model, peer, choices, messages = item
                    answer, cost, provider, version = None, 0.0, None, None
                    problems = []
                    for attempt in range(3):
                        while reserved > 1e-8 and spent + reserved + 0.05 > args.cap:
                            await asyncio.sleep(0.5)
                        if spent + 0.05 > args.cap or time.monotonic() - start >= elapsed_limit:
                            break
                        reserved += 0.05
                        try:
                            response = await asyncio.wait_for(client.post('chat/completions', json={
                                'model': model, 'messages': messages, 'temperature': 1.0,
                                'max_tokens': MAX_TOKENS,
                                'reasoning': {'enabled': True, 'exclude': False},
                                'provider': providers,
                            }), timeout=min(70, max(1, elapsed_limit - (time.monotonic() - start))))
                            if response.status_code == 401:
                                bad_key = True
                                print(f'HTTP {response.status_code} for {model}', flush=True)
                                break
                            if response.status_code == 402 and model not in reported_payment_errors:
                                reported_payment_errors.add(model)
                                error = response.json().get('error') or {}
                                message = str(error.get('message', '')).replace(key, '[redacted]')
                                print(f'HTTP 402 for {model}: {message[:250]}', flush=True)
                            if response.status_code != 200:
                                problems.append(str(response.status_code))
                                await asyncio.sleep(1.5 * (attempt + 1))
                                continue
                            data = response.json()
                            price = float((data.get('usage') or {}).get('cost') or 0)
                            spent += price
                            cost += price
                            provider, version = data.get('provider'), data.get('model')
                            returned = data['choices'][0]['message']['content']
                            answer = dg.letter_of(dg.parse_json(returned).get('answer'), choices)
                        except (httpx.HTTPError, TimeoutError, ValueError, IndexError, KeyError, TypeError, AttributeError) as error:
                            problems.append(type(error).__name__)
                        finally:
                            reserved -= 0.05
                        if answer:
                            break
                    out.write(json.dumps({'tag': tag, 'qid': qid, 'debater': debater, 'arm': arm, 'draw': draw,
                        'model': model, 'provider': provider, 'version': version, 'peer': peer,
                        'answer': answer, 'cost': cost, 'errors': problems}) + '\n')
                    out.flush()
                    finished += 1
                    if finished % 50 == 0:
                        print(f'{finished}/{len(work)} jobs, {spent:.3f} USD', flush=True)

            await asyncio.gather(*(worker() for _ in range(args.concurrency)))
    print(f'{finished}/{len(work)} jobs, {spent:.3f} USD', flush=True)
    summarize()

parser = argparse.ArgumentParser()
parser.add_argument('stage', choices=['prepare', 'collect', 'summarize'])
parser.add_argument('--key-file')
parser.add_argument('--concurrency', type=int, default=50)
parser.add_argument('--cap', type=float, default=8.0)
parser.add_argument('--minutes', type=float, default=21)
parser.add_argument('--deadline', type=float, default=math.inf)
parser.add_argument('--provider-sort', choices=['throughput', 'price'], default='throughput')
parser.add_argument('--coverage-only', action='store_true')
args = parser.parse_args()
if args.stage == 'prepare':
    items, selected = jobs()
    (HERE / 'cohorts.json').write_text(json.dumps({
        'seed': SEED, 'model_routes': MODELS, 'draws_per_arm': DRAWS, 'min_per_arm': MIN_PARSED,
        'arms': ARMS, 'method': 'retain original cases with six readable draws per original condition, '
        'then measure random and unattributed controls on new OpenRouter drawings',
        'cohorts': selected,
    }, indent=2) + '\n')
    print({tag: len(value) for tag, value in selected.items()}, len(items), 'jobs')
elif args.stage == 'collect':
    asyncio.run(collect(args))
else:
    summarize()
