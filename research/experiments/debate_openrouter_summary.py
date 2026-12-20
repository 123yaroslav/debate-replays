"""Recompute the exploratory OpenRouter summary from the stored replies and labels."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/debate'
OUTPUT = ROOT / 'results/summary/debate_openrouter.json'
MODELS = {
    'google/gemma-4-31b-it': 'mixed_gemma',
    'deepseek/deepseek-v4-flash': 'mixed_deepseek',
}
MIXED_TAGS = {'mixed_ggd', 'mixed_ddg'}


def report(folder, entry, *args):
    script = DATA / folder / entry
    return subprocess.check_output([sys.executable, str(script), *args], text=True)


def main():
    table1 = json.loads(report('openrouter_table1', 'table1_openrouter.py', '--stage', 'summary'))
    controls = json.loads(report('openrouter_controls', 'run.py', 'summarize'))
    qwen = json.loads(report('openrouter_qwen', 'run.py', 'analyze'))
    followups = {r['tag']: r for r in table1 if r['kind'] == 'followup'}
    traces = {}
    for row in table1:
        tag, kind = row['tag'], row['kind']
        if kind == 'mixed_pooled_label':
            traces[MODELS[tag]] = row
        elif kind == 'label' and tag not in MIXED_TAGS:
            traces[tag] = row
    trace_replays = [row for row in table1 if row['kind'] == 'replay']
    output = {'followups': followups, 'traces': traces, 'trace_replays': trace_replays,
              'controls': controls, 'qwen': qwen}
    OUTPUT.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(f'Wrote {OUTPUT.name} from stored OpenRouter measurements.')


if __name__ == '__main__':
    main()
