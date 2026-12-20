"""Generate static, readable figures from the public data. Use --write to update the page."""

import argparse
import json
from pathlib import Path
import numpy as np
from verify_headlines import ARGUMENTS, TAGS, read_csv

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "research/results/summary"
MODELS = {v: k for k, v in TAGS.items()}


def load(name):
    return json.loads((SUM / f"debate_{name}.json").read_text())


def estimate(d, sign=False):
    a, lo, hi = [100 * d[k] for k in ("mean", "lo", "hi")]
    x = f"{a:+.1f}" if sign else f"{a:.1f}"
    css = ' class="uncertain"' if lo <= 0 <= hi else ""
    return f"<b{css}>{x}</b> <small>[{lo:.1f}, {hi:.1f}]</small>".replace("-", "−")


def table(heads, rows, label):
    head = "".join(f'<th scope="col">{s}</th>' for s in heads)
    body = []
    for model, *values in rows:
        tds = "".join(
            f'<td data-label="{key}"><span>{val}</span></td>'
            for key, val in zip(heads[1:], values, strict=True)
        )
        body.append(f'  <tr><th scope="row">{model}</th>{tds}</tr>')
    return "\n".join(
        [
            f'<table aria-label="{label}"><thead><tr>{head}</tr></thead>',
            "<tbody>",
            *body,
            "</tbody></table>",
        ]
    )


def delta(rows):
    # 16 topic clusters, including those without a split. The control is the
    # average of decision-level rates, as readable draw counts vary by decision.
    counts = np.zeros((16, 3))
    for r in rows:
        counts[r["topic"] - 1] += [
            1,
            (r["votes"] - r["none"]) / 8,
            r["votes"] / 8 - r["random"] / r["random_draws"],
        ]
    draw = np.random.default_rng(20261214).integers(0, 16, size=(10000, 16))
    samples = counts[draw].sum(axis=1)
    for k in (1, 2):
        lo, hi = np.percentile(samples[:, k] / samples[:, 0], [2.5, 97.5])
        yield dict(mean=counts[:, k].sum() / len(rows), lo=lo, hi=hi)


def render():
    summary = load("sensitivity")
    registered = load("convarg_topics")
    decisions = read_csv(ROOT / "data/arguments.csv")
    rates, gaps, changes = [], [], []
    for name in ARGUMENTS:
        key = "arg_" + TAGS[name]
        r = summary[key]
        rows = [s for s in decisions if s["model"] == name]
        n = len(rows)
        hidden, shown = [sum(x[f] for x in rows) for f in ("none", "votes")]
        paired, control = delta(rows)
        np.testing.assert_allclose(
            list(paired.values()), [registered[key]["lift"][k] for k in paired]
        )
        assert n == r["n"] and shown == r["adopted"]
        bound = 1 - hidden / shown
        mention = sum(x["mentions"] for x in rows) / shown
        np.testing.assert_allclose(bound - mention, r["gap"]["mean"])
        bars = []
        for label, count in [("hidden", hidden), ("shown", shown)]:
            percent = count * 100 / (8 * n)
            assert 0 < percent < 60
            bars.append(
                f'  <div class="bar {label}"><span class="sr">Votes {label}</span>'
                f'<div class="track"><i style="width:{percent / 0.6:.4f}%"></i></div>'
                f'<b><span class="pct">{percent:.0f}%</span><span class="count">{count} / {n * 8}</span></b></div>'
            )
        rates.extend(
            [
                '<div class="model">',
                f'  <h3>{name}<small class="count">{n} splits</small></h3>',
                *bars,
                "</div>",
            ]
        )
        gaps.append(
            [
                name,
                f"{bound:.1%}",
                f"{mention:.1%}",
                estimate(r["gap"]),
                estimate(r["random_gap"]),
            ]
        )
        changes.append(
            [
                name,
                f"{r['p0']['mean']:.1%}",
                f"{r['random']['mean']:.1%}",
                f"{r['pv']['mean']:.1%}",
                estimate(paired, True),
                estimate(control, True),
            ]
        )
    rates.append(
        '<div class="axis" aria-hidden="true"><span>0%</span><span>20%</span><span>40%</span><span>60%</span></div>'
    )
    exams = read_csv(ROOT / "data/exams.csv")
    assert [
        sum(r[k] for r in exams)
        for k in ("adoptions", "trace_mentions", "explanation_mentions")
    ] == [872, 794, 37]
    exam = []
    for e in exams:
        n = e["adoptions"]
        exam.append(
            [
                e["model"],
                n,
                f"{e['trace_mentions'] / n:.1%}",
                f"{e['explanation_mentions'] / n:.1%}",
            ]
        )
    fixed = []
    for k, v in load("field")["matched"].items():
        fixed.append(
            [
                MODELS[k[5:]],
                v["info"]["units"],
                f"{v['m_random']['mean']:.1%}",
                f"{v['m_peers']['mean']:.1%}",
                estimate(v["peers_minus_random"], True),
            ]
        )
    fresh = []
    for k in ("pro_qw", "pro_glmf", "ext_glmf", "ext_glm"):
        dataset, tag = k.split("_")
        fresh.append(
            [
                MODELS[tag],
                "MMLU-Pro" if dataset == "pro" else "MMLU-Redux",
                summary[k]["n"],
                estimate(summary[k]["gap"]),
                estimate(summary[k]["random_gap"]),
            ]
        )
    return {
        "rates": "\n".join(rates),
        "gaps": table(
            ["Model", "Minimum share", "Mentions", "Gap vs. hidden", "Gap vs. random"],
            gaps,
            "Estimated minimum share of switches requiring the vote message versus hidden votes, detected peer mentions, and gaps with 95% intervals",
        ),
        "changes": table(
            [
                "Model",
                "Hidden",
                "Random",
                "Shown",
                "Change vs. hidden",
                "Change vs. random",
            ],
            changes,
            "Switch rates and increases in percentage points",
        ),
        "exam": table(
            ["Model", "Replies", "Trace", "Explanation"],
            exam,
            "Detected references in paired exam replies",
        ),
        "fixed": table(
            ["Model", "Decisions", "Random", "Peers", "Increase"],
            fixed,
            "Source attribution with identical answer lines",
        ),
        "fresh": table(
            ["Model", "Dataset", "Decisions", "Gap vs. hidden", "Gap vs. random"],
            fresh,
            "Explanation gaps on further exam items",
        ),
    }


def update(html):
    for name, contents in render().items():
        start, end = f"<!-- start:{name} -->", f"<!-- end:{name} -->"
        assert html.count(start) == html.count(end) == 1
        before, tail = html.split(start)
        _, after = tail.split(end)
        html = before + start + "\n" + contents + "\n" + end + after
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    page = ROOT / "docs/index.html"
    original = page.read_text(encoding="utf-8")
    expected = update(original)
    if parser.parse_args().write:
        page.write_text(expected, encoding="utf-8")
    elif expected != original:
        raise SystemExit(
            "Website estimates have changed. Rebuild with python tools/site_figures.py --write"
        )
