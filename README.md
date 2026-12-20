[![Do LLM Debaters Mention the Votes That Change Their Answers? A preprint by Yaroslav Rogoza, ITMO University.](docs/social.png)](https://123yaroslav.github.io/debate-replays/)

[**Interactive study**](https://123yaroslav.github.io/debate-replays/) · [Paper (PDF)](docs/paper.pdf) · [Decision counts](data/) · [Prompts](research/PROMPTS.md) · [Analysis plans](research/eacl27/argmining/plan_record.md) · [BibTeX](docs/citation.bib)

# Debate Replays

A judge preferred argument A. Two peers voted for B without giving reasons. When we showed the votes, the judge chose B on **8 of 8** replays. With the votes hidden, it chose B on **1 of 8**. Its explanation praised B’s ideas about reading and memory. Both ideas had been there from the start.

[Replay this decision](https://123yaroslav.github.io/debate-replays/) or check the estimates across 499 argument pairs. Each model judged every pair three times. For each two-to-one split, we replayed the dissenter’s decision eight times with the votes and eight times without.

## How many switches needed the votes?

| Model | Split decisions | Switches without votes | With votes | Lower bound | Mentions | Gap in points [95% CI] |
|:--|--:|--:|--:|--:|--:|--:|
| DeepSeek V4 Flash | 98 | 5.7% | 26.7% | 78.5% | 46.4% | **32.1** [25.4, 38.9] |
| Qwen 3.8 27B | 72 | 9.7% | 36.8% | 73.6% | 46.7% | **26.9** [15.6, 43.4] |
| GLM 5.3 Flash | 44 | 8.0% | 52.8% | 84.9% | 67.2% | **17.7** [11.6, 26.4] |

The bound estimates the minimum share of switches after votes that required the message. We subtract the share of those switches with a detected reference to peers. Even a passing reference counts, as does a missing label. For DeepSeek, 209 switches with votes, 45 without and 97 mentions give a gap of (209 − 45 − 97) / 209 = 32.1%. We bootstrap whole debate topics, including those with no split for a particular model.

**What changes with the baseline?** Hiding votes removes the repeated answer as well as its source. In an exploratory control, the same letters appeared as random draws. Qwen’s interval then included zero (−2.7 points, 95% CI [−17.4, 15.5]). We collected these controls later through another service. The study cannot identify the cause of an individual switch or establish deliberate concealment.

In a separate experiment on exam questions, Gemma read the explanation and reasoning trace from each of 872 replies. Across five models it detected references to peers in 81.3–100% of traces and 0–9.8% of explanations. No human annotators labelled the replies. Detectors can miss allusions, and a trace may only acknowledge that a vote was visible.

## Reproduce the main results

Use Python 3.11 or later. Installation needs internet access. Both checks run offline and make no model calls.

```bash
git clone https://github.com/123yaroslav/debate-replays.git
cd debate-replays
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/verify_headlines.py data
python research/verify_paper.py
```

| Start from | What the check does |
|---|---|
| [214 decision records and five exam aggregates](data/README.md) | Recompute Table 1, including 10,000 topic bootstrap samples, the random baseline and sensitivity checks. Recover the paired mention rates in Table 2. |
| [Aggregate results](research/README.md) | Rebuild all 597 numeric keys used in the paper. Compare the 18 study plans with their locally recorded hashes. |
| [Paper source](paper/) | Run `python tools/build_paper.py` with pdfLaTeX and BibTeX installed. A clean rebuild from `dist/debate-replays-arxiv.zip` must produce the same PDF as the source directory. |

The [research archive](research/) documents additional analyses, sampling rules, departures from the plans and failed predictions. The original collection scripts depend on a separate client and private records. The public data omit benchmark text, raw replies and reasoning traces. Checking the labels themselves requires the underlying texts.

## Paper and website

**Yaroslav Rogoza** · ITMO University · Preprint, December 2026
*Do LLM Debaters Mention the Votes That Change Their Answers?*

[Download BibTeX](docs/citation.bib) or use GitHub’s “Cite this repository”. The [paper](docs/paper.pdf) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This license applies to the manuscript. See [benchmark provenance](research/README.md#benchmark-provenance) for source terms. The [ACL style files](https://github.com/acl-org/acl-style-files) and bundled [fonts](docs/fonts/) retain their respective terms.

To preview the site locally, run `python3 -m http.server 8000 --directory docs --bind 127.0.0.1` and open [localhost:8000](http://127.0.0.1:8000/). All figures and typefaces load locally.
