# Research materials

To check the numbers in the paper, run this from the repository root with Python 3.11 or later. The check uses the standard library and runs offline.

```bash
python3 research/verify_paper.py
```

The verifier hashes all 18 analysis plans and compares them with the study log. It then rebuilds the LaTeX numbers in a temporary directory, checks each `\N{...}` reference in [main.tex](../paper/main.tex) against [numbers.tex](../paper/numbers.tex) and exits with an error on any mismatch. This checks how published estimates transfer from aggregate results to the paper. Reassessing the underlying labels would require the original responses.

To redraw the two quantitative figures, install Matplotlib and run the plotting script. It writes PDF and PNG files to `research/eacl27/argmining/figures/`. Fonts can vary across platforms.

```bash
python3 -m pip install "matplotlib>=3.8,<4"
python3 research/eacl27/argmining/make_figures.py
```

## Where to start

| Research question | Code and evidence |
| --- | --- |
| How did a two-to-one vote change a judge's choice between two arguments? | [Argument pairs](experiments/debate_convarg.py), [all-topic bootstrap](experiments/debate_convarg_topics.py), [intervals](results/summary/debate_convarg_topics.json) |
| Could seeing the same letters from another source explain the effect? | [Controls](experiments/debate_source.py), [sensitivity analysis](experiments/debate_sensitivity.py), [estimates](results/summary/debate_sensitivity.json) |
| How often did model labellers detect a peer reference? | [Label definitions and word lists](PROMPTS.md), [paired traces and explanations](experiments/debate_trace_analysis.py), [validation](results/summary/debate_validate.json) |
| What did a checklist change? | [Prompt and analysis](experiments/debate_field.py), [bounds](experiments/debate_checklist_excess.py), [estimates](results/summary/debate_checklist_excess.json) |
| Which tests were planned and which were exploratory? | [Plans](eacl27/argmining/), [predictions and deviations](eacl27/argmining/plan_record.md), [registration log](eacl27/argmining/plan_hashes.txt), [later measurements](results/debate/openrouter_table1/provenance.md) |

## Scope of the release

The [summaries](results/summary/) contain 42 aggregate tables. The [screening counts](results/screening.json) replace question-level replies in the paper build. The [call counts](results/ledger.json) cover 179,726 requests in the original nine ledgers. The later OpenRouter measurements have their own [summary](results/summary/debate_openrouter.json). In the trace summary, `null` marks an unavailable estimate. The formatter reads these missing values and the aggregate screening counts.

The original study scripts in [experiments](experiments/) and [results/debate](results/debate/) document the analysis and data collection. Their historical commands refer to the full study archive. They depend on additional records or private client modules, and collection stages can incur API charges. Neither command above runs them. This repository excludes benchmark items, model replies, traces, per-request logs, caches and vendored clients. [screening.py](screening.py) shows how the aggregate screening counts were extracted.

The 18 plans and the historical hash log are unchanged. The timestamps came from the research computer, without independent certification. The log also names files outside this release. In the archived review copy, local paths and package names were anonymized in `debate_game.py`, `debate_reasons.py`, `debate_trace.py` and `laut_common.py`. Two early entries described checks as manual. The log corrects that description. Models performed the checks, and the paper excludes those results.

## Benchmark provenance

- [UKPConvArg1Strict](https://github.com/UKPLab/acl2016-convincing-arguments) by Ivan Habernal and Iryna Gurevych, CC BY 4.0. The experiment selected 499 argument pairs from 16 topics, varied their order and added a comparison question. [Sampling rules](PROMPTS.md#which-pairs-entered-the-study)
- [MMLU-Redux 2.0](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0) by Gema et al., CC BY 4.0. The experiment used items with confirmed labels.
- [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) by Wang et al., MIT. The additional exam tests used questions from sources other than MMLU.
