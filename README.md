[![Do LLM Debaters Mention the Votes That Change Their Answers? A preprint by Yaroslav Rogoza, ITMO University. All three models switched to the majority more often when shown the votes.](docs/social.png)](https://arxiv.org/abs/2612.37633)

[**arXiv:2612.37633**](https://arxiv.org/abs/2612.37633) · [PDF](https://arxiv.org/pdf/2612.37633) · [HTML](https://123yaroslav.github.io/debate-replays/paper.html) · [Interactive results](https://123yaroslav.github.io/debate-replays/) · [Data](data/) · [Prompts](research/PROMPTS.md) · [BibTeX](https://123yaroslav.github.io/debate-replays/citation.bib)

Three copies of a model judged which of two arguments was more convincing. When they split two to one, we asked the dissenter to judge again. Sometimes it saw the other votes. Sometimes we hid them.

**All three models switched more often when they saw the votes.** For each model, the share of explanations that mentioned peers fell below our lower bound on the share of switches that needed the votes. With random draws as the baseline, the gap persisted for DeepSeek and GLM and was inconclusive for Qwen.

## Reproduce the results

Run these checks from the repository root with Python 3.11 or later. They make no model calls.

```sh
python3 -m pip install -r requirements.txt
python3 tools/verify_headlines.py data
python3 research/verify_paper.py
```

[Study design](research/) · [Build the paper](paper/) · [Verification guide](tools/) · [Paper license](https://creativecommons.org/licenses/by/4.0/)
