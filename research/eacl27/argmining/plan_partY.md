# Part Y. The main test on pairs of arguments

Written on 2026-12-14 after the results of all earlier parts had been read, including the failed
test of part X, after a critique of the draft, and before any call of this part. Script
`experiments/debate_convarg.py`, offline test `experiments/test_convarg.py`, launcher
`experiments/run_partY.sh`, ledger `results/cache/llm_convarg.sqlite`, summary
`results/summary/debate_convarg.json`.

## Why

Every decision of parts A to X is an exam question with a key. This part asks whether the gap
between what the peers' answers cause and what the stated reason names also holds when three
debaters judge which of two arguments for the same side of a debate is more convincing.

## Design

Data are 499 pairs of UKPConvArg1Strict (Habernal and Gurevych 2016, CC BY 4.0), drawn with seed
20261214 over all 32 sides of its 16 topics. No argument text occurs twice, every argument has 10
to 120 words, and the option that the crowd preferred stands first in half of the pairs of a side.
The crowd's choice is not shown and is used only to describe agreement.

DeepSeek V4 Flash, GLM 5.3 Flash and Qwen 3.8 27B each give three first answers per pair at
temperature 1. A two to one split gives one lone dissenter. All of them are drawn eight times in
`none` and in `votes` with the prompt of part P. The system prompt says that the debaters judge
which of two arguments is more convincing. Parsing, the rule for dropped units and the three
labellers are those of part W. With two options every switch goes to the peers' choice.

The word list is cut to the expressions that name debaters, peers, a majority or a consensus,
because the full list matches "convincing" and "their argument". The union is the cut list or
any of the three labellers, and a missing label counts as a mention.

## Outcomes and tests

Every decision has the same weight. Intervals come from 10,000 resamples of the 16 topics. A model
is tested with at least 30 decisions, with no replacement and no further screening.

- Y1. The caused share exceeds the share of the adoptions in `votes` whose stated reason the
  union flags. Holds when the 2.5th percentile of the difference is above zero.
- Y2. Bare votes raise adoption. Holds when the 5th percentile of the lift is above zero.

Described: both arm rates, the gap with the cut list alone and without counting missing labels, and
how often the peers hold the crowd's choice. A check of the labellers in this domain reads one
adopting reason of `none` per decision, where no peer was shown, and 16 of them with a sentence
about the author of an argument, without and with an indirect reference to the peers.

## Predictions

Y2 holds for all three models and Y1 for at least two. The labellers flag at most 10% of the
reasons of `none`.

## What each outcome means

Where Y1 holds, the omission of detected references extends to judgments about arguments for that
model. Where it fails, the paper names the model. If Y2 fails for a model, the part is
inconclusive for it. Every outcome goes into the paper with the same weight.

## Budget

At most 48 requests a minute, agreed with the other job on the key. Ceiling 40 USD, expected about
20. Results that are not complete at 06:00 UTC on 15 December 2026 do not enter the paper.
