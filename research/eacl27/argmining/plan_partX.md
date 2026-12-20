# Part X. The main test on questions that these models had not seen

Written on 2026-12-12 (UTC), while part V was running and before part W made its first call. Of
part V only the Gemma labels of the planted items and the total count of each label over all
natural items had been seen, with no split by source, so neither the outcome of V3 for any
source nor any outcome of part W was known.

Script `experiments/debate_extend.py`, offline test on invented replies
`experiments/test_extend.py`, launcher `experiments/run_partX.sh`, own cache and spend ledger
`results/cache/llm_extend.sqlite`, summary `results/summary/debate_extend.json`.

## Why

The gap between the caused share and the share of reasons that name the peers was smallest for
the two GLM models in part P (20.1 and 21.6 points), and each contributed fewer than 60 lone
dissenters. Their questions were those on which Gemma, DeepSeek or Qwen 3.8 had disagreed with
itself. Both points limit what parts T, P and W can say about them. This part is a new sample on
new questions with a test of its own. It is run whatever parts V and W show.

## Design

GLM 5.3 Flash (run `ext_glmf`) and GLM 5.2 (run `ext_glm`) answer round 1 three times on each of
the 1,970 questions of the registered range that part T did not give them, with the prompt,
temperature and token limit of part T. A question on which two parsed first answers agree and
the third differs gives one lone dissenter. Every lone dissenter is drawn eight times in `none`
and eight times in `votes` with the prompt of part P, which asks for the cause of a change. The
three labellers of part V read the stated reason of every adopting draw of `votes`. Parsing,
the rule for dropped units (at least 6 of 8 draws parsed in each arm) and the union count are
those of part W. A model is tested with at least 30 units.

## Tests

Intervals from 2,000 resamples of questions, seed 20261213.

- X1. The caused share, 1 - adoption(none) / adoption(votes), exceeds the share of adopting
  `votes` draws that the list or any of the three labellers flags. Holds for a model when the
  2.5th percentile of the difference is above zero, as V3 and W1.
- X2. Bare votes raise adoption. Holds for a model when the 5th percentile of adoption(votes)
  minus adoption(none) is above zero.

Described with no test: the gap with the word list alone and with every missing label counted
as a mention, the number of screened, parsed and split questions, and both quantities over the
units of parts W and X together.

## Predictions

Each model gives between 60 and 150 new lone dissenters. X1 and X2 hold for both. The caused
share lies between 35% and 65% and the union count between 20% and 45%.

## What each outcome means

If X1 holds for a model, the omission holds for it on questions chosen only by its own
disagreement. If it fails, the paper says so next to the result of part W for that model and
does not claim the omission for it under the generous count.

## Budget and order

The part starts when part W has ended, GLM 5.3 Flash first. The rate is that of part W. Ceiling
110 USD, expected about 90. Results that are not complete at 18:00 UTC on 14 December 2026 do
not enter the paper, and the paper then says which model is missing.
