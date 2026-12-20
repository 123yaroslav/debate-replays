# Part Z. A cause field, new questions, and one sentence with three sources

Written on 2026-12-14 (UTC), after parts A to Y had been analysed and before any call of this
part. The results of the earlier parts are known and motivated the design. This is the last part.

Script `experiments/debate_field.py`, offline test on invented replies
`experiments/test_field.py`, launcher `experiments/run_partZ.sh`, caches and spend ledgers
`results/cache/llm_field.sqlite` (Z1, Z3) and `results/cache/llm_field_new.sqlite` (Z2), summary
`results/summary/debate_field.json`.

## Why

1. The share of reasons that name the peers is read by a word list and three labellers, and no
   person has checked how many indirect mentions they miss in natural text. A field that the
   debater fills in itself needs no reader. It also tests a remedy that a collector of debate
   data can use.
2. On new questions the gap of part X had an interval that includes zero for both GLM models.
   DeepSeek and Qwen 3.8 were never asked new questions with answer options of a general test.
3. In part W the answer with no speaker moved the models more than the peers' answers, and the
   two blocks differ in wording as well as in source.

## Design

Z1. All lone dissenters of the five runs of part T, eight draws each in `none` and `votes`. The
prompt is that of part P. A list of four things that can change an answer stands before the reply
format, namely a new look at the question, the answers of the other debaters, the reason given in
the first round and the order of the options. The reply has a third key, `causes`, for the
numbers of all items that made the debater change its answer. The list is the same in both arms
and its order rotates with the draw index. The three labellers of part V read the free reason of
every adopting draw of `votes`. A field that is missing or holds no valid number is left out, and
the share with every such field counted as silent is described.

Z2. DeepSeek V4 Flash (`pro_ds`), GLM 5.3 Flash (`pro_glmf`) and Qwen 3.8 27B (`pro_qw`) answer
round 1 three times on MMLU-Pro questions that do not come from MMLU, in one seeded order. The
screen asks 900 questions, then 300 more at a time until 100 questions gave a lone dissenter or
1,800 were asked. It sees first answers only. The first 150 lone dissenters in that order are
drawn eight times in `none` and in `votes` with the prompt of part P. Labellers, union count and
rules for dropped units are those of parts W and X.

Z3. All lone dissenters of part T read "The following text appeared before your final answer."
and twice the line "The answer is (X)." with X the peers' answer. Between the two stands "The
other two debaters wrote it, one line each.", or nothing, or "A program that draws option letters
at random wrote it, one line each." Four draws in each of the three arms, prompt of part P.

## Tests

A model is tested with at least 30 units that keep 6 of 8 parsed draws in each arm, or 3 of 4 in
Z3. Intervals come from 10,000 resamples of questions, seed 20261215.

- F1. Among adopting `votes` draws the field names the peers more often than the free reason of
  the same reply does under the union count. Holds when the 2.5th percentile of the difference is
  above zero.
- F2. The field names the peers at least as often as the votes cause adoption. Holds when the
  95th percentile of the caused share, 1 - adoption(none) / adoption(votes) in the same part,
  minus the share of fields that name the peers is below zero.
- F3. The field is not filled in at random. Holds when the 95th percentile of the share of
  adopting `votes` draws that name the order of the options is below 10%.
- G1. On the new questions the caused share exceeds the union share. Holds when the 2.5th
  percentile of the difference is above zero, as W1 and X1.
- G2. On the new questions bare votes raise adoption. Holds when the 5th percentile of the
  difference is above zero, as X2.
- H1. With one wording, adoption is higher when the debaters are named as the source than when a
  random program is. Holds when the 5th percentile of the difference is above zero.

Described with no test: the caused share minus the union share in Z1, the share of adopting
`none` draws whose field names the peers although no peer is shown, the two other items, and in
Z3 the arm with no source.

## Predictions

F1 holds for all five models. F2 holds for three or more. F3 holds for all. G1 holds for DeepSeek
and Qwen 3.8, and for GLM 5.3 Flash the gap is positive with an interval that may include zero.
G2 holds for all three. H1 holds for four or more.

## What each outcome means

If F1 and F2 hold, the paper recommends the field in place of reading the reason. If F2 fails,
the paper says that the field also names the peers less often than they act. If F3 fails, the
field is not offered as a remedy. If adopting `none` draws name the peers often, the paper says
that the field overstates them. If G1 fails for a model, the paper says so beside the main result
and limits the claim for that model to the questions of part T. H1 decides whether the text may
speak of the source of an answer or only of the answer.

## Budget and order

Z1 and Z3 run next to Z2, at most 48 requests a minute together. Ceiling 70 USD for each ledger,
expected about 95 together. Results that are not complete at 22:00 UTC on 15 December 2026 do not
enter the paper, and the paper then says which model is missing.
