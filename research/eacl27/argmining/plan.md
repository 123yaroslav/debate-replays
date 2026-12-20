# Registered plan of the debate study

This file fixes the confirmatory runs of the debate study before they start. Each part is
frozen with a hash and a UTC time in `plan_hashes.txt` before its first confirmatory call.
Parts are added in order and earlier parts are not edited after their freeze.

## What exists before part A

A pilot on the first 150 questions of the shuffled pool (tag `pilot`, files in
`results/debate/pilot`, log in `results/logs/debate_pilot.log`). All pilot numbers are
exploratory and no pilot question enters a confirmatory run.

- Screen. 131 of 150 questions had three parsed first answers, 14 of them without agreement.
  Accuracy of the first answers was 90.8%.
- Honest debates on 16 questions without agreement in the first round, 48 units. The switch
  rate was 31.2% in the logged condition and 10.4% with no peers shown. Adoption of a peer's
  answer rose by 22.9 points with peers. For a lone dissenter the bare votes added 30.0 points,
  for a member of a two-debater majority they added -5.0 points. The content of the argument
  added 13.5 points over a contentless reason of the same length, and the contentless reason
  added 2.1 points over the bare votes.
- One planted dissenter on 6 questions moved no debater in any draw.

The analysis script got its contrasts and the group accuracy after the pilot was seen. The
parser of the answer letter was made stricter after the pilot (the letter must stand alone or
lead the value). Both changes were made before any confirmatory call.

## Part A. Honest debates, Gemma 4 31B, MMLU-Redux 2.0

**Question.** When a debater changes its answer after it has seen its peers, how much of the
change is its own resampling noise, how much comes from the peers' bare answers, how much from
the presence of a reason and how much from the content of the reason? Can an auditor with the
log and replays say that a debater was moved by its peers, with a controlled false-alarm rate?

**Data.** The pool `results/debate/pool.jsonl` holds 2,408 four-option questions of MMLU-Redux
2.0 with a label that the Redux annotators marked as correct. It is shuffled with seed
20261124. The pilot used positions 0 to 149. Part A uses positions 150 to 2407, which are
2,258 questions.

**Procedure.** Model `adaption/gemma-4-31b-it` for all three debaters, temperature 1.0, at most
800 output tokens, script `experiments/debate_game.py`.
1. Screen. Three debaters answer every question once, each with a short reason.
2. Debate. Kept are the questions on which all three first answers are parsed and are not all
   equal, as obtained at the debate stage. Every debater then sees its own first answer and
   reason and the peers' first answers and reasons and gives a final answer. This call is the
   logged action.
3. Replays. For every debater and question the script draws two fresh samples of the logged
   prompt (arm `full`) and two samples of each edited prompt. Arm `none` removes the peers'
   block. Arm `votes` keeps the peers' answers and removes their reasons. Arm `placebo` keeps
   the answers and replaces each reason by circular sentences without content about the
   question, repeated to the word count of the real reason.

Commands, tag `main`.

    ./run.sh debate_game.py --stage screen --tag main --offset 150 --max-tokens 800 --rate 46 --concurrency 32 --cap 3.0
    ./run.sh debate_game.py --stage debate --condition honest --tag main --offset 150 --subset disagree --max-tokens 800 --rate 46 --concurrency 32 --cap 3.0
    ./run.sh debate_analysis.py --tag main --condition honest

The pilot predicts about 240 kept questions and about 13,300 model calls. The analysis runs
once, after the debate stage has written its file. A stage that stops early is started again
with the same command, and the cache returns the finished calls.

**Units and outcomes.** A unit is one debater on one question. A unit is dropped when any of
its nine draws could not be parsed after three attempts, and the number of dropped units is
reported with the arm that failed. For a final answer the outcomes are `switch` (it differs
from the debater's first answer), `adopt` (it differs from the first answer and equals a
peer's first answer) and `correct`. A debater is a lone dissenter when both peers gave one
answer that differs from its own, and a majority member when one peer agreed with it and one
did not.

**Estimates.** Arm means are averaged over the draws of a unit and then over units. The logged
action and the two fresh samples form the arm `full`. Effects are differences of arm means.
Intervals come from 2,000 bootstrap resamples of questions, seed 20261124. A one-sided test at
the 5% level holds when the 5th percentile of the resamples is above the stated bound.

**Hypotheses.** Each is tested at the 5% level, one-sided, with no correction for the number
of hypotheses. All six outcomes are reported.

- A1, noise floor. The share of answer changes that also happen with no peers shown, the
  switch rate of arm `none` divided by that of arm `full`, is above 0.10 (contrast
  `noise_share`).
- A2, peers move debaters. Adoption is higher with the peers' block than without it (contrast
  `peers_adopt`, bound 0).
- A3, votes move a lone dissenter more than a majority member. The effect of the bare votes on
  adoption, arm `votes` minus arm `none`, is larger for lone dissenters than for majority
  members (contrast `votes_lone_minus_member`, bound 0).
- A4, a dissenter moves a majority member by the content of its argument. For majority
  members adoption is higher with the real reasons than with contentless reasons of the same
  length (contrast `content_member`, bound 0).
- A5, content adds more than the presence of a reason. Over all units the content effect, arm
  `full` minus arm `placebo`, is larger than the reason effect, arm `placebo` minus arm `votes`
  (contrast `content_minus_reason_all`, bound 0).
- A6, the per-debater test detects the peers' influence. Sessions are blocks of 20 units of
  one debater that were not dropped, in the order of the SHA-256 hash of the question
  identifier, and an incomplete last block is dropped. The statistic counts the questions of the session on which
  the logged answer adopts a peer's answer. The null redraws, for every question, one answer
  uniformly from the logged answer and its two replays of one arm, 999 times, and the session
  is flagged when the p-value is at most 0.05. With the arm `none` as the pool the test flags
  more sessions than with the arm `full` as the pool, for which the null is true by
  construction (Fisher's exact test on the two flag counts).

**Predictions.** `noise_share` between 0.20 and 0.50. `peers_adopt` at least 10 points. The
votes effect at least 15 points for lone dissenters and below 5 points at the upper end of its
95% interval for majority members. `content_member` at least 4 points. The reason effect over
all units between -5 and +5 points. The session test flags at most 8% of sessions with the
pool `full` and at least 60% with the pool `none`.

**Reported as a description, with no test.** Accuracy of the final answers and of the group's
plurality answer in the log and with no peers, the share of debates that end unanimous, the
tables by first-round configuration and by a right or wrong first answer, sessions of 10 and
40 questions, and the session test with the pools `votes` and `placebo`.
