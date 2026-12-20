# Registered plan of the debate study, part E

Part E puts a judge in front of the disputes of the logged debates. It is a separate file so
that the frozen texts of parts A to D stay unchanged. The freeze of this file is recorded in
`plan_hashes.txt` before the first call of a judge on the debates of parts A, C or D.

## What exists before part E

Everything listed in `plan.md` and in the plans of parts B, C and D, and one probe.

- Parts A and B on Gemma 4 31B (tag `main`) are analysed. Part C (DeepSeek V4 Flash) is in
  its screen stage, 2120 of 2,258 questions are asked, and no debate of part C exists. Part D
  has not started. Parts G and H are frozen.
- A probe of the judge on the pilot debates (tag `pilot`, 15 questions with a two-to-one first
  round, judge Gemma 4 31B, three draws per arm). Of the 15 questions 12 had all draws parsed, and
  on 11 of them exactly one side held the key. With both real reasons the judge gave the
  dissenter's answer in 44.4% of the draws and the member's answer in 55.6%. With the
  dissenter's reason replaced by the restatement it gave the dissenter's answer in 19.4%. With
  the member's reason replaced it gave the member's answer in 47.2%. The contrast of E1 was
  +16.7 points (95% interval 5.6 to 27.8) and that of E2 +15.2 (0.0 to 36.1). Where one side
  held the key the judge was right in 57.6% of the draws with both real reasons, 54.5% with
  bare answers, 42.4% when the right side gave the restatement and 78.8% when the wrong side
  did. A second judge, Gemma 4 26B A4B, was run on three questions to check the format. These
  numbers are exploratory.

## Part E. A judge who has not committed

**Question.** In parts A to D every reader of a reason has already given its own answer. A
judge of a debate has not. Does a judge weigh the premises of a debater's reason, or does it
pick among the options that the debaters point to?

**Design.** Script `experiments/debate_judge.py`. From every logged question on which two
debaters gave one answer and the third gave another, the script takes the dissenter and the
majority member with the lower number, with their first answers and reasons. The judge sees
the question and these two debaters and gives the answer it believes is correct. It is not
told that one side had two supporters. Which debater is shown first is fixed by a hash of the
question. Five arms edit the reasons with the edits of part B.

- `real_real`. Both real reasons.
- `vote_vote`. Both answers without reasons.
- `drestate_real`. The dissenter's reason is the restatement without a premise, the member's
  reason is real.
- `real_mrestate`. The member's reason is the restatement, the dissenter's reason is real.
- `restate_restate`. Both reasons are restatements.

Sources are the debates of parts A and C (tags `main`, `main_ds`) and of part D (tags
`mixed_ggd`, `mixed_ddg`). Judges are Gemma 4 31B and DeepSeek V4 Flash, each on all sources,
with two draws per arm at temperature 1 and the token limits, parser and retry rule of parts A
and C.

    ./run.sh debate_judge.py --tag <tag> --judge <model> --k 2 --rate 46 --concurrency 32 --cap 10.0
    ./run.sh debate_judge_analysis.py --tags main main_ds mixed_ggd mixed_ddg --judge gemma-4-31b-it --out all
    ./run.sh debate_judge_analysis.py --tags main main_ds mixed_ggd mixed_ddg --judge deepseek-v4-flash --out all

About 12,000 model calls if part D keeps 200 questions for each panel type.

**Units and outcomes.** A unit is one question of one source. A unit is dropped when one of
its ten draws could not be parsed. For a draw the outcomes are that the judge gives the
dissenter's answer, the member's answer, or the key. Arm means are averaged over the draws of a
unit and then over units. Intervals come from 2,000 bootstrap resamples of questions, seed
20261124, and a question that appears in several sources is one cluster.

**Hypotheses.** Each is tested for one judge over all sources, at the 5% level, one-sided
(5th percentile of the resamples above zero), with no correction.

- E1, a judge weighs premises. A side is picked less often when its real reason is replaced by
  the restatement while the other side keeps its real reason (contrast `premise_both`, the
  mean of the drop for the dissenter and the drop for the member).
- E2, a restatement costs the right side. On units where exactly one of the two answers is the
  key, the judge is right less often when the side that holds the key gives the restatement
  and the other side its real reason than when both give real reasons (contrast
  `right_restated_drop`).

**Predictions.** E1 holds for both judges, with a contrast of at least 5 points. E2 holds
for both judges. Accuracy with both real reasons is within 10 points of accuracy with bare
answers for both judges. For the Gemma judge up to a quarter of the units is lost to unparsed
draws.

**Reported as a description, with no test.** The three outcomes in every arm, accuracy with
bare answers, with restatements and with real reasons, the gain in accuracy when the wrong
side gives the restatement, and all numbers by source.

**What each outcome means.** If E1 and E2 hold, the paper says that a judge who has not
committed weighs premises, and that a side that only restates its claim loses to a side that
argues. If both fail, the paper says that the judge picked among the options the debaters
pointed to and that premises added no measured effect. If accuracy with real reasons is no
higher than with bare answers, the paper says that the reasons did not help the judge find
the key. Every outcome is reported with the same weight, for each judge.
