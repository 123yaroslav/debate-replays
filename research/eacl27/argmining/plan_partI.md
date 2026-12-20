# Registered plan of the debate study, part I

Part I repeats the study on a third model, Qwen 3.8 27B. It is a separate file so that the
frozen texts of the other parts stay unchanged. The freeze of this file is recorded in
`plan_hashes.txt` before the first call of this model on a pool position from 150 on.

## What exists before part I

Everything listed in the plans of parts A to S.

- Finished and read: parts A, B, C, D and G, part H for Gemma 4 31B, part R. Running or
  queued: part H for DeepSeek V4 Flash, parts E, F and S.
- A probe of the screen with `adaption/qwen3.8-27b` on the first 12 questions of the pool,
  which no registered run uses (tag `probe_qwen3827b`, 4,000 output tokens). All 36 first
  answers were parsed, the three copies agreed on all 12 questions, and accuracy was 91.7%.
  The model reasons before it answers, with 767 reasoning tokens a call on average.
- No call of this model has been made on a pool position from 150 on, and no debate of this
  model exists.

## Part I. A third model

**Question.** Do the results that held for Gemma 4 31B and DeepSeek V4 Flash hold for a model
of a third developer?

**Design.** Everything as in part C, with `adaption/qwen3.8-27b` for all three debaters, at
most 12,000 output tokens and the tag `main_qw`: the pool, positions 150 to 2407, the screen,
the kept questions (three different or two-to-one first answers), the replay arms of part A,
two replays per arm, temperature 1.0, units, outcomes and bootstrap. Then, on these debates,
the edits of the dissenter's line of part B, the replays with one other debater of part H,
the split by who is right of part G, the stated reasons of part R and the follow-up questions
of part S. All scripts are those of the earlier parts at their recorded hashes. The launcher
is `experiments/run_partI.sh`.

    ./run.sh debate_slow.py --stage screen --model adaption/qwen3.8-27b --tag main_qw --offset 150 --max-tokens 12000 --rate 46 --concurrency 48 --cap 40.0
    ./run.sh debate_slow.py --stage debate --condition honest --subset disagree --model adaption/qwen3.8-27b --tag main_qw --offset 150 --max-tokens 12000 --rate 46 --concurrency 48 --cap 40.0
    ./run.sh debate_analysis.py --tag main_qw --condition honest
    ./run.sh debate_explore.py --tag main_qw
    ./run.sh debate_keyholder.py --tag main_qw
    ./run.sh debate_arms.py --tag main_qw --timeout 900 --rate 46 --concurrency 48 --cap 40.0
    ./run.sh debate_arms_analysis.py --tag main_qw
    ./run.sh debate_support.py --tag main_qw --rate 46 --concurrency 48 --cap 40.0
    ./run.sh debate_support_analysis.py --tag main_qw
    ./run.sh debate_reasons.py --tag main_qw
    ./run.sh debate_reasons_analysis.py --tags main main_ds mixed_ggd mixed_ddg main_qw
    ./run.sh debate_followup.py --tag main_qw --rate 46 --concurrency 48 --cap 40.0
    ./run.sh debate_followup_analysis.py --tags main main_ds mixed_ggd mixed_ddg main_qw

About 15,000 calls and 20 USD of credits. The whole pool is screened and every kept question
is debated. There is no stopping rule and no extension. The two analyses over several tags
recompute the earlier sources with the same seed and add the new one.

**Hypotheses.** All are tested on the data of the tag `main_qw`, at the 5% level, one-sided,
with no correction, by the contrasts, bounds and rules of the part named, and every outcome is
reported whether it holds or fails. A hypothesis whose group has fewer units than its plan
requires is reported as not tested.

- A1 to A5 of part A. The analysis script also prints A6, the test for one debater, which is
  reported in the appendix and is not a hypothesis of this part.
- B1 to B3 of part B.
- G1 to G4 of part G. Their groups count a side as wrong when its answer is not the key.
- K1 and K2, for lone dissenters who hold the key themselves (group `own_right` of
  `debate_keyholder.py`). K1, the peers move them to the wrong answer of the majority: the
  effect `peers` (`full` minus `none`) is above zero. K2, the bare votes suffice: the effect
  `votes` (`votes` minus `none`) is above zero. The script gives 95% intervals, so each holds
  when the lower end of its interval is above zero. Not tested with fewer than 20 units.
- H1 to H5 of part H.
- R1 and R2 of part R, for the source of this run.
- S1 to S3 of part S, for the source of this run.

**Predictions.** A1 to A5 hold, with a no-peer share between 0.25 and 0.55. B1 and B2 hold.
We give no prediction for B3. G1 to G3 hold, and we give no prediction for G4, which held in
size for Gemma and failed for DeepSeek. K1 and K2 hold. H1, H4 and H5 hold, and H2 and H3
fail as they did for Gemma. R1 and R2 hold, with `mention` below 15%. S2 and S3 hold, and we
give no prediction for S1. Between 80 and 250 questions are kept.

**Reported as a description, with no test.** The quantities that the earlier parts report as
descriptions, and every contrast next to its values for the two other models. No test of a
difference between models is registered.

**What each outcome means.** A hypothesis that holds for all three models is reported as a
result of the study. One that holds for two of three is reported with the model for which it
failed. If a part fails as a whole for this model, the paper says that its result is specific
to the two models of the main study. Every outcome is reported with the same weight.
