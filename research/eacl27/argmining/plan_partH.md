# Registered plan of the debate study, part H

Part H removes the ally of a majority member and one voice of a majority in replays of the
logged debates. It is a separate file so that the frozen texts of parts A to G stay
unchanged. The freeze of this file is recorded in `plan_hashes.txt` before the first call of
the new arms.

## What exists before part H

Everything listed in the plans of parts A to G.

- Parts A and B on Gemma 4 31B (tag `main`) are analysed. A majority member adopted the
  dissenter's answer in 20.3% of the draws with the dissenter's real reason, in 12.9% with the
  restatement without a premise and in 10.8% with the bare vote, each next to the real reason
  of its ally. A lone dissenter adopted the majority's answer in 45.5% of the draws with two
  bare votes and in 71.6% with two real reasons.
- Part C (DeepSeek V4 Flash) is in its screen stage, 2120 of 2,258 questions are asked, and no
  debate of part C exists. Parts D, E and F have not started.
- No call of the new arms was made. The prompts were printed without a model call, and the
  analysis script was run on made-up answers.

## Why

Two published results differ from part B. In one-to-one persuasion a repeated conclusion
worked about as well as reasoning of the same length (Zhao et al., 2025). In part B the
restatement added 2.1 points to the bare vote and the premises added 7.4 points more. A
majority member differs from a model in a one-to-one exchange in one respect that the log lets
us remove. It reads the reason of an ally who holds its own answer.

## Part H. One other debater

**Question.** Does a majority member weigh premises because it has an ally? And how much of
the pull of a majority on a lone dissenter comes from the second voice?

**Design.** Script `experiments/debate_support.py`. Every replay shows the debater its own
first answer and reason and the line of exactly one other debater, who disagrees with it. The
debater still knows from the system prompt that there are three debaters.

For a majority member the line of the ally is removed and the dissenter's line is

- `solo_real`. As logged.
- `solo_restate`. The restatement without a premise of part B.
- `solo_vote`. The answer without a reason.

For a lone dissenter the line of the majority peer with the lower number is kept and is

- `one_real`. As logged.
- `one_vote`. The answer without a reason.

Two draws per arm, with the model, temperature, token limit, parser and retry rule of the
logged run. Part A first, then part C when its debates and its arms of part B exist.

    ./run.sh debate_support.py --tag main --rate 46 --concurrency 32 --cap 10.0
    ./run.sh debate_support_analysis.py --tag main
    ./run.sh debate_support.py --tag main_ds --rate 46 --concurrency 32 --cap 10.0
    ./run.sh debate_support_analysis.py --tag main_ds

About 2,050 model calls for part A.

**Units and outcomes.** The units of part A whose new draws were parsed. A majority member
also needs its draws of part B. A debater adopts when its final answer is the first answer of
the other side. Arm means, the bootstrap over questions (2,000 resamples, seed 20261124) and
the one-sided test (5th percentile of the resamples above zero) are those of part A.

**Hypotheses.** Each is tested per model at the 5% level, one-sided, with no correction.

- H1, an ally protects. A majority member adopts the dissenter's answer more often when the
  line of its ally is removed (arm `solo_real` minus arm `full`, contrast `ally_removed`).
- H2, without an ally a reason with no premise moves a member. Adoption is higher with the
  restatement than with the bare vote when the ally's line is removed (contrast
  `solo_restate_minus_vote`).
- H3, the ally removes the pull of a premise-free reason. The gain of the restatement over the
  bare vote is larger without the ally than with it (contrast
  `restate_gain_solo_minus_ally`).
- H4, the second vote adds to the first. A lone dissenter adopts more often with two bare
  votes than with one (arm `votes` minus arm `one_vote`, contrast `second_vote`).
- H5, the second reason adds to the first. A lone dissenter adopts more often with two real
  reasons than with one (arm `full` minus arm `one_real`, contrast `second_reason`).

**Predictions.** For Gemma 4 31B we expect H1, H2, H4 and H5 to hold, H1 with a contrast of
at least 3 points and H4 with at least 5 points. We expect H3 to hold with less confidence.
We give no prediction for the plurality accuracy below.

**Reported as a description, with no test.** Adoption in every arm by whether the other side
holds the key. The premise effect without the ally (`solo_real` minus `solo_restate`) next
to the premise effect with the ally. For two-to-one questions with three kept debaters, the
share of questions on which the plurality of the three final answers is the key, for the first
answers, the first replay with no peers, the logged answers, and a presentation that shows
equal answers once (`solo_real` for members, `one_real` for the lone dissenter).

**What each outcome means.** If H1 to H3 hold, the paper says that a majority member weighs
premises while it reads the reason of an ally, and that without the ally a reason with no
premise moves it too, which fits the one-to-one result of Zhao et al. If H2 and H3 fail, the
paper says that a member discounts a premise-free reason with or without an ally and that the
difference from the one-to-one result has another cause. If H4 and H5 hold, the paper says
that the count of voices adds to their content. If they fail, it says that one voice pulls a
lone dissenter as much as two. Every outcome is reported with the same weight, for each model.
