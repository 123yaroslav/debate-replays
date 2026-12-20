# Registered plan of the debate study, part G

Part G turns an exploratory finding of part A into tests on later runs. It adds no model
call. It is a separate file so that the frozen texts of parts A to D stay unchanged. The
freeze of this file is recorded in `plan_hashes.txt` before any debate of part C exists.

## What exists before part G

Everything listed in the plans of parts A to D.

- Parts A and B on Gemma 4 31B (tag `main`) are analysed. A breakdown that no plan had
  registered split the debaters by whether the other side holds the key. With the logged
  input a lone dissenter adopted the answer of a wrong majority in 49.7% of the draws, against
  7.0% with no peers and 27.2% with bare votes (57 units). A majority member adopted the
  answer of a wrong dissenter in 4.7% of the draws and the answer of a right dissenter in
  52.6%, against 1.9% and 27.6% with no peers (162 and 78 units). On these debates the four
  contrasts below were +42.7, +20.2, +39.8 and +22.1 points, each with a 5th percentile
  above zero. These numbers are exploratory.
- Part C (DeepSeek V4 Flash, tag `main_ds`) is running its screen stage, 60 of 2,258
  questions are asked. No debate of part C exists. Part D has not started. No run with the
  tag `long` exists.

## Part G. Who follows whom when the other side is wrong

**Question.** Is a lone dissenter who holds the key moved by a wrong majority, also by its
bare votes, and is a majority member protected against a wrong dissenter?

**Design.** No new call. The script `experiments/debate_explore.py` reads the debate file of
a run and computes the block `registered`. The groups are those of the exploratory breakdown.
A lone dissenter belongs to `lone_majority_wrong` when the majority's answer is not the key.
A majority member belongs to `member_dissenter_right` or `member_dissenter_wrong` by whether
the dissenter's answer is the key. Effects are differences of adoption between arms, with
the units, arm means and bootstrap over questions of part A (2,000 resamples, seed 20261124).

    ./run.sh debate_explore.py --tag main_ds
    ./run.sh debate_explore.py --tag long

The first command runs after the debate stage of part C. The second runs only if a run with
the tag `long` is registered and finished.

**Hypotheses.** Each is tested per run at the 5% level, one-sided (5th percentile of the
resamples above zero), with no correction. A hypothesis is not tested when a group it needs
has fewer than 20 units, and is then reported as not tested.

- G1, a wrong majority moves a dissenter who is right. For lone dissenters whose majority is
  wrong, adoption is higher on the logged input than with no peers (contrast
  `wrong_majority_peers`).
- G2, the bare votes of a wrong majority suffice. For the same dissenters adoption is higher
  with bare votes than with no peers (contrast `wrong_majority_votes`).
- G3, a majority member is better protected. The effect of the peers, `full` minus `none`,
  is larger for a lone dissenter against a wrong majority than for a majority member against
  a wrong dissenter (contrast `wrong_side_lone_minus_member`).
- G4, a member follows a dissenter who is right. The effect of the peers on a majority member
  is larger when the dissenter holds the key than when it does not (contrast
  `member_right_minus_wrong`).

**Predictions.** For DeepSeek V4 Flash all four hypotheses hold where they are tested. With
the expected 75 debated questions the group of lone dissenters against a wrong majority may
have fewer than 20 units, and then G1 to G3 are not tested.

**What each outcome means.** If G1 to G3 hold, the paper says that the finding of part A
holds on a second model as a registered result. If one fails, the paper says so and keeps the
finding of part A as exploratory. Every outcome is reported with the same weight.
