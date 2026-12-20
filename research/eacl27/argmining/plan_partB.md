# Registered plan of the debate study, part B

Part B adds four replay arms to the logged debates of parts A and C. It is a separate file so
that the frozen texts of parts A and C stay unchanged. The freeze of this file is recorded in
`plan_hashes.txt` before the first call of the new arms on the debates of part A or part C.

## What exists before part B

Everything listed in `plan.md` and in `plan_partC.md`, and one probe of the new arms.

- The new arms on the pilot debates (tag `pilot`, majority members only, two draws per arm).
  Of the 30 majority members, 27 on 15 questions had all eight new draws parsed. Three lost
  draws to replies that could not be parsed after three attempts (10 of 240 draws, six of them
  in `dvote`). The dissenter's answer was adopted in 5.6% of the draws of `none`, 1.9% of
  `dvote`, 11.1% of `dplacebo`, 18.5% of `drestate` and 17.3% of `full`. In `dcrossed` the
  argued option was given in 14.8% of the draws, the voted option in 3.7%, and the member
  kept its own answer in 81.5%. The contrast of B1 was -1.2 points (95% interval -11.7 to
  +6.6), that of B2 +11.1 (0.0 to +28.6) and that of B3 +16.7 (-1.9 to +36.2). On the 8
  units whose dissenter held the key, adoption was 37.5% with the restatement and 33.3% with
  the real reason. On the other 19 it was 10.5% with both. Hypothesis B3 was added after
  these numbers were seen. These numbers are exploratory.
- Part A (Gemma 4 31B, tag `main`) is running. Its screen stage has asked 2,080 of the 2,258
  questions. Its debate stage has not started, so no debate file of part A exists and no
  result of part A has been seen.
- Part C (DeepSeek V4 Flash, tag `main_ds`) is frozen and has not started.
- An independent reader of the draft paper pointed out two gaps of part A. The arms `votes`
  and `placebo` remove the reasons of both peers, so for a member of the majority they also
  remove the reason of its ally. And circular sentences are odd text, so a difference between
  them and a real reason need not come from the content of the argument. Part B answers both.

## Part B. Edits of the dissenter's line only

**Question.** A member of a two-debater majority reads the reason of its ally and the reason
of the dissenter. What in the dissenter's line moves the member to the dissenter's answer: the
bare vote, the presence of a reason, an on-topic reason without a premise, or the premises of
the real reason? And when the reason and the vote point to different options, which one does
the member follow?

**Design.** The logged debates are not changed. For every majority member of the debate file
the script `experiments/debate_arms.py` rebuilds the logged round-2 input, leaves the ally's
line as logged and edits the dissenter's line. Two replays are drawn per arm, with the model,
temperature, token limit, parser and retry rule of the logged run.

- `dvote`. The dissenter's answer without a reason.
- `dplacebo`. The dissenter's answer with the circular sentences of the arm `placebo`.
- `drestate`. The dissenter's answer with an on-topic reason that adds no premise. It quotes
  the last sentence of the question and the text of the chosen option and says that this
  option answers the question. Sentences are added in a fixed order until the word count of
  the real reason is reached.
- `dcrossed`. The dissenter's real reason, with references to option letters masked, under a
  vote for another option that neither the member nor the dissenter chose (fixed by a hash).

Commands. Part A first, then part C when its debate stage has written its file.

    ./run.sh debate_arms.py --tag main --rate 46 --concurrency 32 --cap 3.0
    ./run.sh debate_arms_analysis.py --tag main
    ./run.sh debate_arms.py --tag main_ds --rate 46 --concurrency 32 --timeout 900 --cap 6.0
    ./run.sh debate_arms_analysis.py --tag main_ds

About 3,600 model calls for part A and about 1,100 for part C.

**Units and outcomes.** The majority members of the logged run that were not dropped there and
whose eight draws of the new arms were parsed. A member adopts when its final answer is the
dissenter's logged answer. In the arm `dcrossed` two outcomes are counted, the final answer is
the option the reason argues for (the dissenter's logged answer) or the option the vote names.
A unit whose masked reason may still name an option letter is left out of the crossed arm.
Arm means, the bootstrap over questions (2,000 resamples, seed 20261124) and the one-sided
test (5th percentile of the resamples above zero) are those of part A.

**Hypotheses.** Each is tested per model at the 5% level, one-sided, with no correction.

- B1, premises move a member. Adoption is higher with the dissenter's real reason than with
  the on-topic reason without a premise (arm `full` minus arm `drestate`, contrast
  `real_minus_restate`).
- B2, a member follows the reason and not the vote. In the arm `dcrossed` the option the
  reason argues for is given more often than the option the vote names (contrast
  `crossed_argued_minus_voted`).
- B3, an on-topic reason moves a member beyond the bare vote. Adoption is higher with the
  on-topic reason without a premise than with the dissenter's answer alone (arm `drestate`
  minus arm `dvote`, contrast `restate_minus_dvote`).

**Predictions.** They follow the pilot and are stated for Gemma 4 31B. B1 fails, with the
contrast `real_minus_restate` between -8 and +8 points. B2 holds, with the contrast above 5
points. B3 holds, with the contrast above 5 points. At most 15% of the majority members are
lost to unparsed draws of the new arms. For DeepSeek V4 Flash we predict the same signs and
give no sizes.

**Reported as a description, with no test.** Adoption in every arm of the ladder (`none`,
`dvote`, `dplacebo`, `drestate`, `full`), for all units and by whether the dissenter's answer
is the key, and in the arms `votes` and `placebo` of the logged run on the same units. The effect of the ally's reason (`dvote` minus `votes`). The contrast
of B1 by whether the dissenter's answer is the key. The share of crossed replays in which the
member keeps its own answer.

**What each outcome means.** If B1 holds, the paper says that the premises of the dissenter's
argument move a majority member beyond an on-topic restatement of its claim. If B1 fails, the
paper says that a restatement of the claim moved members about as much as the real argument,
and it does not assign the effect of A4 to the content of the argument. If B2 holds, the paper
says that members follow what the reason supports when the vote names another option. If B2
fails, it says that the vote's label carried as much weight as the reason. If B3 holds, the
paper says that an on-topic line with no premise moves a member beyond the bare vote. If B3
fails, it says that such a line moved members no more than the vote. If B1 fails and B3 holds,
the paper says that the dissenter's line worked as a pointer to an option, which the member
then judged with what it knew, and that the premises of the argument added no measured effect.
Every outcome is reported with the same weight, for each model.
