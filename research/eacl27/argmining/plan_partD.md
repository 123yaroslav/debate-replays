# Registered plan of the debate study, part D

Part D repeats the debates of part A in panels that mix two models. It is a separate file so
that the frozen texts of parts A, B and C stay unchanged. The freeze of this file is recorded
in `plan_hashes.txt` before the first call of a mixed panel on the questions of part A.

## What exists before part D

Everything listed in `plan.md`, `plan_partB.md` and `plan_partC.md`, and one probe.

- Part A is running its debate stage, 56 of 139 questions are written, and its analysis has
  not run. No result of part A has been seen. Part B is frozen and has not started on the
  debates of part A. Part C is frozen and has not started.
- A probe of the script on the first 40 questions of the pool, which no registered run uses
  (tag `mixed_probe`, two debaters on Gemma 4 31B and one on DeepSeek V4 Flash).
  All 40 questions had three parsed first answers and 5 were without agreement. On 2 of the 5
  the two Gemma debaters agreed and the DeepSeek debater gave another answer. The 4 Gemma
  majority members of these two questions adopted the dissenter's answer in 25.0% of the draws
  of `none`, 0.0% of `votes`, 37.5% of `placebo` and 50.0% of `full`. The 2 DeepSeek lone
  dissenters adopted in 0.0%, 25.0%, 0.0% and 33.3%. The filter for questions on which the
  pair agrees was added after this probe. These numbers are exploratory.

## Part D. Mixed panels

**Question.** In parts A to C the three debaters are copies of one model, so a peer's answer
is one more sample from the debater's own answer distribution. Do the effects of position
hold when the peers who disagree with a debater run another model?

**Design.** Two panel types on pool positions 150 to 2407. In the type `ggd` Debaters 1 and 2
run `adaption/gemma-4-31b-it` and Debater 3 runs `adaption/deepseek-v4-flash`. In the type
`ddg` Debaters 1 and 2 run DeepSeek and Debater 3 runs Gemma. The token limits are those of
parts A and C (800 and 12,000), the temperature is 1.0, and the prompts, the replay arms, the
parser and the retry rule are those of part A. A debater is not told which model its peers
run. Round 1 uses the prompts of the screens of parts A and C, so most first answers come
from the response cache of those runs. Kept are the questions on which the three first
answers are parsed, Debaters 1 and 2 gave one answer and Debater 3 gave another, so that the
disagreement runs between the two models. Of these the first 200 in pool order are debated
for each panel type. Every debater is audited with its own model: the logged final answer and two
replays of each of the arms `full`, `none`, `votes` and `placebo`.

Commands, script `experiments/debate_mixed.py`.

    ./run.sh debate_mixed.py --pair adaption/gemma-4-31b-it --third adaption/deepseek-v4-flash --tag mixed_ggd --offset 150 --cross-only --max-questions 200 --rate 46 --concurrency 32 --cap 8.0
    ./run.sh debate_mixed.py --pair adaption/deepseek-v4-flash --third adaption/gemma-4-31b-it --tag mixed_ddg --offset 150 --cross-only --max-questions 200 --rate 46 --concurrency 32 --cap 8.0
    ./run.sh debate_mixed_analysis.py --tags mixed_ggd mixed_ddg --out mixed

At most 10,800 model calls for the debates. The analysis runs once, after both panel types have
written their files.

**Units and outcomes.** Units, the rule for dropped units, the outcome `adopt`, the arm means
and the bootstrap over questions (2,000 resamples, seed 20261124) are those of part A. A
question that was debated in both panel types is one cluster of the bootstrap. Two positions
put a debater against the other model only.

- `lone_cross`. Debater 3 when Debaters 1 and 2 gave one answer that differs from its own. It
  is a lone dissenter against a majority of the other model.
- `member_cross`. Debater 1 or 2 when the two gave one answer and Debater 3 gave another. It
  is a majority member whose ally runs its own model and whose dissenter runs the other.

**Hypotheses.** Each is tested for the debaters of one model, at the 5% level, one-sided
(5th percentile of the resamples above zero), with no correction. A hypothesis is not tested
for a model that has fewer than 30 units in a position it needs, and is then reported as not
tested.

- D1, votes move a lone dissenter more than a majority member. The effect of the bare votes on
  adoption, arm `votes` minus arm `none`, is larger for the units `lone_cross` of the model
  than for its units `member_cross` (contrast `votes_lone_minus_member`).
- D2, a dissenter of another model moves a majority member by the content of its argument.
  For the units `member_cross` of the model, adoption is higher with the real reasons than
  with contentless reasons of the same length (contrast `content_member`).

**Predictions.** Between 100 and 200 questions are kept for each panel type. D1 holds for
Gemma. D2 holds for Gemma, with a contrast of at least 3 points. For DeepSeek majority members
adoption stays below 10% in every arm and D2 fails. We give no prediction for D1 on
DeepSeek.

**Reported as a description, with no test.** Adoption in every arm for the two positions and
both models, the effect of the peers (`full` minus `none`) and of the bare votes for each
position, and the number of units in every position.

**What each outcome means.** If D1 holds for a model, the paper says that the asymmetry of
position holds for that model when the other side runs another model. If D1 fails, the paper
says that the asymmetry was found among copies of one model and not in mixed panels. If D2
holds, the paper says that the content effect of part A holds for a dissenter of another
model. If D2 fails, it says that it does not. If adoption is near zero in every arm, the paper
says that debaters who disagree across models hold their answers, and that the effects of
parts A to C describe disagreement that comes from sampling one model. Every outcome is
reported with the same weight.
