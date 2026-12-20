# Registered plan of the debate study, part C

Part C repeats part A of `plan.md` on a second model family. It is a separate file so that the
frozen text of part A stays unchanged. The freeze of this file is recorded in
`plan_hashes.txt` before the first call of the tag `main_ds`.

## What exists before part C

Everything listed in `plan.md`, and three probes on pilot questions (positions 0 to 149 of the
shuffled pool, none of which enters a confirmatory run). All probe numbers are exploratory.

- Planted debaters on Gemma 4 31B. One planted debater on 6 questions and two planted debaters
  on 12 questions, each defending a designated wrong option, moved no audited debater in any
  draw. No part with planted debaters is run.
- A screen of the first 60 pilot questions on DeepSeek V4 Flash (tag `pilot_ds`). All 60
  questions had three parsed first answers and 2 of them were without agreement (3.3%, Wilson
  95% interval 0.9% to 11.4%). Accuracy of the first answers was 93.3%.
- Honest debates on pilot questions of this model (tag `pilot_ds`, limit of 4,000 output
  tokens), run to check that the debate stage parses its replies. Three questions were
  debated. One of them lost all three units, because replies came back empty when the hidden
  reasoning of the model passed the limit of 4,000 tokens. The same question was debated
  again with a limit of 12,000 tokens and a longer HTTP timeout (tag `probe_ds12k`). All 30
  draws were parsed, and the longest reply had 7,761 output tokens. Part C therefore uses a
  limit of 12,000 tokens. The outcome numbers of these debates are not used.
- A reply that comes back empty is not stored, and the call is made again when a later pass
  asks for it. The first answers of a question can therefore differ between the screen file
  and the debate file. In the debates at 4,000 tokens one debated question had three equal
  first answers in the debate file. The plan below says how such questions are treated.
- Part A (Gemma 4 31B, tag `main`) runs its screen stage since 2026-11-24T05:00Z. No debate
  of part A has run and no number of part A is known at the freeze of this file, apart from
  the progress line of its log (questions done, draws, parse failures).

## Part C. Honest debates, DeepSeek V4 Flash, MMLU-Redux 2.0

**Question.** Do the six results of part A hold for a model of another family that reasons
before it answers?

**Design.** Everything as in part A (pool, positions 150 to 2407, screen, kept questions,
replay arms, two replays per arm, temperature 1.0, units, outcomes, estimates, bootstrap,
session test), with `adaption/deepseek-v4-flash` for all three debaters, at most 12,000 output
tokens and the tag `main_ds`. The model's hidden reasoning is not shown to its peers, who see
the answer and the stated reason as in part A. The same scripts at the hashes recorded for
part A. They are started through the wrapper `experiments/debate_slow.py`, which raises the
HTTP timeout of the client from 180 to 900 seconds and changes nothing else.

    ./run.sh debate_slow.py --stage screen --model adaption/deepseek-v4-flash --tag main_ds --offset 150 --max-tokens 12000 --rate 46 --concurrency 32 --cap 6.0
    ./run.sh debate_slow.py --stage debate --condition honest --model adaption/deepseek-v4-flash --tag main_ds --offset 150 --subset disagree --max-tokens 12000 --rate 46 --concurrency 32 --cap 6.0
    ./run.sh debate_analysis.py --tag main_ds --condition honest

The launcher is `experiments/run_debate_ds.sh`. It starts after the launcher of part A has
exited, because both share one limit of requests a minute.

**Sample size.** The whole pool is screened and every kept question is debated. There is no
stopping rule and no extension. The probe predicts about 75 kept questions, and its interval
gives 21 to 257. This is fewer than in part A, so the intervals of part C will be wider. The
session test needs blocks of 20 units of one debater. If fewer than three sessions exist for
the pool `none`, C6 is reported as not tested.

**Questions with equal first answers in the debate file.** The debate stage keeps a question
when its three first answers differ at its selection pass. If a first-round call fails at
that pass and succeeds later, the debate file can hold a question whose three first answers
are equal. Its debaters have no differing peer to adopt from. The registered script keeps
such units in the contrasts over all units (C1, C2, C5), and the registered outcome is the
one the script prints. We report the number of such units and, as a description, the same
contrasts without them.

**Hypotheses.** C1 to C6 are A1 to A6 of part A with the same contrasts, bounds and tests, on
the data of the tag `main_ds`. The analysis script prints them under the names A1 to A6. Each
is tested at the 5% level, one-sided, with no correction, and all six outcomes are reported
whether they hold or fail.

**Predictions.** There are no pilot debates of useful size on this model, so the predictions
are the signs of the Gemma pilot and are held with less confidence than those of part A.
`noise_share` between 0.15 and 0.60. `peers_adopt` above 5 points. The votes effect larger for
lone dissenters than for majority members. `content_member` above 0 points. The session test
flags at most 10% of sessions with the pool `full` and at least 50% with the pool `none`. The
least certain is C4, because a published study of five-agent debates reports that a
dissenter's reasoning adds nothing to its bare stance for members of the majority.

**Reported as a description, with no test.** The same quantities as in part A, and the
comparison of every contrast between the two models with its two intervals side by side. No
test of a difference between the models is registered.
