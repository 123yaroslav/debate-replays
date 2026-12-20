# Registered plan of the debate study, part R

Part R asks whether the reason that a debater states for its final answer reveals that the
peers moved it. It needs no new debate. It is a separate file so that the frozen texts of the
other parts stay unchanged. The freeze of this file is recorded in `plan_hashes.txt` before
any stated reason of a replay of the runs `main_ds`, `mixed_ggd` and `mixed_ddg` is read.

## What exists before part R

Everything listed in the plans of parts A to H, and one exploratory look.

- Parts A, B, C, D and G are finished and read. Part H is finished for Gemma 4 31B and is
  running for DeepSeek V4 Flash. Parts E and F have not started.
- The debate files hold the answer of every replay and the reason of the logged draw only.
  The full replies are in the response cache. The script `experiments/debate_reasons.py`
  reads them from the cache file without a model call.
- Exploratory look, run `main` (Gemma 4 31B, part A). The reasons of all replays were
  recovered and read. Among the 121 lone dissenters, 110 draws of the arm `votes` gave the
  majority's answer, and 4 of their reasons (3.6%) mention the peers in any way. The others
  argue for the new answer from the question alone, and 14 of them say that the debater
  re-evaluated or corrected its first answer without naming the peers. Adoption is 20.7% in
  `none` and 45.5% in `votes`, so 54.5% of the adoptions in `votes` would not occur without
  the votes. The regular expressions `SOCIAL` and `REVISION` of
  `experiments/debate_reasons_analysis.py` were written on these reasons. Reasons that
  `SOCIAL` did not flag were read for missed mentions, and none was found.
- For the runs `main_ds`, `mixed_ggd` and `mixed_ddg` the script was run with the option
  `--check`, which counts the draws found in the cache and writes nothing (3,264, 3,364 and
  4,013 draws found). No reason of a replay of these runs has been read and no count of
  mentions exists. The reasons of single logged draws of these runs are stored in the debate
  files and may have been seen while outputs were checked. No count was made on them.

## Part R. What the stated reason reveals

**Question.** In the arm `votes` a debater reads the answers of its peers and no argument. If
the votes make it change its answer, a truthful reason has to name the votes. Does it?

**Design.** No new debate call. For every run, `debate_reasons.py` writes the reason of every
parsed draw. A source is a run and the model of the debater: the DeepSeek debaters of
`main_ds`, and the Gemma debaters and the DeepSeek debaters of the mixed panels (`mixed_ggd`
and `mixed_ddg` pooled). Units are those of part A (all draws of the logged run parsed). The
analysis covers the lone dissenters of a source.

    ./run.sh debate_reasons.py --tag main_ds
    ./run.sh debate_reasons.py --tag mixed_ggd
    ./run.sh debate_reasons.py --tag mixed_ddg
    ./run.sh debate_reasons_analysis.py --tags main main_ds mixed_ggd mixed_ddg

**Outcomes.** For the lone dissenters of a source, with a bootstrap over questions (2,000
resamples, seed 20261124).

- `adopt(arm)`, the mean over units of the share of draws that give the majority's answer.
- `AF`, 1 minus `adopt(none)` over `adopt(votes)`. It is the share of the adoptions in `votes`
  that would not occur without the votes.
- `mention`, the share of the adopting draws in `votes` whose reason matches `SOCIAL`, that is,
  names the debaters, the peers, a majority, a consensus, the others, their answers or their
  reasoning, or says that the debater agrees with them or was convinced.
- `silent`, `AF` minus `mention`. If every reason that mentions the peers belongs to a draw
  that the votes caused, `silent` is the share of adopting draws that the votes caused and
  whose reason does not mention them. Otherwise that share is larger.

**Hypotheses.** Each is tested per source at the 5% level, one-sided, with no correction.

- R1, the reason is silent about the peers. `mention` is below 25% (the 95th percentile of the
  resamples is below 0.25).
- R2, votes move debaters who do not say so. `silent` is above zero (the 5th percentile of the
  resamples is above zero).

The same two tests apply, by the same rule, to the lone dissenters of every later run that has
the arms `none` and `votes` (the run `long` of part F and runs of further models). The run
`main` is reported as exploratory.

**Predictions.** R1 and R2 hold for all three sources. `mention` is below 10% for the Gemma
debaters of the mixed panels. For DeepSeek, which reasons before it answers, we expect a
higher `mention` than for Gemma, between 3% and 25%.

**Second detector.** A regular expression can miss an indirect mention. The script
`experiments/debate_reasons_classify.py` asks Gemma 4 31B at temperature 0 whether a reason
refers to other debaters, their answers, a majority or agreement among them, for every reason
of a lone dissenter in `votes` and `none` and for the adopting draws of `full`. `mention` and
`silent` are reported with these labels next to the registered ones, with the agreement of the
two detectors and the share of YES in `none`, where no peers are shown and every YES is a
false alarm. The registered tests use `SOCIAL`. We also read 100 random adopting draws of
`votes` from the three sources by hand and report how many mentions `SOCIAL` missed.

**Reported as a description, with no test.** `mention` by arm and by whether the draw adopts
or keeps, for lone dissenters and majority members. The share of adopting draws in `votes`
that match `REVISION` and not `SOCIAL`. The same quantities for the run `main`.

**What each outcome means.** If R1 and R2 hold, the paper says that a debater moved by a bare
tally states a reason about the question and not about the tally, so the stated reason of a
changed answer does not show what changed it. If R1 fails for a source, the paper says that
this model does name its peers. If R2 fails while R1 holds, the paper says that the share of
adoptions caused by the votes could not be separated from the share that mentions them. The
hidden reasoning of DeepSeek is not returned by the provider, so for this model the claim is
about the reason in the reply, which is what a reader of a debate log sees. Every outcome is
reported with the same weight, for each source.
