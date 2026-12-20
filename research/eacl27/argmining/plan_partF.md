# Registered plan of the debate study, part F

Part F runs the second round of the debates of part A again with every first-round reason
expanded to a paragraph. It is a separate file so that the frozen texts of parts A to H stay
unchanged. The freeze of this file is recorded in `plan_hashes.txt` before the first call of
the tag `long`.

## What exists before part F

Everything listed in the plans of parts A to H.

- Parts A and B on Gemma 4 31B (tag `main`) are analysed. Part C (DeepSeek V4 Flash) is at the
  end of its debate stage, its analysis has not run and no result of part C has been seen.
  Parts D, E and H are frozen and have not started. Part G is frozen.
- An earlier design of this part was dropped before it was registered. It asked for a
  paragraph already in the first round, on questions of the MMLU-Pro pool. In two probes of
  its screen (tags `long_probe` and `long_probe2`, 28 questions) no question ended in
  disagreement, 23 had three equal first answers and 5 an unparsed answer. With short reasons
  three copies had disagreed on 4 of 18 such questions. A debater that writes a paragraph
  before it answers disagrees with its copies less often, so that design would have kept too
  few debates.
- A probe of the present design on three pilot debates (tag `expand_probe`). All 9
  expansions named the debater's first answer. The short reasons had 22 to 63 words and
  the paragraphs 90 to 118. One of 81 draws of the second round and 2 of 48 draws of the
  arms of part B were not parsed. On the 5 majority members with all draws parsed the
  dissenter's answer was adopted in 10.0% of the draws of `none`, 10.0% of `dvote`, 20.0% of
  `dplacebo`, 30.0% of `drestate` and 40.0% of `full`. These numbers are exploratory.

## Part F. The same debates with paragraph-length reasons

**Question.** In parts A to E a reason has one or two sentences. Do the results hold when the
debaters read a paragraph of grounds from each peer?

**Design.** Script `experiments/debate_expand.py`. The questions, the first answers and the
positions are those of part A (tag `main`, 139 questions). Every debater is shown its first
answer and its short reason and is asked to state its grounds for that answer in a paragraph
of four to six sentences, in plain text. An expansion counts when it names the debater's first
answer. It is requested up to three times, and a question with a failed expansion is left out.
The second round is then run anew as in part A, with the paragraphs in place of the short
reasons, for the debater's own reason and for the peers' reasons. The reply of the second
round keeps the short form of part A. The arms of part B are run on the new debates with a
restatement that is as long as a paragraph. After its four sentences it names the other
options one by one and says of each that it is not the one that answers the question, until
the word count of the real reason is reached.

    ./run.sh debate_expand.py debate --source main --tag long --rate 46 --concurrency 32 --cap 10.0
    ./run.sh debate_analysis.py --tag long --condition honest
    ./run.sh debate_expand.py arms --tag long --timeout 900 --rate 46 --concurrency 32 --cap 10.0
    ./run.sh debate_arms_analysis.py --tag long
    ./run.sh debate_explore.py --tag long

About 6,200 model calls. Model, temperature, token limit, parser of the second round, retry
rule, units, outcomes and estimates are those of parts A and B.

**Hypotheses.** Each is tested at the 5% level, one-sided, with no correction, with the
contrasts and bounds of parts A and B.

- F1, votes move a lone dissenter more than a majority member (contrast
  `votes_lone_minus_member` of part A).
- F2, content moves a majority member (contrast `content_member` of part A).
- F3, premises move a member (contrast `real_minus_restate` of part B).
- F4, an on-topic reason moves a member beyond the bare vote (contrast `restate_minus_dvote`
  of part B).
- F5, a member follows the reason and not the vote (contrast `crossed_argued_minus_voted` of
  part B).

The hypotheses G1 to G4 of part G are tested on these debates as that plan says.

**Predictions.** F1 holds. F2 holds, with a contrast of at least 5 points. F3 holds, with a
contrast of at least 3 points. F5 holds. We give no prediction for the test of F4 and expect
its contrast between -3 and +8 points. We expect the premise effect of F3 to be at least as
large as with the short reasons (7.4 points), and do not test this. At most 10% of the
questions are left out for a failed expansion.

**Reported as a description, with no test.** All tables and contrasts of parts A and B on the
new debates, each next to its value with short reasons, the length of the short and the
expanded reasons in words, the number of questions left out, and the outcome of the other
hypotheses of part A.

**What each outcome means.** Where a hypothesis has the same outcome as with the short
reasons of parts A and B, the paper says that the result holds for paragraph-length reasons.
Where the outcome differs, the paper reports both and says that the result depends on the
length of the reasons. The expanded reasons are written after the debater has committed to
its answer, and the paper says so. Every outcome is reported with the same weight.
