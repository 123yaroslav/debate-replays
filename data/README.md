# Verify the reported estimates

Run `python3 tools/verify_headlines.py data` with Python 3.11 or newer and NumPy installed. Replace `data` with the directory containing both CSV files if necessary. The script runs offline and exits with an error if a checked estimate differs from the paper at the reported precision.

## Argument pairs

Each of the 214 rows in `arguments.csv` represents one decision in which two of three judges agreed. Topic indices run from 1 to 16. The same indices apply to each model. Qwen has no qualifying decisions in two topics. Both topics remain in the bootstrap.

| Column | Meaning |
| --- | --- |
| `none`, `votes` | Adoptions out of eight replays without peer replies and eight with bare votes, respectively |
| `mentions` | Adoptions after votes with a word-list hit, a positive label from at least one of the three labellers, or a missing label |
| `random`, `no_source` | Adoptions with the two letters presented as random draws or as assertions without a named source |
| `random_draws`, `no_source_draws` | Readable replays for each exploratory control, either three or four |

An adoption means the lone dissenter switched to the majority choice. Divide each adoption count by its own denominator, then average the rates over decisions. Divide the total mention count by the total adoptions with votes. Every main decision has eight readable draws per condition, so this gives the same mention rate as the ratio of the two per-decision means.

For each baseline, subtract the mention rate from `max(0, 1 − baseline adoption / vote adoption)`. The verifier draws 16 topics with replacement 10,000 times using NumPy's default generator with seed 20261214. Each selected topic brings in every decision and all four conditions. It checks the estimates and percentile intervals against the paper, including the sensitivity analysis.

## Exam replies

Each row in `exams.csv` aggregates one model's adoptions after bare votes with both explanation and trace labels. Gemma evaluated the texts separately. The two mention counts use the same denominator, `adoptions`. The table covers 872 paired replies, and a single exam item can contribute several replies.

The counts support numerical replication. They contain no questions, generated text or individual labels. Checking the labels requires the underlying replies and annotations. If you have the full supplement, run `python3 tools/verify_headlines.py debate_replays.zip --export reconstructed` to rebuild both CSV files directly from those records. The same command accepts the extracted `debate_replays` directory.

## Sampling the argument pairs

The [seeded sampler](../research/PROMPTS.md#which-pairs-entered-the-study) targeted 500 pairs and selected 499. It used 998 of the 1,038 distinct normalized arguments in UKPConvArg1Strict. None of the 11,650 source pairs connected two of the remaining 40 arguments. A different selection can reach 510, but would require replacing pairs and collecting new judgments.

To check the original selection and order, download the [UKPConvArg1Strict CSV directory](https://github.com/UKPLab/acl2016-convincing-arguments/tree/master/data/UKPConvArg1Strict-CSV) and run `python3 tools/check_pool.py /path/to/UKPConvArg1Strict-CSV` from the repository root.

For example, DeepSeek switched 209 times with votes and 45 times without them. We counted 97 switches with a peer reference or missing label. The gap in percentage points is `100 × (209 − 45 − 97) / 209 = 32.1`. A group estimate cannot identify what caused an individual switch.
