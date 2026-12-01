# How to fix common mistakes

**Task:** avoid the three mistakes that invalidate a result.
**You need:** a chosen test plus an oriented score.
**Prerequisites:** choose a test and a score tied to the outcome you care about.

Check these three points before you run a test. Each fix takes one minute, saves a rerun, and protects the result.

## 1. Orient the score for `Dsos`

Name the harmful direction before you test. `Dsos` needs one direction: higher scores must mean more harm. See the score examples in [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md).

## 2. Keep inputs out of sample

Derive model scores from held-out, out-of-bag, or cross-fitted predictions. For weighting, estimate domain probabilities out of fold. See [Monitor model scores](../tutorials/monitor-credit.md) and [Common-support weighting](../explanation/common-support-weighting.md) for these steps in context.

## 3. Gate each weighted result on ESS

Read `.ess` before you read any weighted p-value. Low ESS means low precision. See the ESS gate in [API Weighting](../reference/weighting.md).

## Expected outcome and troubleshooting

- **Oriented score plus out-of-sample inputs:** the p-value tests the stated question.

**Recap:** you oriented the score, kept inputs out of sample, and gated on ESS. Trust grows from clean setup.

## Next steps

1. Run [Quickstart](../tutorials/quickstart.md).
2. Read [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md).
3. Read [Report a result](report-a-result.md). It records seed and counts.

--8<-- "snippets/abbreviations.txt"
