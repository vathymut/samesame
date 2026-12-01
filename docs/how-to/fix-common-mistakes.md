# How to fix common mistakes

**Task:** check the setup before you rely on a test result.
**You need:** a test, the values you plan to compare, and the question you want answered.
**Prerequisites:** for `Dsos`, decide which direction means worse before you run the test.

Check these three things before you interpret a result. They help prevent a misleading answer or a rerun.

## 1. Make sure higher values mean more harm

`Dsos` uses a one-sided `greater` alternative to test for a larger tail-weighted AUC. Orient the score so higher values mean more harm; if lower values mean worse outcomes, reverse the sign before testing. Decide what “worse” means first; otherwise the result has no clear interpretation. See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) for examples.

## 2. Use predictions the model did not train on

If a model produced the values, use predictions for cases it did not train on. These can come from a held-out set, out-of-bag predictions, or cross-validation. For weighting, estimate group-membership probabilities out of fold. See [Monitor model scores](../tutorials/monitor-credit.md) and [Common-support weighting](../explanation/common-support-weighting.md).

## 3. Check how much information weighting leaves

Weighting can give a few observations much more influence than the rest. Kish's effective sample size (`ESS`) summarizes that weight concentration as an equivalent equally weighted sample size. Check `.ess` before reading a weighted p-value. If ESS is low, the result is less precise—not reassuring. See [API: Weighting](../reference/weighting.md).

## What a sound setup looks like

- **Clear direction:** the value and the meaning of “worse” agree.
- **Independent predictions:** each model value comes from a case the model did not train on.
- **Usable ESS:** the weighted result retains enough information for your chosen precision standard.

**Recap:** define the concern, keep predictions separate from training, and check information remaining after weighting.

## Next steps

1. Follow [Quickstart](../tutorials/quickstart.md) to run a first test.
2. Use [Report a result](report-a-result.md) to record the setup and result.

--8<-- "snippets/abbreviations.txt"
