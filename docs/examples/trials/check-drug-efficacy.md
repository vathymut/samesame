# Is the new drug good enough?

In a clinical trial, "good enough" often means noninferior. A cheaper, faster,
or better-tolerated treatment need not beat the standard — but it should not
leave patients markedly worse off.

`harm_pvalue` asks a related question: is there evidence of adverse shift? It is
not a clinical noninferiority test. It makes no assumption about the score's
distribution and sets no prespecified harm margin (Kamulete, 2022). See [Are you OK?
Test for harmful (adverse) shift](https://vathymut.org/posts/2023-01-03-are-you-ok/)
for why the question matters.

Consider **Bowl**, a cheaper treatment, against **Armanaleg**, the established
standard, in this [SAS case study](https://support.sas.com/resources/papers/proceedings15/SAS1911-2015.pdf).
Patients report relief on a 4-to-16 scale; higher scores are better. Bowl's
mean sits below Armanaleg's (9.4 versus 10.1), but a mean gap alone cannot show
whether more Bowl patients landed at low relief levels Armanaleg rarely shows. With
one score per patient and no model, the harm test asks that tail-focused
question. Orient the score from its meaning before looking at results.

## The data

Load the 70 patient-level relief scores and split them into the reference (`source`) and challenger (`target`) samples. The first 28 scores are Armanaleg; the remaining 42 are Bowl.

```python
import numpy as np

datalines = (
  "9 14 13 8 10 5 11 9 12 10 9 11 8 11 "
  "4 8 11 16 12 10 9 10 13 12 11 13 9 4 "
  "7 14 8 4 10 11 7 7 13 8 8 13 10 9 "
  "12 9 11 10 12 7 8 5 10 7 13 12 13 11 "
  "7 12 10 11 10 8 6 9 11 8 5 11 10 8"
).split()
relief = np.array([float(s) for s in datalines])
armanaleg, bowl = relief[:28], relief[28:]  # source: standard, target: challenger
```

Higher relief is better, so lower scores are harmful. Negate the scores (`-armanaleg`, `-bowl`) before calling `harm_pvalue` so larger values represent more harm.

## Run the two tests

```python
import samesame as ss

rng = np.random.default_rng(12345)
shift = ss.shift_pvalue(source=armanaleg, target=bowl, rng=rng)
print(f"Shift p-value:  {shift:.4f}")    # → 0.2548

rng = np.random.default_rng(12345)
harm = ss.harm_pvalue(source=-armanaleg, target=-bowl, rng=rng)
print(f"Harm p-value:   {harm:.4f}")     # → 0.1441
```

The two tests answer different questions under the same permutation null
(that `armanaleg` and `bowl` labels are interchangeable):

- `shift_pvalue` (`p = 0.25`) checks for two-sided rank discrimination across
  the full relief scale.
- `harm_pvalue` (`p = 0.14`) checks for one-sided movement into the low-relief
  tail, weighting thresholds that Armanaleg rarely falls below more heavily
  (see [How the harm test works](../../explanation/harmful-shift-statistic.md)).

Neither test gives strong evidence against the null, matching the SAS case
study's parametric conclusion that relief under Bowl is *"not appreciably
worse than that of Armanaleg."* Still, failing to reject on 28 versus 42
patients is not proof of equivalence or safety — at this sample size, the
tests have limited power against modest harms.

To see the same two tests on a model score, work through
[Get started](../tutorials/get-started.md).
