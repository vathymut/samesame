# Testing API

Each test compares one score per observation across two samples: a reference
(`source`) and a sample under review (`target`). `test_shift` is a two-sided
screen for rank-based separation — do target scores tend to rank above or
below source scores? `test_harm` is a focused one-sided test for movement
toward the score tail you declare harmful with `worse` before testing.

Start unweighted. Reach for weights only when poor overlap is a real
concern — see [Weighting](weighting.md). For guidance on which test to use,
see [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md). For the
weighted-AUC statistic, see
[How the harm test works](../explanation/harmful-shift-statistic.md).

## Public functions

::: samesame.shift.test_shift
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.shift.test_harm
    options:
      show_root_heading: true
      heading_level: 3

## Public result classes

::: samesame.shift.ShiftResult
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.shift.HarmfulShiftResult
    options:
      show_root_heading: true
      heading_level: 3

## Public enum

::: samesame.shift.Worse
    options:
      show_root_heading: true
      heading_level: 3
