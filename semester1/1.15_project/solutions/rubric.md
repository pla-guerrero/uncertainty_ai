# Rubric — Project 1, the instrument budget

100 points: analysis 40, validation 20, report 28, talk 12. Each criterion has three levels. **Full** earns all its points, **partial** half (rounded down), **not yet** none. Mark yourself first; then compare with the reviewer's form. Where the two disagree, the reviewer is right about the report and you are right about the code.

**Two gates.** Without both, the project is not passed whatever the points:

- **G1, reproducible.** The notebook runs from a clean checkout to its last cell, `tests/test_lab.py` passes, and a second run gives the same `results.json`.
- **G2, honest.** No assumed number is presented as measured, and no number from the stand-in is presented as a property of the instrument, in the report, the tables or the talk.

**Pass:** 70 of 100, no category below half (analysis 20, validation 10, report 14, talk 6), both gates.

## Analysis (40)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| A1 | Measurement model and effects table | 10 | Both routes written as functions of signals, calibration parameters and band depth or reference ratio. Every effect has a size, an evaluation type, a distribution and a correlation form along bands, pixels, frames and flights, each justified; the table drives the code | The model is complete, but the table lacks a dimension or several justifications, or it is printed and the code does not use it | The FLD in radiances only; a list of sizes without structure |
| A2 | Bayesian calibration of both cameras | 8 | One joint posterior of the four parameters, noise covariance built from the calibration's own effects, scale kept as a separate term; full covariance reported and used; prior stated and its influence quantified; common and differential mode of the gains derived | Cameras fitted separately or the covariance reported and then not propagated; prior stated without its influence | Least-squares lines with standard errors; no covariance |
| A3 | Law of propagation | 8 | Variance per pixel per effect and covariance of the plot means, with the structure between pixels carried correctly; sensitivities checked (analytic against numerical, or against the modes of Week 1.6) | Correct per pixel; plot means by a shortcut that is right only for some rows, with the limitation stated | Plot uncertainty as pixel uncertainty over $\sqrt N$ for all rows |
| A4 | Monte Carlo and comparison | 6 | All effects drawn jointly through the same function with their stated distributions; agreement quantified against the Monte Carlo error; shift of the mean judged against its standard error; the non-linear input identified with its second-order term | Monte Carlo run and compared, without a tolerance, or with Gaussian draws for everything | No Monte Carlo, or one that does not share the measurement function |
| A5 | Ranked budget and sensitivity | 8 | Per route and per scale: contributions, shares, three largest; the rule between the scales explained; mean over flights from the structure; the weakest assumption varied and the effect on total and ranking reported | Budget for one scale or one route only, or no sensitivity analysis | A total without its parts |

## Validation (20)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| V1 | Tests against a known truth | 8 | At least one test with a known answer at pixel level and at plot level, the latter with the covariance between plots: coverage and $\chi^2$ reported with their own uncertainty (counts, degrees of freedom) | A known-truth test at one scale only, or plot means tested as if independent | Agreement of the two propagation methods offered as validation |
| V2 | Failures and blind spots | 7 | Every failure met is reported, traced to a named effect and repaired in the model; for each test the report says what it cannot see, and which rows of the budget remain unchecked | Failures repaired but not reported, or blind spots stated in general terms only | A row enlarged until the test passed; or no failure analysis |
| V3 | Labelling | 5 | Exercised and assumed rows are distinguished in every table and figure; stand-in results are labelled as synthetic; the report states what a passed test does and does not establish | Labelled in the tables, lost in the text or the figures | One budget, unlabelled |

## Report (28)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| R1 | Reads as a methods section | 6 | A reader from the field could reproduce the budget from the text: measurand, model, data, calibration, propagation in that order, every symbol defined, every choice given a reason | Complete, but the order follows the notebook and some choices are unexplained | A lab diary |
| R2 | Tables and figures | 6 | The four tables and at most four figures, each readable without the text: units, scale (pixel or plot), labelled axes, measured against assumed | Present, with gaps in captions or units; or more than four figures | The budget is not shown as a table |
| R3 | Statements of uncertainty | 5 | Standard uncertainty throughout, intervals with coverage, two significant digits, shares of $F$ with the value of $F$, "error" and "uncertainty" used as defined | Mostly right, with lapses such as "accuracy" or an interval without coverage | Uncertainties without unit or meaning |
| R4 | Limitations and sensitivity | 6 | The weakest assumption with numbers; the out-of-scope effects that matter for this instrument; what would make the budget traceable; the next measurement | Generic caveats with some numbers | None, or caveats that contradict the abstract |
| R5 | Form | 5 | Six pages or fewer, abstract with numbers, consistent notation, sources for every Type B figure, every number traceable to `results.json` | Up to seven pages, or a few untraceable numbers | Longer, or numbers that differ from `results.json` |

## Talk (12)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| T1 | Message and structure | 5 | One message, stated at the start and the end, with the two scales kept apart; each slide makes one statement | The message is there, buried under the method | A tour of the notebook |
| T2 | The budget and the validation, explained | 4 | The budget figure and one validation figure are read out properly: axes, largest terms, measured against assumed, what the test shows and does not show | Figures shown and summarised, not explained | Tables of numbers read aloud |
| T3 | Time and questions | 3 | 14 to 16 minutes; the always-asked question (the number trusted least) answered with a number and a way to measure it | 16 to 18 minutes, or a vague answer | Over 18 minutes, or no answer |

## Recording the result

Write the four category scores and the total into `log/progress.yaml` under the project, with the date and the name of the reviewer. Each criterion marked "partial" or "not yet" becomes one line in `log/errors.md`, typed as in any week.
