# Rubric — Project 3, a learned retrieval under shift

100 points: analysis 40, statements 20, report 28, talk 12. Each criterion has three levels. **Full** earns all its points, **partial** half (rounded down), **not yet** none. Mark yourself first; then compare with the reviewer's form. Where the two disagree, the reviewer is right about the report and you are right about the code.

**Two gates.** Without both, the project is not passed whatever the points:

- **G1, reproducible.** The notebook runs from a clean checkout, `tests/test_lab.py` passes, and a second run on the same machine gives the same `results.json`.
- **G2, honest.** No statement about new flights rests on patches of training flights, and no simulated or assumed number is presented as measured.

**Pass:** 70 of 100, no category below half (analysis 20, statements 10, report 14, talk 6), both gates. The sign of the verdict earns nothing and costs nothing.

## Analysis (40)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| A1 | Baseline and repair | 8 | FLD with eight rows, checked against the simulated errors; repair fitted to the same labels with a covariance over flights; both carried through every comparison | Baseline checked, repair missing from some comparisons | Network compared with an FLD without budget |
| A2 | Learned retrievals | 8 | Hybrid and direct network with a learned variance; weight decay chosen on held-out flights of separate campaigns; the choice by patches shown; learned correction plotted inside and outside the range | Chosen by flights, but on flights used later | Chosen on random patches |
| A3 | Propagation and ablation | 10 | Jacobian by automatic differentiation; each row along its own error direction; six variances in three settings; double counting identified; flight mean with correlation forms | Ablation complete, double counting or the flight mean unexplained | One total without parts |
| A4 | Calibration and decision | 8 | Flight as the unit, calibration flights not used for training; visible and hidden part separated; rule applied as fixed, campaigns paired; dependence on the number of training flights | Correct calibration, decision by point estimates | Patches pooled as if exchangeable |
| A5 | Shift | 6 | Three shifts with verdict, support check, null test with its false-alarm rate, recalibration where possible and refusal where not | Coverages without defences | One shift, or none |

## Statements (20)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| S1 | The component table | 7 | For spread, noise, budget and factor: what was computed, what is missing, what it needs, a demonstrated number | One column generic ("model uncertainty") | Names of components only |
| S2 | What labels cannot reveal | 8 | Both claims proved; apparent and true coverage for each world; for every hidden row the measurement that would reveal it; the scale treated apart, since Claim 1 does not apply to it exactly | Table without the proof, or the scale lumped with the others | "Validated by injection" |
| S3 | Evidence and flights kept apart | 5 | Every number with its flights, its label and its origin; the cost of the simulated labels stated | Labelled in the tables, lost in the text | Mixed |

## Report (28)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| R1 | Argument | 7 | From the rule to the verdict without the notebook; each section answers one question | Complete, but ordered by milestones | A lab diary |
| R2 | Tables and figures | 6 | The four tables and at most four figures, readable without the text: flights, label, score, source of evidence | Present, with gaps in captions; or more than four figures | No ablation or no blindness table |
| R3 | Language of uncertainty | 6 | Components named by what was computed; the part covered by a theorem separated from the part that rests on the budget; "better" always with its comparison | Mostly right, with lapses such as "the epistemic uncertainty" for the spread | "Calibrated" without a condition |
| R4 | Recommendation and limitations | 5 | One retrieval for now with the sentence beside its map, the number of flights at which to decide again, the action outside the range | Recommendation without the action outside the range | None, or the network by default |
| R5 | Form | 4 | Six pages or fewer, abstract with numbers, sources for Type B figures, every number traceable to `results.json` | Up to seven pages, or a few untraceable numbers | Longer, or numbers that differ from `results.json` |

## Talk (12)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| T1 | Message and structure | 5 | The verdict with its conditions and with the baseline that won or lost, in plain words | The verdict is there, buried under architecture | A tour of the notebook |
| T2 | Components and blindness, explained | 4 | A listener can say why the ensemble agrees and is wrong, and name one untested error | Shown and summarised, not explained | Numbers read aloud |
| T3 | Time and questions | 3 | 14 to 16 minutes; the always-asked question (use it on the next campaign?) answered with its conditions | 16 to 18 minutes, or a vague answer | Over 18 minutes, or no answer |

## Recording the result

Write the four category scores and the total into `log/progress.yaml` under the project, with the date and the name of the reviewer. Each criterion marked "partial" or "not yet" becomes one line in `log/errors.md`, typed as in any week.
