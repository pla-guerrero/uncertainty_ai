# Rubric — Project 5, a flight plan that looks where the decision is open

100 points: analysis 44, datasheet 12, report 32, talk 12. **Full** earns all points, **partial** half (rounded down), **not yet** none. Mark yourself first, then compare with the reviewer. Which flight wins earns no points.

**Two gates.** Without both the project is not passed:

- **G1, reproducible.** The notebook runs from a clean checkout, `tests/test_lab.py` passes, and a second run on the same machine gives the same `results.json`.
- **G2, sealed and honest.** The pre-registration was committed before M4, deviations and **all earlier runs of the comparison** are listed, and no simulated or assumed number is presented as measured.

**Pass:** 70 of 100 and both gates. The full version also needs half of the points in every category. The minimum viable version leaves out A4, A5, T1 and T2 and is exempt from the rule per category: it can earn at most 70 and passes only if everything in it is right.

## Analysis (44)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| A1 | Reading, objective, opponent | 8 | Four effects with scope; objective checked against the closed form; pattern tuned over all 33 | Opponent not tuned, or scope missing | One noise level |
| A2 | Primary comparison | 9 | Sealed; field as unit; interval, detectable difference, size in per cent; stated cost kept secondary | One element missing | Plots as units |
| A3 | Intervals | 9 | Proof of section 5B; plots and area in all worlds; joint against independent; what calibration cannot repair | Believed world only | Coverage of plots pooled without a unit |
| A4 | Ablation and cases | 10 | Families with correction; three verdicts; each loss with its cause and whether it could be foreseen | Losses listed without cause | Only the favourable cases |
| A5 | Stopping and trial | 8 | Stopping against the best fixed time; number of fields from the scatter; trial plan with independent ground truth and fallback | Comparison with 240 s only, or a trial without numbers | None |

## Datasheet (12)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| D1 | Content | 6 | All fields, coverage with its number of fields, lowest coverage named, generated from `results` | A field vague, or typed numbers | Fields empty |
| D2 | Understood | 6 | The reviewer answered part A of the form correctly from the page alone | One wrong answer, repaired afterwards | Not tried |

## Report (32)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| R1 | Pre-registration | 8 | All fields with reasons, committed in time, followed; expectation compared with the result | Filled in, reasons thin | Reconstructed afterwards (G2 fails) |
| R2 | Reporting rule | 8 | Applied to every comparison and coverage, including open ones | Applied in tables, lost in the text | Point estimates |
| R3 | The pattern's case | 6 | Cases won by the pattern in the abstract and with the same detail; recommendation follows from them | In a table only | Left out |
| R4 | Limits and trial | 6 | What the simulation cannot show; what a trial needs, with the check of the rules for the place of flight assigned to a person | List without consequences | "Should be tested in the field" |
| R5 | Form | 4 | Eight pages or fewer, numbers traceable | Up to ten, or a few untraceable | Longer |

## Talk (12)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| T1 | Message | 7 | A listener can say how large the gain is, when the pattern wins, and when the map is wrong | Two of three | A tour of the notebook |
| T2 | Time and questions | 5 | 14 to 16 minutes; the question about failed calibration answered with the assumption V3 | 16 to 18 minutes | Over 18 minutes |

Write the category scores and the total into `log/progress.yaml`, with the date and the name of the reviewer. Each "partial" or "not yet" becomes one line in `log/errors.md`.
