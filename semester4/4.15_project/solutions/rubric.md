# Rubric — Project 4, from raw frames to a datasheet

100 points: analysis 44, datasheet 12, report 32, talk 12. **Full** earns all points, **partial** half (rounded down), **not yet** none. Mark yourself first, then compare with the reviewer.

**Two gates.** Without both the project is not passed:

- **G1, reproducible.** The notebook runs from a clean checkout, `tests/test_lab.py` passes, and a second run on the same machine gives the same `results.json`.
- **G2, sealed and honest.** The pre-registration was committed before the test days were opened, deviations are listed, and no generated or assumed number is presented as measured.

**Pass:** 70 of 100 and both gates. The full version also needs half of the points in every category. The minimum viable version leaves out A2 (model uncertainty), A5 (repeated campaigns), T1 and T2, and is exempt from the rule per category: it can earn at most 70 and passes only if everything in it is right.

## Analysis (44)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| A1 | Measurement uncertainty | 10 | Seven rows with size, origin and scope; visible part checked over days with an interval; minimum version run on own flights, or the missing items listed | Budget right, check over patches | One total |
| A2 | Model uncertainty | 10 | Weight decay by left-out days; bootstrap over days; spread compared with the error, and the gap stated | Bootstrap over passes, or the gap unmentioned | Spread of seeds called epistemic uncertainty |
| A3 | Calibration and comparison | 10 | Day as the unit, proof of section 5B; family, Holm, detectable difference; adoption rule as sealed | One element missing | Patches as independent cases |
| A4 | Gates and drivers | 6 | Three gates with refusals and false-alarm probability; shares at four supports with an action each | Gates or shares without thresholds or scopes | One of the two missing |
| A5 | Repeated campaigns | 8 | Coverage by unit in two worlds; error bar against both targets; interventions against stated shares | Two of three | None |

## Datasheet (12)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| D1 | Content | 6 | All fields, every number with its unit of repetition, generated from `results` | A field vague, or typed numbers | Fields empty |
| D2 | Understood | 6 | The reviewer answered part A of the form correctly from the page alone | One wrong answer, repaired afterwards | Not tried |

## Report (32)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| R1 | Pre-registration | 8 | All fields with reasons, committed in time, followed; expectation compared with the result | Filled in, reasons thin | Reconstructed afterwards (G2 fails) |
| R2 | Reporting rule | 8 | Applied to every comparison and coverage, including the weak ones | Applied in tables, lost in the text | Point estimates |
| R3 | Instrument | 6 | The table of section 3 of the brief filled in from documents; assumed items marked | Gaps not marked | The generator described as the instrument |
| R4 | Limitations | 6 | Each untested effect with the measurement that would test it; what generated frames cannot show | List without measurements | "Further work" |
| R5 | Form | 4 | Eight pages or fewer, numbers traceable | Up to ten, or a few untraceable | Longer |

## Talk (12)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| T1 | Message | 7 | A listener can say what the level means, where there is no value, and what was not tested | Two of three | A tour of the notebook |
| T2 | Time and questions | 5 | 14 to 16 minutes; the question about the mean of a field answered with the scopes | 16 to 18 minutes | Over 18 minutes |

Write the category scores and the total into `log/progress.yaml`, with the date and the name of the reviewer. Each "partial" or "not yet" becomes one line in `log/errors.md`.
