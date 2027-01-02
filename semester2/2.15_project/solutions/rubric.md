# Rubric — Project 2, the retrieval budget, three ways

100 points: analysis 40, statements 20, report 28, talk 12. Each criterion has three levels. **Full** earns all its points, **partial** half (rounded down), **not yet** none. Mark yourself first; then compare with the reviewer's form. Where the two disagree, the reviewer is right about the report and you are right about the code.

**Two gates.** Without both, the project is not passed whatever the points:

- **G1, reproducible.** The notebook runs from a clean checkout after Project 1's, `tests/test_lab.py` passes, and a second run gives the same `results.json`.
- **G2, honest.** No simulated or assumed number is presented as measured, and no conformal statement about new flights is made from fewer flights than its level needs.

**Pass:** 70 of 100, no category below half (analysis 20, statements 10, report 14, talk 6), both gates.

## Analysis (40)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| A1 | GUM interval | 6 | Rebuilt from Project 1's inputs and in agreement with it; normal and Monte Carlo interval compared, the difference explained by the rectangular term and judged against the Monte Carlo error | Agreement shown, comparison without explanation | Numbers copied from Project 1 |
| A2 | Bayesian interval | 9 | State, prior and model parameters explicit; matrix form checked; averaging kernel at both scales; conditional, with $S_f$ and marginal versions compared with the budget and the differences explained, including the bias of averaged pixel posteriors | One scale only, or the three versions reported without explanation | $\hat S$ given as the uncertainty |
| A3 | Conformal interval | 10 | Flight as the unit with the correct rank; the proof of section 5C reproduced; effective number of scores for several $K$ and $m$; own number of flights and what it allows | Correct rank, no study of the effective number; or the proof with a gap | Pixels or plots pooled as if exchangeable |
| A4 | Failures demonstrated | 9 | One per method, each traced to a named effect with its size, each with the check that would or would not have revealed it | Three failures, one of them unexplained; or two explained | Failures asserted |
| A5 | Comparison on equal terms | 6 | Same flights, level and scale; coverage with spread between campaigns, width and interval score; the reason why conformal varies less between campaigns | Coverage and width only | Methods compared on different data |

## Statements (20)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| S1 | The statement table | 10 | For each interval: conditioning, an assumption that could be false, the average, what breaks it, a demonstrated number; consistent with the text | One column generic ("the model is right") or one average missing | Names of methods with adjectives |
| S2 | Labels and validation | 6 | For each label type the errors it contains and lacks, shown in simulation; $\zeta$ and $E_n$ with the flight as the unit and the effective number of comparisons; untested rows listed | Labels discussed without a demonstration, or comparisons counted by plot with the limitation stated | "Validated on 5120 pixels" |
| S3 | Evidence kept apart | 4 | Stand-in, simulation and own data labelled in every table, figure and conclusion | Labelled in the tables, lost in the text | Mixed |

## Report (28)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| R1 | Argument | 7 | A reader can go from the question to the recommendation without the notebook; each section answers one question | Complete, but ordered by milestones | A lab diary |
| R2 | Tables and figures | 6 | The four tables and at most four figures, readable without the text: level, scale, unit, source of evidence | Present, with gaps in captions; or more than four figures | No statement table |
| R3 | Language of uncertainty | 6 | Every "90 %" says of what and over what; frequentist, posterior and conformal statements phrased as what they are | Mostly right, with lapses such as "assumption-free" or "probability that the interval is right" | One phrasing for all |
| R4 | Recommendation and limitations | 5 | One interval with the sentence beside it, the number of flights that would change it, the row no measurement would detect | Recommendation without its sentence | None, or "use all three" |
| R5 | Form | 4 | Six pages or fewer, abstract with numbers, sources for Type B figures and the prior, every number traceable to `results.json` | Up to seven pages, or a few untraceable numbers | Longer, or numbers that differ from `results.json` |

## Talk (12)

| | Criterion | Points | Full | Partial | Not yet |
|---|---|---|---|---|---|
| T1 | Message and structure | 5 | Three promises told apart in plain words, and one recommendation | The promises are there, buried under the methods | A tour of the notebook |
| T2 | Failures and the statement table, explained | 4 | Each failure told as cause, number and warning sign; the table read out | Shown and summarised, not explained | Numbers read aloud |
| T3 | Time and questions | 3 | 14 to 16 minutes; the always-asked question (which interval for a map) answered with its caveat | 16 to 18 minutes, or a vague answer | Over 18 minutes, or no answer |

## Recording the result

Write the four category scores and the total into `log/progress.yaml` under the project, with the date and the name of the reviewer. Each criterion marked "partial" or "not yet" becomes one line in `log/errors.md`, typed as in any week.
