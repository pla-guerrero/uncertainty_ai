# Project 2 — the retrieval budget, three ways: brief

Two weeks, 20 h, almost all practice. One short proof (section 5C) extends Week 2.11; everything else assembles Weeks 2.4, 2.8, 2.11 and 2.14 on the budget of Project 1. The result is written so that it can go into a thesis chapter.

Files in this folder:

| File | What it is for |
|---|---|
| `brief.md` | this file: the task, the plan, the required analyses, how each deliverable is checked |
| `project.ipynb` | the starter notebook, organised by the milestones M0 to M7 below; generated from `project_master.py` |
| `report_template.md` | skeleton of the 6-page report |
| `talk_outline.md` | outline of the 15-minute talk |
| `review_form.md` | one page for the person who reads your report |
| `tests/test_lab.py` | checkpoints for `results.json`, on the stand-in and on your data |
| `solutions/` | reference notebook, reference report on the stand-in, rubric. Open after M7, not before |

## 1. The question

> **A 90 % interval for the retrieved fluorescence can come from a GUM budget, from a posterior, or from conformal calibration. What does each guarantee, under which assumption, and which statement can be defended for this instrument?**

Three intervals with the same number beside them make three different statements. The heart of the project is one table, the **statement table**: for each interval,

1. what it **conditions on**;
2. under what **assumption** it covers;
3. over what the coverage **averages**;
4. what **breaks** it;
5. the failure you **demonstrated**, with its number.

A complete answer also compares the three on the same plots, validates them against references, and says which rows of the budget no available label can test.

## 2. Input and scope

**Input.** The `results.json` of Project 1: noise model, calibration posterior with its $4 \times 4$ covariance, the sizes of the assumed effects, the ranked budget. The notebook reads it from `semester1/1.15_project/`. Run Project 1 on the same data first. Its assumed rows stay assumed here.

**In scope.** The reference route of Project 1, per pixel and per mean of a plot of $16 \times 16$ pixels; 90 % intervals throughout. The level is 90 % and not 95 % because a conformal interval over flights needs $K + 1 \ge 1/\alpha$: nine flights with labels at 90 %, nineteen at 95 %.

**Out of scope.** Conditional coverage and weighting for a known shift (*Conformal prediction II: conditional coverage, shift*), methods for dependent data and risk control (*Conformal prediction III: dependence, risk control*), calibration tests (*Calibration II: tests, multicalibration, decision calibration*), orthomosaics and maps (Semester 3). If you have worked through those weeks, use them in the discussion; no deliverable requires them.

## 3. Three kinds of evidence

Keep them apart in every table and figure.

| Evidence | What it is | What it can show |
|---|---|---|
| The stand-in's flights | Generated frames with known truth; **one** flight with a reference. Contains noise, one calibration error, the filter shift with angle | Whether the code is right; failures that occur within one frame |
| The simulated campaign | Many flights drawn from the full budget of Project 1. A teaching model in which the budget is right unless a cell says otherwise | What an interval does under stated conditions, including over flights |
| Your data | Flights with a reference; no truth over vegetation | Whether the rows that a null test exercises are of the stated size |

A coverage from the simulated campaign is a property of the method under the assumed budget. It is not evidence about your instrument, and the report must not let a reader think so.

## 4. Plan

Ten sessions of 2 h. Log the hours in `log/hours.csv` as in any week.

| Day | Milestone | Work | Hours |
|---|---|---|---|
| 1 | M0 | Read this brief. Write the statement table by hand, before any number. Write the proof of section 5C closed-book. Check that Project 1's results are those of the data you will use | 2 |
| 2 | M1 | Retrieval and budget rebuilt compactly; agreement with Project 1; normal and Monte Carlo intervals | 2 |
| 3 | M2 | Optimal estimation per pixel and per plot; the averaging kernel; conditional, with model-parameter error, marginal | 2 |
| 4 | M2, M3 | The posterior that learns the band depth; its failure. Labels from zero targets and injection; random split | 2 |
| 5 | M3, M4 | The panel in the centre of the frame. The simulated campaign, and its check against the budget | 2 |
| 6 | M5 | Three intervals in new flights; the number of calibration units | 2 |
| 7 | M6, M7 | Labels and shift; validation with $\zeta$ and $E_n$; the statement table, revised. Run on own data. Freeze the numbers: tests pass | 2 |
| 8 | Report | Sections 1 to 4 of `report_template.md`, with the statement table | 2 |
| 9 | Report | Sections 5 to 7, figures, abstract. Check every number against `results.json`. Send the report and `review_form.md` to the reviewer | 2 |
| 10 | Talk, review | Prepare and give the talk (`talk_outline.md`). Answer the review in writing. Mark yourself against `solutions/rubric.md`; update `log/progress.yaml` | 2 |

Analysis 14 h, report 4 h, talk and review 2 h. If the analysis overruns, cut the sensitivity cell of M7 and the repair row of M5, in that order, and say so in the report. Do not cut the statement table or a demonstrated failure.

## 5. Required analyses

The criteria with numbers apply to the stand-in and the simulation and are checked by `tests/test_lab.py`. On own data the same quantities are reported and the criteria become claims to defend.

### A. The GUM interval (M1)

$\hat F \pm 1.645\,u(F)$ and the 5 % and 95 % quantiles of a Monte Carlo run with at least 4000 draws, for the *exercised* and the *full* budget of Project 1.

- *Accepted when:* $u(F)$ per pixel and per plot agrees with Project 1 within 2 %; the coverage factor of the Monte Carlo interval is reported and its difference from 1.645 explained by the shape of the leading term.
- *Failure to demonstrate:* an effect missing from the table. In M3, one band depth for a wide field of view; in M5, the budget without its assumed rows, in a new flight.

### B. The Bayesian interval (M2)

Optimal estimation (Week 2.4) with state $(R, F)$, $R$ the reflected radiance on the continuum. Band depth, calibration and path are model parameters $\mathbf b$. Three versions: conditional on $\hat{\mathbf b}$ ($\hat S$), with model-parameter error ($\hat S + S_f$), and with $\mathbf b$ integrated out.

- State the prior with its numbers and its effect: the averaging kernel per pixel and per plot.
- *Accepted when:* the scalar update agrees with the $2 \times 2$ matrix form; the plot-scale posterior with $\mathbf b$ agrees with the budget, or the difference is explained; the report says where the two really differ.
- *Failure to demonstrate:* a misspecified model with a narrow posterior. A model that learns the band depth from the reflectance pattern of a plot, assuming a constant $F$; show its coverage where the assumption holds and where it does not, and what its residual test says.

### C. The conformal interval (M3, M5, M6)

Score $|\hat F - y|/u$ with $u$ from the budget. Labels from a zero-fluorescence target and from injected fluorescence. The unit of calibration is the **flight**.

**Claim.** Let $K$ calibration flights and one new flight each have $m$ plots, with score vectors $\mathbf s_1, \dots, \mathbf s_{K+1} \in \mathbb R^m$.
**Assumptions.** **C1** The vectors $\mathbf s_1, \dots, \mathbf s_{K+1}$ are exchangeable. **C2** The score function was fixed without looking at these flights. Let $k = \lceil (1 - \alpha)(K + 1)m \rceil$ and let $\hat q$ be the $k$-th smallest of the $Km$ calibration scores, $\hat q = \infty$ if $k > Km$. Then the expected fraction of plots of the new flight with score at most $\hat q$ is at least $1 - \alpha$.

*Derivation.* If $k > Km$ the fraction is 1. Otherwise let $T$ be the $k$-th smallest of all $(K + 1)m$ scores. Adding scores to a set cannot raise its $k$-th smallest element, so $T \le \hat q$, and it is enough to bound the fraction with score at most $T$. Let $N_j$ be the number of scores of flight $j$ that are at most $T$. By definition of $T$, $\sum_{j=1}^{K+1} N_j \ge k$. $T$ is a symmetric function of the flights, so by C1 all $N_j$ have the same expectation, which is therefore at least $k/(K + 1)$. The expected fraction in the new flight is $\mathbb E[N_{K+1}]/m \ge k/((K + 1)m) \ge 1 - \alpha$. $\qquad\blacksquare$

Nothing is assumed about the dependence between the plots of one flight. For $m = 1$ this is the lemma of Week 2.11. The rank is finite only if $1 - \alpha \le K/(K + 1)$. The bound is conservative for small $K$, because the $m$ unknown scores of the new flight are treated as if they were all large. The coverage is an average over calibration sets, new flights and the plots within them.

- *Accepted when:* the coverage over simulated new flights is between 90 % and 96 % with $K = 20$; the variance of the coverage is translated into an effective number of scores for several $K$ and $m$; your own number of labelled flights is stated with what it allows.
- *Failures to demonstrate:* calibration on plots of one flight; calibration on a panel in one part of the frame. Pixels of one frame share the band depth and the calibration, so their number is not the size of the calibration set.
- State what each kind of label cannot validate, and show it for one error the labels do not contain.

### D. Comparison and validation (M5, M7)

- The seven intervals of M5 on the same simulated flights: coverage, spread between campaigns, mean width, interval score.
- $\zeta$ and $E_n$ (Week 2.14) for the null test on the data and for a simulated validation campaign, with the flight as the unit; the rejection rate of a test that counts comparisons, and the effective number of comparisons.
- *Accepted when:* the report states for each validation which rows of the budget it exercises and how many independent comparisons it contains.

### E. The statement table (M0, M7)

- *Accepted when:* no cell is empty; each "covers if" is an assumption that could be false; each "demonstrated" contains a number from `results.json`; and the version of M0 is kept in the appendix beside the final one.

### Required figures and tables

| | Content | From |
|---|---|---|
| Table 1 | the statement table | M7 |
| Table 2 | the three intervals on the data: width per pixel and per plot, coverage against the truth where there is one | M1, M2, M3 |
| Table 3 | the seven intervals in new flights: coverage, spread between campaigns, width, interval score | M5 |
| Table 4 | labels: which errors each kind contains; coverage on vegetation in the three worlds | M6 |
| Figure 1 | the posterior with a learned band depth, per plot, with the truth | M2 |
| Figure 2 | map of the error with one band depth, with the calibration panel outlined | M3 |
| Figure 3 | coverage of the seven intervals with the spread between campaigns | M5 |
| Figure 4 | effective number of calibration scores against $Km$, one line per $K$ (to be drawn from `calibration_units`) | M5 |

## 6. When your data lack an item

| Missing | What the notebook does | What you do |
|---|---|---|
| Results of Project 1 on the same data | Stops if there are none; prints a warning if they come from the other data set | Run Project 1 first |
| A reference in the flight | Runs M4 to M7 in simulation only | There is no label at all, hence no conformal interval and no null test. Say so, and plan the reference |
| Nine flights with a reference | Reports an infinite conformal quantile for the next flight | This is the result. State the largest level your $K$ allows, $K/(K + 1)$, and what the GUM interval rests on instead |
| Nine or more flights with a reference | Uses the null test of each as its scores (M3, step 3) and returns $\hat q$ | Check that the flights are exchangeable: same season, same flight plan, no selection |
| At least four reference frames in a flight | Skips the null test and the injection for that flight | Take at least ten frames of the reference |
| A flight with irradiance and no reference | Skips the scene-based posterior | Use the stand-in for that failure and say so |
| Truth over vegetation | Skips every comparison with a truth map | This is the normal case. The labels of M3 are what you have; Table 4 says what they miss |

Never write into the data folder. Never commit raw data.

## 7. Deliverables and how each is checked

| Deliverable | Where | Checked by |
|---|---|---|
| Reproducible code | `project.ipynb`, run to its last cell; `results.json` | `python -m pytest semester2/2.15_project/tests/test_lab.py -q` passes on the stand-in and on your data. A second run gives the same `results.json` (all seeds fixed). Rubric, criteria A1 to A5 |
| Report, 6 pages | `report.md` or `report.pdf` in this folder | Every number in it is found in `results.json` or derived from it in one stated step. Rubric, criteria R1 to R5. The human review |
| Talk, 15 minutes | slides in this folder; given to at least one listener or recorded | Rubric, criteria T1 to T3. Time it: over 16 minutes loses points |
| One human review | `review_form.md`, returned and committed as `review_<name>.md` | You answer every point in writing, in half a page, and change the report where the reviewer is right |

**Pass.** 70 of 100 on `solutions/rubric.md`, with no category below half and both gates met: the code reproduces, and no simulated or assumed number is presented as measured.

**Then.** Compare with `solutions/reference_report.md`. Differences in approach are welcome; differences in numbers need a reason.

## 8. Sources

- JCGM 100:2008 (GUM) and JCGM 101:2008 (Supplement 1) for the budget, the coverage factor and the Monte Carlo interval.
- Rodgers, *Inverse Methods for Atmospheric Sounding*, for optimal estimation and the error decomposition.
- Vovk, Gammerman and Shafer, *Algorithmic Learning in a Random World*, and Angelopoulos, Barber and Bates, *Theoretical Foundations of Conformal Prediction*, for exchangeability and split conformal prediction.
- ISO 13528 for the $\zeta$ and $E_n$ scores.
- The notes of Weeks 1.9 (misspecification), 2.4, 2.8, 2.11 and 2.14, and the report of your Project 1.
