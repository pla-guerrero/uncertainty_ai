# Project 1 — the instrument budget: brief

Two weeks, 20 h, almost all practice. Nothing new is taught. The project assembles the methods of Weeks 1.5 to 1.10 into one analysis of one instrument, yours, and writes it up so that it can go into a thesis chapter.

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

> **For my two-camera system, what is the standard uncertainty of the retrieved fluorescence $F$, per pixel and per plot mean, and which three effects dominate it at each of the two scales?**

A complete answer has five parts, and the report has one section for each:

1. a measurement model, written down, for $F$ from the two cameras' digital numbers;
2. an effects table: every error source with its size, how it was evaluated, and its error-correlation structure between bands, pixels, frames and flights;
3. $u(F)$ by the law of propagation and by Monte Carlo, with a reference in the scene and without one;
4. a calibration of both cameras with its full covariance, so that the budget's calibration rows are derived and not quoted;
5. a test of the stated uncertainty against a case where the truth is known.

The result is a number with a ranking, a statement of which rows rest on measurements and which on assumptions, and a statement of how far the conclusion moves when the weakest assumption is varied.

## 2. Scope

**In scope.** One calibration data set and one or two flights. The chain from digital numbers to $F$ per pixel and per plot: camera noise, the calibration line of each camera, the spectrometer's scale, the band depth from a reference in the scene or from an irradiance, the flat field, session-to-session change of the calibration, drift of the band depth with time, and the path between target and sensor.

**Out of scope.** These are named in the report's limitations and not analysed:

- the target's reflectance slope and the shape of its fluorescence spectrum between the bands (Week 1.7, Result 2), out-of-band leakage (Week 1.7, section 6), sunlit fraction and diffuse light (Week 1.8, section 6);
- radiative transfer beyond the two path coefficients of Week 1.8;
- orthomosaicking, registration between the cameras, and geolocation (Semester 3);
- any physiological interpretation of $F$;
- a new retrieval method. The retrieval is the FLD of the course, by two routes.

If an out-of-scope effect is known to be large for your instrument, give it one row in the effects table marked "not propagated" with an estimate of its order of magnitude. Do not leave it out silently.

## 3. Two data sets, two budgets

**Stand-in first.** Complete the notebook on the synthetic stand-in (no `UQCOURSE_DATA`). Its truth is known, so `tests/test_lab.py` can mark the numbers. Commit that `results.json`. Then set `UQCOURSE_DATA` and run the same notebook on your data. The report is about your instrument. If you have no usable data yet, the report is about the stand-in and says so in its title and first paragraph.

**Exercised and full.** The notebook computes two budgets. The *exercised* budget contains only the effects that the data at hand realise. The *full* budget adds stated assumptions for effects the data do not realise: each with a number, a source, and the label "assumed". On the stand-in the exercised budget is the one that can be tested against the truth. For a real instrument only the full budget exists, and the report states which of its rows are measured.

## 4. Plan

Ten sessions of 2 h. Log the hours in `log/hours.csv` as in any week.

| Day | Milestone | Work | Hours |
|---|---|---|---|
| 1 | M0 | Read this brief. Write the measurement model by hand for both routes. Inventory of your data against section 6; complete `dataset.yaml`. Draft the effects table on paper: rows, Type A or B, structure along the four dimensions. Only then open the notebook | 2 |
| 2 | M1, M2 | Noise model of both cameras from the photon-transfer relation; check against flight frames. Joint Bayesian calibration: design, noise covariance, prior | 2 |
| 3 | M2, M3 | Scale term, common and differential mode of the gains, Table 2 and Figure 2. Ratio map of the reference: per-pixel uncertainty, surface, choice of degree | 2 |
| 4 | M4 | Effects table in code. The two measurement functions. Law of propagation per pixel and for plot means with their covariance | 2 |
| 5 | M4 | Monte Carlo propagation. Comparison with the law of propagation. Cross-check of one plot with `obsarray` and `punpy` | 2 |
| 6 | M5, M6 | Ranked budget per pixel and per plot, both routes. Validation: truth map, null test | 2 |
| 7 | M6, M7 | Validation finished, every failure explained. Sensitivity to the weakest assumption. Run on own data. Freeze the numbers: tests pass, `results.json` committed | 2 |
| 8 | Report | Sections 1 to 4 of `report_template.md`, with Tables 1 and 2 | 2 |
| 9 | Report | Sections 5 to 7, figures, abstract. Check every number against `results.json`. Send the report and `review_form.md` to the reviewer | 2 |
| 10 | Talk, review | Prepare and give the talk (`talk_outline.md`). Answer the review in writing. Mark yourself against `solutions/rubric.md`; update `log/progress.yaml` | 2 |

Analysis 14 h, report 4 h, talk and review 2 h. If the analysis overruns, cut the library cross-check of day 5 and the second route on own data, in that order, and say so in the report. Do not cut the validation.

## 5. Required analyses

Each has an acceptance criterion. The criteria with numbers apply to the stand-in and are checked by `tests/test_lab.py`; on own data the same quantities are reported and the criteria become claims to defend.

### A. Effects table (M0, M4)

One row per effect. Columns: how it enters the measurement function; size; Type A, Type B or assumed; distribution; and the error-correlation form (independent, structured, common) along **bands, pixels, frames, flights**. A quantity of the band pair, such as a ratio, is marked differential.

- At least the nine rows of the notebook. Add rows for your instrument; remove a row only with a reason.
- Each assumed row names its source (a week of the course, a data sheet, a judgement) and what measurement would replace it.
- *Accepted when:* no cell of the structure columns is empty; the table is used by the code (changing an entry changes the result), not only printed.

### B. Bayesian calibration of both cameras (M2)

A joint posterior of $(\alpha_\text{in}, \beta_\text{in}, \alpha_\text{out}, \beta_\text{out})$ from the calibration levels (Week 1.9, Result 2), with the noise covariance built from the calibration's own effects table (Week 1.6, Result 1) and the spectrometer's scale added as a separate term.

- Report the $4 \times 4$ covariance, the correlation of offset and gain per camera, the correlation of the two gains, and the common-mode and differential-mode uncertainty of the gains (Week 1.6, Result 2).
- State the prior with numbers, and the ratio of prior to posterior standard deviation for each parameter it matters for.
- *Accepted when:* the covariance is positive definite; the propagation of section C uses the full matrix; the report says which part of the gain uncertainty harms $F$ and which does not.

### C. Propagation to $F$, with and without a reference (M3, M4, M5)

Two routes (Week 1.7, Result 3 and Week 1.1): with the band depth per pixel from a non-fluorescent reference seen by the same pixels, and with one band depth from an irradiance or a model.

- By the **law of propagation**: per effect, the variance per pixel and the covariance matrix of the plot means.
- By **Monte Carlo** (JCGM 101): all effects drawn together through the same measurement function, at least 4000 draws.
- *Accepted when:* the two agree within 5 % per pixel (median) and for every plot mean; the shift of the Monte Carlo mean is reported with its standard error; any disagreement is traced to a named input.
- A ranked budget per route, per pixel and per plot, with the three largest effects at each scale and the uncertainty of a mean over four flights.

### D. Validation against a known truth (M6)

The stated uncertainty is a claim. Test it where the answer is known.

- **Truth map** (stand-in): coverage of $\pm 1.96\,u$ per pixel; for plot means $\chi^2 = \mathbf r^\top C^{-1}\mathbf r$ with the full covariance.
- **Null test** (any data with a reference): build the ratio map from half of the reference frames and retrieve $F$ on the other half. The truth is zero if the surface does not fluoresce.
- **The other route on the same frames**, where the data allow it.
- *Accepted when:* pixel coverage of the 95 % interval lies between 93 % and 97 %, the plot-level $\chi^2$ has a $p$-value above 0.01, and every failed test is explained by a named effect and repaired in the model, not by inflating a row until the test passes.
- State for each test what it cannot see.

### E. Sensitivity (M7)

The assumed row with the largest share of the plot-level variance on the main route, varied by a factor of three in each direction: $u(F)$ and the ranking in each case.

### Required figures and tables

| | Content | From |
|---|---|---|
| Table 1 | effects table with the four structure columns and the A/B/assumed label | M4 |
| Table 2 | calibration posterior: means, standard deviations, correlation matrix, common and differential mode | M2 |
| Table 3 | ranked budget of each route, per pixel and per plot, with shares of the variance | M5 |
| Table 4 | validation: coverage, $\chi^2$, $p$-value, for each test and scale | M6 |
| Figure 1 | photon-transfer points and fitted lines, both cameras | M1 |
| Figure 2 | residuals of the calibration points in units of their standard uncertainty | M2 |
| Figure 3 | ratio map of the reference and the residuals of its surface | M3 |
| Figure 4 | Monte Carlo against law of propagation for the plot means | M4 |
| Figure 5 | budget per effect, per pixel and per plot, both routes | M5 |
| Figure 6 | map of $z$ or of $\hat F/u$ on the reference, and the plot means of the null test with their intervals | M6 |

The report has room for four figures. Choose; Figures 5 and 6 are not optional.

## 6. When your data lack an item

| Missing | What the notebook does | What you do |
|---|---|---|
| Dark frames | Takes the dark level as zero and widens the prior of the offset to 1000 DN | Take dark frames at the flight's exposure time. Until then the offset is a fitted parameter with three levels behind it, and the budget shows the cost |
| `u_rel_spectrometer` in the manifest | Assumes 2 % and prints that it did | Take the figure from the spectrometer's calibration certificate; it is a Type B entry |
| Exposure times | Takes flight and calibration exposure as equal and prints a warning | Add `exposure_s` to the calibration levels and the flight. A wrong exposure ratio is a scale error of both gains |
| Fewer than three calibration levels | With two levels the line is determined without a check of linearity; with one, the prior carries the offset | Say so. Do not report a correlation of offset and gain that is the prior's |
| A reference in the flight | Runs the irradiance route only | This is a result, not a gap: the budget will be led by the band depth. Report it, and plan the reference (Week 1.7, Result 3) |
| A measured irradiance | Runs the reference route only, unless `DEPTH_OVERRIDE` is set | Set `DEPTH_OVERRIDE` to the band depth from your radiative-transfer model, with `u_depth_model` as its stated uncertainty. The teaching model of `uqcourse.spectra` is not a source for a real band depth |
| A reference series | Uses the drift rate of Week 1.8 (0.081 % per minute) | Keep it as an assumption; note the sun's rate of change at your site and time |
| An exposure series | Uses the flat-field uncertainty of the stand-in (0.078 %) | Keep it as an assumption, or estimate the flat field from the calibration levels per pixel (Week 1.10, Part B) |
| Frames of one scene (a hover) | The noise check of M1 does not apply | Process one frame at a time with `n_frames = 1`, or register the frames first; say which |
| Frames larger than 96 by 128 pixels | Analyses a central window | Run window by window, or bin. State the plot size in pixels and in metres |
| Any truth | Skips the truth map | The null test and the comparison of the two routes remain. A validation section without any known-truth test is not acceptable: if there is no reference either, validate the code on the stand-in and state that the instrument's budget is untested |

Never write into the data folder. Never commit raw data.

## 7. Deliverables and how each is checked

| Deliverable | Where | Checked by |
|---|---|---|
| Reproducible code | `project.ipynb`, run to its last cell; `results.json` | `python -m pytest semester1/1.15_project/tests/test_lab.py -q` passes on the stand-in and on your data. A second run gives the same `results.json` (all seeds fixed). Rubric, criteria A1 to A5 |
| Report, 6 pages | `report.md` or `report.pdf` in this folder | Every number in it is found in `results.json` or derived from it in one stated step. Rubric, criteria R1 to R5. The human review |
| Talk, 15 minutes | slides in this folder; given to at least one listener or recorded | Rubric, criteria T1 to T3. Time it: over 16 minutes loses points |
| One human review | `review_form.md`, returned and committed as `review_<name>.md` | You answer every point in writing, in half a page, and change the report where the reviewer is right |

**Pass.** 70 of 100 on `solutions/rubric.md`, with no category below half and both gates met: the code reproduces, and no assumed number is presented as measured.

**Then.** Compare your stand-in numbers and your report's structure with `solutions/reference_report.md`. Differences in approach are welcome; differences in numbers need a reason.

## 8. Sources

- JCGM 100:2008 (GUM) for the law of propagation and the vocabulary; JCGM 101:2008 (Supplement 1) for the Monte Carlo method.
- Mittaz, Merchant and Woolliams, Metrologia 56 (2019), for effects tables and error-correlation forms.
- The notes of Weeks 1.5 (camera noise), 1.6 (effects, modes), 1.7 (band depth, reference), 1.8 (path, sun angle), 1.9 (Bayesian regression) and 1.10 (sessions as a hierarchy).
