# Project 3 — a learned retrieval under shift: brief

Two weeks, 20 h, almost all practice. Two short proofs (section 5E) say what an injected label can and cannot test; everything else assembles Weeks 2.11, 2.12, 3.1, 3.2, 3.5 and 3.7 on the budget of Project 1 and the flight-wise calibration of Project 2. The result is written so that it can go into a thesis chapter or a paper.

Files in this folder:

| File | What it is for |
|---|---|
| `brief.md` | this file: the task, the decision rule, the plan, the required analyses, how each deliverable is checked |
| `project.ipynb` | the starter notebook, organised by the milestones M0 to M7 below; generated from `project_master.py` |
| `report_template.md` | skeleton of the 6-page report |
| `talk_outline.md` | outline of the 15-minute talk |
| `review_form.md` | one page for the person who reads your report |
| `tests/test_lab.py` | checkpoints for `results.json`, on the stand-in and on your data |
| `solutions/` | reference notebook, reference report, rubric. Open after M7, not before |

## 1. The question

> **When is a network that retrieves fluorescence worth using in place of the FLD with its budget, and what may be claimed for it in a flight it has not seen?**

A network can use what the FLD ignores: the sun angle, the time since the reference, the position in the frame. It can also store the training flights, and it reports an uncertainty that describes them. The heart of the project is two tables:

- the **component table**: for network spread, learned noise, propagated budget and conformal factor, what each measures, what is missing from it, and the number that shows it;
- the **blindness table**: for each error source, whether an injected label contains it, and which measurement would reveal it.

## 2. The decision rule

Fix it before any result. The learned retrieval is **worth using**, under named conditions, if in new flights on vegetation patches

1. the interval score of its 90 % interval is lower than that of the **FLD with its budget**, the 95 % $t$ interval of the paired difference over campaigns lying below zero; and
2. its coverage is at least 0.85.

The interval score (Week 1.11) is a proper score for the two ends of the interval: it rewards narrow intervals and charges for misses. Coverage is stated beside it because a score can improve while the interval misses too often. The pairs are campaigns, since flights of one campaign share its calibration and its training set.

Make the same comparison against the **repaired FLD**, in which two fitted coefficients correct the band depth. It has no vote in the rule. If it does as well, the report says that the network has no case over it.

## 3. Input, scope and evidence

**Input.** The sizes of the budget come from Project 1 and are typed into M0, so nothing depends on files of other projects. Replace them by yours. New and assumed here: a haze drift of 0.0003 per minute (relative, one value per flight), the season of 20° to 45° sun angle, patches seen 0 to 3 minutes after the reference.

**In scope.** Patches of $8 \times 8$ pixels over 6 frames; 90 % intervals; the FLD with a reference seen before the flight.

**Out of scope.** Image networks, spatial correlation between patches, retrieval of anything but $F$.

Keep three kinds of evidence apart in every table and figure.

| Evidence | What it is | What it can show |
|---|---|---|
| Simulated campaigns (M1 to M6) | 12 campaigns of many flights drawn from a stated budget. A teaching model | What a method does under stated conditions, including over flights |
| The stand-in's flights (M7) | Generated frames with known truth; **one** flight with a reference | Whether the code runs on frames; failure on a second flight that was generated with a different depth pattern |
| Your data (M7) | Flights with a reference; no truth over vegetation | Performance on injected labels, within a flight, and across flights if several have a reference |

The simulation is generous to the network: each of 44 flights has 12 labelled panel patches at known times after the reference. Say in the report what that would cost in the field.

## 4. Plan

Ten sessions of 2 h. Log the hours in `log/hours.csv` as in any week.

| Day | Milestone | Work | Hours |
|---|---|---|---|
| 1 | M0 | Read this brief. Adopt or change the decision rule, in writing. Fill in both tables by hand, before any number. Write the proofs of section 5E closed-book | 2 |
| 2 | M1 | The simulation; the FLD with its budget; its check | 2 |
| 3 | M2 | The hybrid and the direct network, the loss, the repair; the choice of the weight decay by patches and by flights | 2 |
| 4 | M3 | The budget through the Jacobian; the ablation; the flight mean | 2 |
| 5 | M4 | Calibration over flights; the decision; the number of training flights | 2 |
| 6 | M5 | Three shifts and three defences; abstention | 2 |
| 7 | M6, M7 | Hidden errors; both tables, revised. Run on own data. Freeze the numbers: tests pass | 2 |
| 8 | Report | Sections 1 to 4 of `report_template.md` | 2 |
| 9 | Report | Sections 5 to 7, figures, abstract. Check every number against `results.json`. Send the report and `review_form.md` to the reviewer | 2 |
| 10 | Talk, review | Prepare and give the talk (`talk_outline.md`). Answer the review in writing. Mark yourself against `solutions/rubric.md`; update `log/progress.yaml` | 2 |

Analysis 14 h, report 4 h, talk and review 2 h. If the analysis overruns, cut the abstention cell of M5 and the flight mean of M3, in that order, and say so in the report. Do not cut the repaired FLD, the ablation or the blindness table.

## 5. Required analyses

The criteria with numbers apply to the simulation and the stand-in and are checked by `tests/test_lab.py`. On own data the same quantities are reported and the criteria become claims to defend.

### A. The baseline (M1)

The FLD and the variance of eight rows, five that an injected label contains (*visible*: frame noise, flat field, ratio map, sun drift, haze drift) and three that it does not (*hidden*: scale, session, path height).

- *Accepted when:* the root mean square of error over $u$ on field patches of the training season is 1 within 10 %. A baseline with a wrong budget would make the comparison worthless.

### B. Two learned retrievals and a repair (M2)

- *Hybrid:* a network corrects the band depth from $(\theta, q, t)$ and the FLD does the rest. *Direct:* a network maps all six inputs to $F$. Both with a learned variance (β-NLL, $\beta = \tfrac12$) and five members.
- *Repair:* $\tilde d = \hat d\,[1 + qt\,(c_0 + c_1(\theta - 32.5))]$, fitted to the same labels, its covariance from the scatter between flights.
- *Accepted when:* the weight decay is chosen on held-out flights of pilot campaigns that are used for nothing else; the report shows what a choice by patches would have given and why; the learned correction is plotted against the true one, inside and outside the training range.

### C. The ablation (M3)

Six variances on the same predictions: spread; learned noise; propagated budget; spread + noise; spread + noise + hidden rows; everything counted twice. Three settings: held-out patches of the training flights, panels in new flights, vegetation in new flights.

- *Accepted when:* coverage and interval score are given for every combination; each component is described by what it measures; the double counting is explained; the interval for the mean of a flight is compared with and without the correlation forms of the rows.
- *Failure to demonstrate:* an uncertainty that is right within the training flights and too small in new ones.

### D. Calibration, decision, shift (M4, M5)

Score $|\hat F - \iota|/u_\text{vis}$ on injected panels of 20 flights that were not used for training, the flight as the unit, the rank rule of Project 2 (brief, section 5C). Final interval:
$$\hat F \pm \sqrt{\hat q^2u_\text{vis}^2 + 1.645^2\,u_\text{hid}^2} .$$
The theorem speaks about $\hat q\,u_\text{vis}$ and injected labels. The term $u_\text{hid}$ rests on the effects table, and no theorem covers the sum.

- *Accepted when:* the verdict of section 2 is given for the training season and for each shift; the coverage after calibration by patches is shown beside that by flights; the number of labelled flights at which the network passes is stated.
- *Shifts:* `late` (2 to 3 minutes after the reference), `low sun` (55° to 65°), `haze` (four times the assumed drift). For each: what the inputs show, what an in-flight null test shows, and whether recalibration is possible.
- *Recalibration for `late`.* Every calibration flight has four patches with $t > 2$. Their score vectors are exchangeable between flights, and the rule is applied to them alone. The bound concerns an expected fraction, hence the average over the patches of the new flight of $P(s \le \hat q)$; it holds if a patch of the new flight, averaged over its patches, is distributed like a late patch of a calibration flight. For `low sun` no calibration flight has the sun there: the likelihood ratio of Week 2.12 does not exist, and the factor is infinite.

### E. What no injected label can reveal (M6)

Let $\mathbf x^0$ be the calibrated inputs of all labelled panel patches before injection, $\boldsymbol\iota$ the injected radiances, $\mathbf e = (1, 1, 0, 0, 0, 0)$, and $U$ the analyst's own randomness (initial weights, splits, simulated shot noise). A labelled example is $(\mathbf x^0_i + \iota_i\mathbf e,\ \iota_i)$.

**Claim 1.** **Assumptions.** **B1** Two worlds give $\mathbf x^0$ the same joint distribution over flights and patches. **B2** $(\boldsymbol\iota, U)$ is independent of $\mathbf x^0$ and has the same distribution in both. **B3** The analyst's result $A$ is computed from the labelled examples and $U$ only. Then $A$ has the same distribution in both worlds.

*Derivation.* By B3, $A = a(\mathbf x^0, \boldsymbol\iota, U)$ for a fixed function $a$. By B1 and B2 the triple has the same joint distribution in both worlds, and therefore so has every function of it. $\qquad\blacksquare$

$A$ may be the trained weights, $\hat q$, a test, or the coverage on injected panels. None of them can tell the two worlds apart, whatever the number of labels. B1 holds for two worlds that differ only in something the panel does not have: absorption of fluorescence on the path, the spectral slope of leaves, the structure of a canopy. It does **not** hold exactly for the scale: that error also multiplies the panel's radiance. What the label lacks is the consequence that matters, by the second claim.

**Claim 2.** Let $\hat F = (\hat L_\text{in} - \tilde d\,\hat L_\text{out})/(1 - \tilde d)$ with $\tilde d \ne 1$ a function of inputs that injection does not change. Then the error on an injected label is $\hat F(\mathbf x^0 + \iota\mathbf e) - \iota = \hat F(\mathbf x^0)$: the retrieval of the panel itself.

*Derivation.* $\hat F(\mathbf x^0 + \iota\mathbf e) = \big(\hat L_\text{in} + \iota - \tilde d\,(\hat L_\text{out} + \iota)\big)/(1 - \tilde d) = \hat F(\mathbf x^0) + \iota\,(1 - \tilde d)/(1 - \tilde d)$. $\qquad\blacksquare$

For the FLD, the repair and the hybrid the value of $\iota$ is therefore irrelevant to the error, apart from the shot noise that is added with it. An error that is proportional to the true $F$ multiplies zero on the panel. The direct network has no such identity, and for it the injected amount is a real test.

- *Accepted when:* apparent coverage (on injected panels) and true coverage (on vegetation) are shown side by side for every world; the three hidden rows and the slope are named in the report as untested, each with the measurement that would test it.

### F. Frames (M7)

The same hybrid on real or stand-in frames, with the position in the frame as input.

- *Accepted when:* errors are reported within the flight and, as far as the data allow, across flights; the network is compared with the one-depth FLD **and** with the polynomial ratio map; the number of labelled flights is stated with the level it allows.

### Required figures and tables

| | Content | From |
|---|---|---|
| Table 1 | the component table | M3, M6 |
| Table 2 | the ablation: coverage and interval score, three settings | M3 |
| Table 3 | the comparison with the FLD and the repair, in the season and under three shifts, with the verdicts | M4, M5 |
| Table 4 | the blindness table with apparent and true coverage | M6 |
| Figure 1 | the learned depth correction against the true one | M2 |
| Figure 2 | coverage of the ablation in the three settings | M3 |
| Figure 3 | difference of the scores against the number of training flights | M4 |
| Figure 4 | frames: errors within the flight and in another flight (to be drawn from `own`) | M7 |

## 6. When your data lack an item

| Missing | What the notebook does | What you do |
|---|---|---|
| Any reference | Runs M1 to M6; M7 reports that there is no label | Say that nothing can be trained or tested on your data, and plan the reference |
| A second flight with a reference | Trains and tests within the one flight; no leave-one-flight-out | Report the result as one about this flight. No statement about the next |
| Nine flights with a reference besides those used for training | Reports leave-one-flight-out errors and an infinite factor | State the level that your $K$ calibration flights allow, $K/(K + 1)$, and keep the FLD with its budget as the product |
| Nine or more | Returns a factor from leave-one-flight-out scores | Check it on flights kept apart: these scores come from networks trained on overlapping sets, and the theorem does not cover them |
| At least four reference frames in a flight | Skips that flight | Take at least ten frames of the reference |
| Truth over vegetation | Skips the comparison with a truth map | This is the normal case. Table 4 says what you have not tested |
| Measured irradiance in a flight without reference | Skips the test on another flight | Use the stand-in for that failure and say so |

Never write into the data folder. Never commit raw data.

## 7. Deliverables and how each is checked

| Deliverable | Where | Checked by |
|---|---|---|
| Reproducible code | `project.ipynb`, run to its last cell; `results.json` | `python -m pytest semester3/3.15_project/tests/test_lab.py -q` passes. A second run on the same machine gives the same `results.json` (all seeds fixed). Rubric, criteria A1 to A5 |
| Report, 6 pages | `report.md` or `report.pdf` in this folder | Every number in it is found in `results.json` or derived from it in one stated step. Rubric, criteria R1 to R5. The human review |
| Talk, 15 minutes | slides in this folder; given to at least one listener or recorded | Rubric, criteria T1 to T3. Time it: over 16 minutes loses points |
| One human review | `review_form.md`, returned and committed as `review_<name>.md` | You answer every point in writing, in half a page, and change the report where the reviewer is right |

**Pass.** 70 of 100 on `solutions/rubric.md`, with no category below half and both gates met: the code reproduces, and no statement about new flights rests on patches of old ones.

A negative verdict passes as well as a positive one. A report that finds the network not worth using, and shows why, meets every criterion.

**Then.** Compare with `solutions/reference_report.md`. Differences in approach are welcome; differences in numbers need a reason.

## 8. Sources

- JCGM 100:2008 (GUM) for the budget and its propagation.
- Nix and Weigend (1994) for mean–variance networks; Seitzer et al. (arXiv:2203.09168) for β-NLL; Kendall and Gal (arXiv:1703.04977) for the decomposition that the component table examines.
- Lakshminarayanan, Pritzel and Blundell, *Simple and scalable predictive uncertainty estimation using deep ensembles*, for the ensemble.
- Tibshirani, Barber, Candès and Ramdas, *Conformal prediction under covariate shift*, for weights and their support condition.
- Gneiting and Raftery, *Strictly proper scoring rules, prediction, and estimation*, for the interval score.
- The notes of Weeks 2.11, 2.12, 3.1, 3.2, 3.5 and 3.7, and the reports of your Projects 1 and 2.
