# Project 5 — a flight plan that looks where the decision is open: brief

Robotics capstone, two weeks, 20 h, almost all practice. One short proof (section 5B). Everything else joins Week 5.4 (planner), 5.1 (displacement on the ground), 5.3 and 5.5 (errors that looks share; when a further look pays), 2.11 and 2.12 (intervals with the right unit), 4.13 (paired comparison) and 4.14 (decision cost). The report is scoped as a thesis chapter or the core of a paper on methods.

| File | What it is for |
|---|---|
| `brief.md` | this file: question, rules, plan, required analyses, what a real trial needs |
| `preregistration_template.md` | the written choices; filled in and committed before M4 |
| `project.ipynb` | starter notebook, milestones M0 to M7; generated from `project_master.py` |
| `flightsim.py` | provided: field, errors, vehicle, lawnmower and the greedy planner of Week 5.4 |
| `datasheet_template.md` | the page that travels with the map |
| `report_template.md`, `talk_outline.md`, `review_form.md` | skeletons of the other deliverables |
| `tests/test_lab.py` | checkpoints for `results.json` |
| `solutions/` | reference notebook, pre-registration, report, datasheet, rubric. Open after M7 |

## 1. The question

> **In the same number of minutes, does a UAV that plans its own path deliver a better stress map than the pattern you already fly, and can the intervals on that map be trusted?**

New against Week 5.4:

| | Week 5.4 | Project 5 |
|---|---|---|
| Errors of a reading | independent | also a calibration offset and a displacement shared by the flight |
| Loss | share of wrong labels | decision cost: a missed stressed plot costs three times a treated healthy one |
| Product | labels | labels, an interval per plot, an interval for the stressed area |
| Intervals | expected error only | calibrated, and tested in worlds the map does not know |
| Choices | stated in the text | a sealed file; held-out fields stay closed until it exists |
| Result | planner against pattern | the same, with the cases in which the pattern wins and a rule to choose before take-off |

## 2. Rules

1. **Pre-registration.** Fill in `preregistration_template.md` after M0 and before M4; `seal` writes the machine-readable half. Commit both. A later change is allowed, is called a deviation, and appears in the report.
2. **Every run counts.** Keep a list of every simulation in which you compared the two flights, with its settings and its result, also those made while debugging. The list goes into the report. A run that changes the conclusion is named in the abstract.
3. **Equal time, equal tools.** Climb, stops and turns are on the clock of both flights. The pattern is tuned with the same model as the planner.
4. **Reporting rule** (Week 4.13, section 11): population, unit and number of units, paired difference with its interval, what was redrawn and held fixed, family and correction. The unit is the field.
5. **Adoption rule.** Start from the lawnmower. Adopt the planner if it is better in the primary comparison (5 %) and its area interval covers at least 0.85 in the believed world.
6. **The pattern may win.** That is a result of the same rank. Do not change the planner after M4 until it wins; if you change it, the comparison needs new fields and the old one stays in the report.

## 3. What you must supply

The notebook runs without any data. To make the simulation say something about *your* flights, replace the assumed values. None of them is known to this course.

| Item | Where it goes | How to obtain it | If it is missing |
|---|---|---|---|
| Noise of a reading against altitude | `PIXEL`, `PATH`, `sigma2` | repeated images over a homogeneous plot at three altitudes | the conclusion is not about your camera; among the cases of M6 it is the error that costs the planner most |
| Calibration offset of a flight | `U_OFFSET` | reference panels on several days | area intervals have no basis |
| Displacement on the ground | `U_POS`, `U_TILT` | surveyed ground targets seen in flight | assumed |
| Patch size | `ell` in `World` and `Belief` | a variogram of an orthomosaic you already have, after subtracting its noise | assumed; test half and twice the value |
| Threshold and the two costs | `h`, `c_fp`, `c_fn` | the person who will act on the map, **before** the flight | the planner has no objective: plan for the variance, or fly the pattern |
| Speeds, turns, image interval | top of `flightsim.py` | the log file of a past flight | assumed |
| The pattern you fly now | `lawnmower` | flight plan | the tuned one is used |

## 4. Plan

Ten sessions of 2 h. Log the hours in `log/hours.csv`.

| Day | Milestone | Work | Hours |
|---|---|---|---|
| 1 | M0, M1 | Read this brief. Write the proof of section 5B closed-book. The budget of a reading | 2 |
| 2 | M2 | Objective, gain, tuned pattern, area interval | 2 |
| 3 | M3, M4 | Pilot, power; finish, seal and commit the pre-registration. Fly the primary comparison | 2 |
| 4 | M5 | Factors, wrong worlds, ground truth | 2 |
| 5 | M6 | Ablation; nine cases; the rule before take-off | 2 |
| 6 | M6 | Stopping; list the cases in which the pattern wins | 2 |
| 7 | M7 | Verdict, trial plan, datasheet. Freeze the numbers: tests pass | 2 |
| 8 | Report | Sections 1 to 4 of `report_template.md` | 2 |
| 9 | Report | Sections 5 to 8, figures, abstract. Check every number against `results.json`. Send report, datasheet and `review_form.md` to the reviewer | 2 |
| 10 | Talk, review | Prepare and give the talk. Answer the review in writing. Mark yourself against `solutions/rubric.md`; update `log/progress.yaml` | 2 |

Analysis 14 h, report 4 h, talk and review 2 h. The solved notebook runs in about 2.5 minutes, so one session allows several complete runs: seal first. If the analysis overruns, cut the stopping rule, then the ablation. Do not cut the wrong worlds.

### Minimum viable version (about 10 h)

M0 and M1 with the proof (2 h); M2 (2 h); M3 and M4 (2 h); M5 (1 h); M7 without the trial plan, with the datasheet (1 h); a report of two pages (2 h). Leave out all of M6 by not running its cells: without `results["regimes"]` the datasheet says "not examined", and the tests skip what is missing. This can reach 70 points, the pass mark, if everything in it is right.

## 5. Required analyses

Criteria with numbers are checked by `tests/test_lab.py`. Changed settings are allowed; the tests then check structure and theory.

### A. Reading, objective, opponent (M1, M2)

- *Accepted when:* four effects with their scope; the displacement term compared with drawn fields; $C(0, \rho) = \arccos(\rho)/\pi$ recovered for equal costs; the pattern chosen from all 33 by expected cost.

### B. What is valid, and under which assumption

Write $\mathcal D$ for all looks and readings of a flight, $\mathbf f$ for the field.

**Assumptions.** **V1** Field, offset and readings are drawn from the joint distribution that the map uses. **V2** The next look depends on earlier looks and readings only (and on independent random numbers). **V3** The flights over the calibration fields and over the new field, each with its field, are exchangeable; planner, map and score are fixed beforehand.

**Claim.** (a) Under V1 and V2, a credible set $C_i(\mathcal D)$ with posterior probability $1 - \alpha$ covers $f_i$ with probability $1 - \alpha$, whatever the policy, also given $\mathcal D$, and hence also for plots selected by looking at $\mathcal D$. (b) Under V1 and V2 the stated cost $S = \frac1n\sum_i\min\{c_\text{FP}(1 - p_i), c_\text{FN}p_i\}$, with $p_i = P(f_i > h \mid \mathcal D)$, has the same expectation as the realised cost of the decisions, and not more variance. (c) Under V3 alone, with $K$ calibration fields, one score $s_j$ per field and $\hat w$ the $\lceil(1 - \alpha)(K + 1)\rceil$-th smallest, $P(s_{K+1} \le \hat w) \ge 1 - \alpha$.

*Derivation.* (a) The joint density of field, looks and readings contains the policy only through factors $\pi(x_t \mid \mathcal D_{t-1})$, which do not contain $\mathbf f$ (Week 5.4, Result 1). The posterior computed as if the looks had been fixed is therefore the conditional distribution of $\mathbf f$ given $\mathcal D$, and $P(f_i \in C_i(\mathcal D) \mid \mathcal D) = 1 - \alpha$ for almost every $\mathcal D$. An index $I(\mathcal D)$ chosen from the data is a constant given $\mathcal D$, so the equality holds for it too. Average over $\mathcal D$.

(b) Given $\mathcal D$ the decisions are fixed, and the expected cost of plot $i$ is $c_\text{FP}(1 - p_i)$ if it is treated and $c_\text{FN}p_i$ if not; the rule takes the smaller. So $S = \mathbb E[R \mid \mathcal D]$ with $R$ the realised cost. Then $\mathbb E S = \mathbb E R$, and $\mathbb V[R] = \mathbb V[S] + \mathbb E\,\mathbb V[R \mid \mathcal D] \ge \mathbb V[S]$.

(c) The scores are a fixed function of exchangeable flights, hence exchangeable, and the quantile lemma of Week 2.11 applies. That the looks of a flight were chosen by its own readings does not matter: the whole flight is one draw. $\qquad\blacksquare$

**What it means.**

- (a) needs the right model and then allows selection. (c) needs no right model, but fields from the *same world*, and promises nothing for selected plots. Calibration fields simulated from the belief satisfy V3 only for a world that is the belief.
- (b) allows a comparison on the ground before take-off. It is a statement about the model. The variance inequality concerns one flight; that the *difference* of two stated costs scatters less than that of realised costs is an observation of M4, not part of the claim.
- For the factor per plot, M5 uses the rule of Project 4, section 5B, with the field in place of the day; the promise is then about the expected share of a new field's plots.

- *Accepted when:* coverage is given with the field as the unit, for the believed world and every wrong one, for plots and area; the interval with independent plots is shown beside the joint one.

### C. The primary comparison (M3, M4)

- *Accepted when:* one primary number by the reporting rule; the detectable difference beside it; the pilot and all earlier runs listed; stated costs labelled as secondary.

### D. Ablation and the cases in which the pattern wins (M6)

- *Accepted when:* each variant with its difference and family; nine cases with three possible verdicts, planner, lawnmower, open; the cases won by the lawnmower are in the abstract; for each of them it is said whether the rule before take-off would have warned.

### E. Stopping and trial (M6, M7)

- *Accepted when:* the total cost of the planner that stops is compared with the **best fixed time** and not only with 240 s; the number of fields for a trial is computed from the scatter between fields.

### F. Datasheet (M7)

- *Accepted when:* every field of the template is filled, each number comes from `results`, and the page can be understood without the report.

### Required figures and tables

| | Content | From |
|---|---|---|
| Table 1 | the reading: effects, size, scope, origin (here: all assumed) | M1 |
| Table 2 | cost, stated cost and wrong labels of both flights; the primary difference | M4 |
| Table 3 | coverage by world and flight | M5 |
| Table 4 | ablation and nine cases, with verdicts | M6 |
| Figure 1 | both paths over one field with the three-class map | M2 |
| Figure 2 | the differences of all cases in one plot | M6 |

## 6. What the simulation cannot show, and what a real trial needs

**Not in the simulation.** Simulator, map and planner were written by the same hand and share their assumptions. That the intervals cover in the believed world shows that the program is right. In particular there is **no**

- wind, gusts, battery voltage, GNSS outage, obstacle, other airspace user or pilot; the vehicle follows its path exactly, and the displacement affects only where the camera looks;
- sun angle, cloud, view angle or change of the index during the flight;
- processing in flight: the planner has each reading at once and without error. A SIF retrieval from raw frames on board is a project of its own. The pause of 3 s is a guess at its price;
- mixed plots, rows, field edges, soil; the index is a smooth random field with one length-scale;
- error in the threshold, and no uncertainty of ground truth;
- physics that links the index to fluorescence. The index is a number with mean 0 and variance about 1.

The four wrong worlds change one assumption at a time by a chosen factor. They show directions, not the size of the errors to be expected.

**A flight trial would need:**

| Need | Why |
|---|---|
| The items of section 3, measured | without them the planner optimises an assumption |
| Ground truth for plots that were chosen **before** the flights, at random or by stratum, and measured blind to the maps, some of them twice | truth placed where the planner looked favours the planner |
| Both flights over every field, close in time, in random order, at the same total time taken from the log | pairing; sun and crop change |
| Fields, not plots, as units; the number from M7 | with few fields only large differences can be seen |
| A sealed protocol with threshold, costs and adoption rule | the threshold case of M6 |
| A fallback: the pattern is loaded, and the crew can switch to it or end the flight at any time | the path is not known before take-off |
| Limits that the planner cannot leave, tested on the ground: area, altitude, way-points, remaining flight time | the same |
| **A check of the legal and operational rules for the place of flight**, with the competent authority, the operator's own procedures, the landowner and the insurer | the path is chosen on board, and whether and under which conditions that is allowed depends on place, aircraft and date. This course states no such rule. Do it first: the answer may decide the design |

A sensible first step costs no autonomy: fly the pattern, and decide by hand, from the map of the first half, where to spend the remaining minutes. It tests the sensor model and the intervals.

## 7. Deliverables and how each is checked

| Deliverable | Where | Checked by |
|---|---|---|
| Pre-registration | `preregistration.md` and `preregistration.json`, committed before M4 | the commit dates; gate G2 of the rubric |
| Reproducible code | `project.ipynb`, run to its last cell; `results.json` | `python -m pytest block5/5.09_project/tests/test_lab.py -q` passes; a second run on the same machine gives the same `results.json` |
| Datasheet | `datasheet.md` | rubric, D1 and D2; part A of the review |
| Report, 8 pages | `report.md` or `report.pdf` in this folder | every number is in `results.json` or follows from it in one stated step; rubric, R1 to R5 |
| Talk, 15 minutes | slides in this folder; given to a listener or recorded | rubric, T1 and T2 |
| One human review | `review_<name>.md` | every point answered in writing, in half a page |

**Pass.** 70 of 100 on `solutions/rubric.md`, with both gates met. **Then** compare with `solutions/reference_report.md`.

## 8. Sources

- Popović et al. (arXiv:1809.03870) for informative path planning in UAV terrain monitoring; Popović, Ott, Rückin and Kochenderfer (arXiv:2404.06940) for learning-based methods.
- Krause, Singh and Guestrin, JMLR (2008), for sensor placement with Gaussian processes; Gotovos, Casati, Hitz and Krause (IJCAI 2013) for level sets.
- Rasmussen and Williams, *Gaussian Processes for Machine Learning*, chapters 2 and 4.
- Holm, *A simple sequentially rejective multiple test procedure*, Scandinavian Journal of Statistics (1979).
- The notes of the weeks named at the top, and the reports of your Projects 1 to 4.
