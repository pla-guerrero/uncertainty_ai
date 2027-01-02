# Project 4 — from raw frames to a datasheet: brief

Capstone, two weeks, 20 h, almost all practice. One short proof (section 5B). Everything else joins Semester 1 (the budget), Weeks 2.11 and 2.12 (the exchangeable unit), 3.5 and 3.14 (model uncertainty), 3.7 (shift and abstention), 4.9 (shares of a variance) and 4.13 (error bars of a comparison) on the learned retrieval of Project 3. The report is scoped as a thesis chapter or the core of a paper.

| File | What it is for |
|---|---|
| `brief.md` | this file: question, rules, plan, required analyses, what you must supply |
| `preregistration_template.md` | the written choices; filled in and committed before the test days are opened |
| `project.ipynb` | starter notebook, milestones M0 to M8; generated from `project_master.py` |
| `pipeline.py`, `campaign.py` | provided: what Project 3 built (reading, learned correction), and the generator of the stand-in campaign |
| `datasheet_template.md` | the minimal uncertainty datasheet |
| `report_template.md`, `talk_outline.md`, `review_form.md` | skeletons of the other deliverables |
| `tests/test_lab.py` | checkpoints for `results.json` |
| `solutions/` | reference notebook, pre-registration, report, datasheet, rubric. Open after M8 |

## 1. The question

> **What may be stated about the fluorescence in a flight of a day that has not been seen, by a retrieval that was partly learned from your own flights, and what is the statement worth?**

Project 3 asked whether a network should replace the FLD and answered on arrays. Here the chain starts at `.tif` frames and ends at a page that travels with the map. New against Project 3:

| | Project 3 | Project 4 |
|---|---|---|
| Data | simulated patch means | frames read through the manifest, yours or generated |
| Noise of the labels | learned by a variance network | taken from the budget; nothing about the noise is learned |
| Model uncertainty | spread of the members, too small by far | Bayesian bootstrap over training days |
| Exchangeable unit | the flight | the flying day, two flights each |
| Choices | a decision rule | a sealed file; test days stay closed until it exists |
| Error bars | over simulated campaigns | over the days of one campaign, and what these miss |
| Explanation | – | shares by row and by support, tested by intervention |
| End product | a verdict | the datasheet |

## 2. Rules

1. **Pre-registration.** Fill in `preregistration_template.md` after M0 and before M3. `seal` writes the machine-readable half with a fingerprint. The notebook refuses to open test or challenge days without it. Commit both halves; the commit is the evidence of the date. A later change is allowed, is called a deviation, and appears in the report.
2. **The test days are opened once.** If you must run M4 again after a change, say what you had seen.
3. **Reporting rule** (Week 4.13, section 11), for every comparison and every coverage: the population; the unit and the number of units; the paired difference with its interval over that unit; which sources were redrawn and which held fixed; the family and its correction. With fewer than about six units, list them.
4. **Adoption rule.** Start from the FLD. Adopt the two-coefficient repair if it beats the FLD in the sealed score (Holm, 5 %) and covers at least 0.85. Adopt the network only if it covers as much and beats both.
5. **Weak results are results.** An unresolved comparison is reported with its detectable difference. A refused flight is reported as refused.

## 3. What you must supply

The stand-in lets you build and test the program. For the real version the following is needed. None of it is known to this course; do not copy the values of the generator.

| Item | Where it goes | If it is missing |
|---|---|---|
| Frames of both cameras per flight, and whether they are raw | `frames`, `processing` (see `uqcourse/data/README.md`) | No noise model; stop |
| Registration of the two cameras: which pixel of one sees what the other sees | your own step before the patch means | **The program assumes aligned pixels.** Check it; misregistration is not in the budget |
| Centre, width or measured response of both filters | `cameras` | Placeholder bands; the scale of $F$ is not meaningful |
| Calibration frames, spectrometer files and the uncertainty of that spectrometer | `calibration`, `u_rel_spectrometer` | No radiances |
| A reference seen in flight, its position in the frame, and evidence that it does not fluoresce | `reference`, `roi` | The flight is refused |
| The label of the unit that shares conditions, normally the flying day | `day` (new key) | Each flight counts as its own unit, which overstates the number of units |
| Sun zenith angle at the reference and its rate | `geometry: {sza_deg, sza_rate_deg_per_min}` (new key) | No learned correction; minimum version only |
| Panels seen again at known times | `panel_passes: [{minutes, frames: {in, out}, roi}]` (new key) | No training, no test of the drift |
| Time of the pass over the field | `field_minutes` (new key) | The value `minutes_if_missing` is assumed and flagged |
| Flights made on purpose outside the usual conditions | `role: "challenge: <name>"` (new key) | No test of the gates beyond the test days |
| Sizes of the effects that frames do not show: session, height, haze, sun drift, absorption | `CHOICES` | The values of the teaching model are used. **They say nothing about your instrument** |
| Patch size and the patches per frame | `patch`, `grid` in `CHOICES` | 6 patches of 8 × 8 pixels: far too few for real frames |

Example of the new keys, next to those of the package's README:

```yaml
flights:
  - name: <flight>
    day: <label of the flying day>
    frames: {in: <pattern>, out: <pattern>}
    field_minutes: <minutes after the reference>
    geometry: {sza_deg: <degrees>, sza_rate_deg_per_min: <degrees per minute>}
    reference: {frames: {in: <pattern>, out: <pattern>}, roi: [y0, y1, x0, x1]}
    panel_passes:
      - {minutes: <minutes after the reference>, frames: {in: <pattern>, out: <pattern>}}
```

Never write into the data folder. Never commit raw data.

**How many days?** A conformal statement at level $1 - \alpha$ needs $K \ge (1 - \alpha)/\alpha$ calibration days: 9 for 90 %, 4 for 80 %. The sealed design takes 15 for calibration, 15 for test and at least 6 for training. Few campaigns have that. Change `days` and `alpha` in M0, before sealing:

| Usable days | What is possible |
|---|---|
| fewer than about 14 | budget, panel check per day, shares; no calibrated interval. The minimum viable version |
| about 14 | $\alpha = 0.2$: 4 calibration, 4 test, 6 training days; list the test days one by one: if all of them are fully covered, the $t$ interval has width zero and means nothing |
| about 20 | $\alpha = 0.1$: 9, 5 and 6; the largest calibration scores decide the width |
| 36 or more | the sealed design |

With too few days the notebook runs the full analysis on the stand-in and `minimum_viable` on your flights, and labels each.

## 4. Plan

Ten sessions of 2 h. Log the hours in `log/hours.csv`.

| Day | Milestone | Work | Hours |
|---|---|---|---|
| 1 | M0 | Read this brief. List the days and items you have (section 3). Draft the pre-registration. Write the proof of section 5B closed-book | 2 |
| 2 | M1 | The budget of a corrected FLD; its check over training days; the minimum version on your own flights | 2 |
| 3 | M2 | Weight decay by left-out days; the bootstrap over days; spread against error | 2 |
| 4 | M3, M4 | Finish, seal and commit the pre-registration. Calibrate. Open the test days | 2 |
| 5 | M5 | The three gates; the challenge days | 2 |
| 6 | M6, M7 | Shares by support; repeated campaigns; interventions; planning | 2 |
| 7 | M7, M8 | The datasheet. Freeze the numbers: tests pass | 2 |
| 8 | Report | Sections 1 to 4 of `report_template.md` | 2 |
| 9 | Report | Sections 5 to 8, figures, abstract. Check every number against `results.json`. Send report, datasheet and `review_form.md` to the reviewer | 2 |
| 10 | Talk, review | Prepare and give the talk. Answer the review in writing. Mark yourself against `solutions/rubric.md`; update `log/progress.yaml` | 2 |

Analysis 14 h, report 4 h, talk and review 2 h. If the analysis overruns, cut the third part of M7 in the world with more haze, then the gate statistics over campaigns. Do not cut the pre-registration, the error bars or the datasheet.

### Minimum viable version (about 10 h)

M0 (2 h); M1 with `minimum_viable` on your flights (2 h); M2 to M4 on the stand-in, of M2 only `member_weights` and the choice of the weight decay (2 h); M5 and M6 without the discussion (1 h); the datasheet for **your** flights, filled in by hand from `results["minimum_viable"]` (1 h); a report of two pages with the table of section 3 filled in (2 h). Leave out the spread check of M2 and all of M7; the tests skip what is missing. The datasheet then says "budget only, not validated over days" and gives the level $K/(K + 1)$ that your days would allow. This can reach 70 points, the pass mark, if everything in it is right; the rubric says which criteria it leaves out. It is also the sensible first step if references or panels are still to be flown.

## 5. Required analyses

Criteria with numbers apply to the stand-in and are checked by `tests/test_lab.py`. On own data the same quantities are reported, and the criteria become claims to defend.

### A. Budget and model uncertainty (M1, M2)

- *Accepted when:* seven rows are propagated analytically; the visible part is checked by the mean of $(e/u)^2$ over training **days**, with its interval; the weight decay is chosen by left-out training days; the spread of the members is compared with the error of the correction for three ways of weighting, and the remaining gap is stated.

### B. Calibration with days of any size (M3)

Let day $j$ have $m_j \ge 1$ scores, and let $\hat F_j(q)$ be the share of them that are at most $q$. With $K$ calibration days define
$$\hat q = \inf\Big\{q : \sum_{j=1}^K\hat F_j(q) \ge (1 - \alpha)(K + 1)\Big\}, \qquad \hat q = \infty \text{ if } K < (1 - \alpha)(K + 1).$$

**Assumptions.** **D1** The days $1, \dots, K + 1$, each with its size and scores, are exchangeable. **D2** The score function (retrieval, budget, training) does not depend on them.

**Claim.** (a) $\mathbb E\big[\hat F_{K+1}(\hat q)\big] \ge 1 - \alpha$. (b) If $\hat q$ is finite, no two scores are equal and every day has at least $m$ scores, $\mathbb E\big[\hat F_{K+1}(\hat q)\big] \le 1 - \alpha + \dfrac{1 + 1/m}{K + 1}$.

*Derivation.* (a) If $\hat q = \infty$ the share is 1. Otherwise let $q^\ast = \inf\{q : \sum_{j=1}^{K+1}\hat F_j(q) \ge (1 - \alpha)(K + 1)\}$. Adding the non-negative term of day $K + 1$ can only make the condition easier, so $q^\ast \le \hat q$. $q^\ast$ is a symmetric function of the $K + 1$ days, so by D1 $\mathbb E\hat F_j(q^\ast)$ is the same for every $j$ and equals the mean $\frac1{K+1}\mathbb E\sum_j\hat F_j(q^\ast) \ge 1 - \alpha$; the infimum is attained because the $\hat F_j$ are right-continuous steps. Since $\hat F_{K+1}$ does not decrease, $\hat F_{K+1}(\hat q) \ge \hat F_{K+1}(q^\ast)$.

(b) Let $\hat q_{-i}$ be computed from all $K + 1$ days except $i$, and $Q = \inf\{q : \sum_{j=1}^{K+1}\hat F_j(q) \ge (1 - \alpha)(K + 1) + 1\}$, which is finite exactly when $\hat q$ can be. At $Q$ the sum without day $i$ is at least $(1 - \alpha)(K + 1)$, because $\hat F_i \le 1$; hence $\hat q_{-i} \le Q$. By D1, $\mathbb E\hat F_{K+1}(\hat q) = \frac1{K+1}\mathbb E\sum_i\hat F_i(\hat q_{-i}) \le \frac1{K+1}\mathbb E\sum_i\hat F_i(Q)$. Without ties the sum rises in steps of at most $1/m$, so at $Q$ it is at most $(1 - \alpha)(K + 1) + 1 + 1/m$. $\qquad\blacksquare$

The claim is about the expected *share of a new day's patches*, averaged over calibration sets. It is not a statement about each day, about selected patches, or about rows that injected labels do not contain. For equal sizes $\hat q$ is the rank rule of Project 2.

- *Accepted when:* the factor is computed with the day as the unit; the visible and the hidden part are kept apart; the number of calibration days is stated beside the level.

### C. The comparison (M4)

- *Accepted when:* the family of three differences is reported by the reporting rule, with Holm's correction and detectable differences; the adoption rule is applied as sealed; the audit on vegetation, if there is one, is marked as not available on real flights.

### D. Gates (M5)

- *Accepted when:* refusals are given by gate, for the test days and every challenge; the false-alarm probability of the null test is stated; coverage after selection is called a measurement, not a guarantee.

### E. Drivers (M6, M7)

- *Accepted when:* shares are given for a patch, a flight, a day and the campaign, with the scope of each row; each leading row has an action beside it; on the stand-in the shares are compared with interventions, in a world where the budget is right and in one where it is wrong.

### F. What one campaign shows (M7)

- *Accepted when:* the error bar over days is tested against its own target and against the mean over campaigns, and the report says for which conclusion it is valid.

### G. Datasheet (M8)

- *Accepted when:* every field of the template is filled, each number comes from `results`, and the page can be understood without the report.

### Required figures and tables

| | Content | From |
|---|---|---|
| Table 1 | the effects table with the scope of each row and its origin: measured, certificate, assumed | M1 |
| Table 2 | score, coverage, width and error of three retrievals on the test days, ± over days; the family of differences | M4 |
| Table 3 | refusals by gate | M5 |
| Table 4 | shares by support; stated shares and interventions | M6, M7 |
| Figure 1 | the differences, day by day | M4 |
| Figure 2 | shares by support | M6 |
| Figure 3 | your map with refused patches marked (to be drawn from `GATED`) | M5 |

## 6. What the stand-in cannot show

The generator and the budget were written by the same hand. That the budget covers, that the shares agree with the interventions, and that files and simulation agree shows that the program is right, not that the model is. In particular the stand-in contains **no**

- misregistration, parallax or motion between the two cameras, and no mosaicking;
- fixed-pattern noise, non-linearity, stray light, temperature drift or change of exposure;
- canopy structure, shade, view-angle effects, mixed patches, or slope of the reflectance between the bands;
- difference between the reference, the panels and the field other than brightness; panels fill the frame;
- error in the sun angle, the times or the day labels;
- law of drift other than the one from which the two coefficients were derived, which favours the repair;
- dependence between days: weather and crop do not change through the season;
- independent measurement of $F$. The audit uses a truth that exists only because the frames were generated.

It is also generous: 42 days of two flights, each with a reference and three panel passes.

## 7. Deliverables and how each is checked

| Deliverable | Where | Checked by |
|---|---|---|
| Pre-registration | `preregistration.md` and `preregistration.json`, committed before M4 | the commit dates; gate G2 of the rubric |
| Reproducible code | `project.ipynb`, run to its last cell; `results.json` | `python -m pytest semester4/4.15_project/tests/test_lab.py -q` passes; a second run on the same machine gives the same `results.json` |
| Datasheet | `datasheet.md` | rubric, criteria D1 and D2; question A of the review |
| Report, 8 pages | `report.md` or `report.pdf` in this folder | every number is in `results.json` or follows from it in one stated step; rubric, R1 to R5 |
| Talk, 15 minutes | slides in this folder; given to a listener or recorded | rubric, T1 and T2 |
| One human review | `review_<name>.md` | every point answered in writing, in half a page |

**Pass.** 70 of 100 on `solutions/rubric.md`, with both gates met. **Then** compare with `solutions/reference_report.md`.

## 8. Sources

- JCGM 100:2008 (GUM). Mittaz, Merchant and Woolliams, *Applying principles of metrology to historical Earth observations from satellites*, Metrologia (2019), for effects tables and correlation scopes.
- Rubin, *The Bayesian bootstrap*, Annals of Statistics (1981). Lakshminarayanan, Pritzel and Blundell (arXiv:1612.01474) for ensembles.
- Tibshirani, Barber, Candès and Ramdas, *Conformal prediction under covariate shift* (2019). Holm, *A simple sequentially rejective multiple test procedure*, Scandinavian Journal of Statistics (1979).
- Miller (arXiv:2411.00640) for clustered comparisons. Gebru et al., *Datasheets for datasets* (arXiv:1803.09010), for the idea of a datasheet.
- The notes of the weeks named at the top, and the reports of your Projects 1 to 3.
