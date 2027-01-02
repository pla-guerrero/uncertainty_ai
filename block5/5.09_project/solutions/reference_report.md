# Reference report — planner or pattern for a stress map in four minutes, on simulated fields

**Nothing was flown.** Field, camera, vehicle and costs are assumed. Numbers come from `solutions/project_solution.ipynb`, those marked R from `solutions/replication.py`; both are checked by `tests/test_solutions.py`. The report is a worked example of form and shorter than yours. ± is the half-width of a 95 % *t* interval over fields. Costs are per plot, in units of the cost of treating a healthy plot.

**Abstract.** On 300 simulated fields a greedy adaptive planner had a lower decision cost than a tuned lawnmower in the same 240 s: −0.0073 ± 0.0055, or 5.8 %. The sealed rule adopts it. **The advantage is probably smaller:** a repetition on 1500 new fields gave −0.0030 ± 0.0025, or 2.4 % (R). The lawnmower wins where the noise law is wrong (the planner costs 29 % more), where the threshold is changed after landing (11 %) and where patches are small (9 %). The planner's 90 % intervals cover 0.92 of the plots and 0.94 of the stressed areas if the model is right, and as little as 0.71 and 0.56 if the calibration offset is three times the stated one. Calibration on simulated fields does not repair that. We would fly the lawnmower until the noise law has been measured.

## 1. Question, population, rules

Does a planned flight of 240 s give a cheaper stress map than the best lawnmower of the same duration, for fields of 120 m drawn from the believed world? The machine-readable choices were sealed before the held-out fields were flown and not changed. The written pre-registration was typed afterwards, and the author had seen earlier runs, so the seal shows the procedure and no foresight. Adoption rule: leave the lawnmower only for a planner that is better (5 %) and whose area interval covers at least 0.85.

*All runs of this comparison*, planner minus lawnmower:

| Run | Fields | Difference of cost |
|---|---|---|
| exploration, before the seal | 40 | +0.0153 ± 0.0165 |
| check without tilt, before the seal | 150 | +0.0026 ± 0.0080 |
| check without any displacement, before the seal | 150 | −0.0006 ± 0.0078 |
| pilot M3, before the seal | 40 | −0.0082 ± 0.0128 |
| **sealed comparison, M4** | 300 | −0.0073 ± 0.0055 |
| repetition after the seal (R) | 1500 | −0.0030 ± 0.0025 |

The first three were made while the program was written; they are recorded by hand and cannot be re-run from this folder. The second and third concern slightly different worlds.

## 2. Simulated field, camera and vehicle

The index is a smooth random field with a length of 30 m; 22 % of the plots of 10 m are stressed. A reading has four errors, all sizes assumed:

| Effect | Size | Scope |
|---|---|---|
| pixel noise | 0.3 at 10 m, in proportion to altitude | image |
| path | 0.1 at 10 m, with its square | image |
| displacement | 1.5 m and 1° per axis | flight |
| calibration offset | 0.2 | flight |

The standard deviation of a reading, without the offset, is 0.34, 0.73 and 2.00 at 10, 20 and 40 m. The map carries the offset as an unknown and treats the displacement as independent noise, 13 % of the variance at 10 m. That is an approximation: its size is overstated by about 40 %, its sharing within a flight is ignored.

## 3. Planner, pattern and map

A plot is treated if its probability of stress exceeds 0.25, since a missed stressed plot costs 3. The planner flies the leg with the largest expected reduction of that cost per second, one leg ahead. The lawnmower is the best of 33 by expected cost: 7 lines at 10 m, one pass in 230 s. Climb, stops and turns are on both clocks. At 240 s a greedy plan fixed before take-off would be worse than the pattern (expected cost 0.1270 against 0.1223), so any advantage must come from the readings.

The stressed area has an interval from the joint posterior of the plots.

## 4. Planner against pattern

Population: fields of the believed world. Unit: field, 300. Redrawn: field and errors. Held fixed: kernel, costs, threshold, start corner. One comparison, no correction.

| | cost | stated cost | wrong labels |
|---|---|---|---|
| lawnmower | 0.126 ± 0.009 | 0.126 | 7.2 % |
| planner | 0.119 ± 0.008 | 0.120 | 7.3 % |
| difference | −0.0073 ± 0.0055 | −0.0060 ± 0.0023 | +0.07 ± 0.29 points |

The primary *p*-value is 0.0096. The planner was better on 50 % of the fields and worse on 40 %. Sealed verdict: planner, since its area interval covers 0.94.

**How much to believe.** The detectable difference was 0.0078, more than the estimate. In such a design a significant result is on average too large. The repetition (R) confirms the sign and halves the size. Split into five campaigns of 300 fields, it would have given no significant result in any of them; drawing 300 of its fields at random gives one in 19 % of the draws. With another seed the sealed rule would most likely have kept the lawnmower. In the repetition the stated costs promise the planner more than it delivers, −0.0057 ± 0.0010 against −0.0030; the gap is 0.0027 ± 0.0026. The displacement, which the map simplifies, is a possible reason and was not tested.

## 5. Validity of the intervals

Factors from 99 simulated fields: 1.71 standard deviations for the lawnmower, 1.77 for the planner, no widening of the area interval. Coverage of calibrated 90 % intervals, 300 fields in the first row and 100 in the others:

| World | plots, lawnmower | plots, planner | area, lawnmower | area, planner |
|---|---|---|---|---|
| as modelled | 0.91 ± 0.01 | 0.92 ± 0.01 | 0.95 ± 0.03 | 0.94 ± 0.03 |
| patches 15 m | 0.76 ± 0.02 | 0.79 ± 0.01 | 0.87 ± 0.07 | 0.85 ± 0.07 |
| path noise × 3 | 0.88 ± 0.01 | 0.79 ± 0.02 | 0.92 ± 0.05 | 0.90 ± 0.06 |
| offset × 3 | 0.67 ± 0.06 | 0.71 ± 0.05 | 0.60 ± 0.10 | 0.56 ± 0.10 |
| displaced 6 m | 0.78 ± 0.03 | 0.81 ± 0.02 | 0.87 ± 0.07 | 0.87 ± 0.07 |

Every interval per plot is too narrow in every wrong world. The calibration fields came from the belief and could not know. Adding the plots as if independent gives an area interval that covers 0.42 (lawnmower) and 0.44 (planner) with the right model. A map without the offset states a width of 0.075 in place of 0.207 and covers 0.57 in place of 0.93 (100 fields).

Choosing the path by the readings did no harm: before calibration the coverage is 0.891 for the planner and 0.894 for the lawnmower.

If 19 fields with ground truth came from the world as it is, the mean coverage of the planner's intervals would return to 0.94 or 0.95 per plot and to between 0.90 and 0.95 for the area. In the world with the large offset 5 % of such trials would still give less than 0.77 for the area.

## 6. When the pattern wins

Nine secondary cases, 100 fields each (300 for the changed threshold), one family, Holm:

| Case | planner minus lawnmower | in % | Holm | verdict | told before take-off |
|---|---|---|---|---|---|
| 90 s | −0.0119 ± 0.0215 | −5 | 0.92 | open | planner |
| 400 s | −0.0040 ± 0.0066 | −4 | 0.92 | open | planner |
| patches 15 m, known | +0.0149 ± 0.0102 | +9 | 0.032 | **lawnmower** | lawnmower |
| pause 3 s per leg | −0.0047 ± 0.0101 | −4 | 0.92 | open | open |
| threshold changed | +0.0178 ± 0.0071 | +11 | below 0.001 | **lawnmower** | no |
| wrong: patches 15 m | −0.0141 ± 0.0115 | −7 | 0.10 | open | no |
| wrong: path noise × 3 | +0.0418 ± 0.0142 | +29 | below 0.001 | **lawnmower** | no |
| wrong: offset × 3 | −0.0065 ± 0.0095 | −3 | 0.89 | open | no |
| wrong: displaced 6 m | −0.0022 ± 0.0097 | −1 | 0.92 | open | no |

The planner wins no case after correction; the lawnmower wins three.

- *Noise law.* The planner flies 89 % of its legs above 10 m, where the path term is large, because its model says that this pays. The lawnmower at 10 m hardly feels the error.
- *Threshold.* The planner sharpened the contour it was given. The lawnmower had no opinion.
- *Small patches.* Known to both, and announced by the comparison of stated costs before take-off. The cause was not examined; a planner that looks several legs ahead might do better.

The two largest losses are the ones that no calculation before take-off can announce.

*Ablation* (100 fields, variant minus full planner): without adapting +0.0110 ± 0.0100, survey first +0.0084 ± 0.0108, 20 m only +0.0010 ± 0.0035. None is resolved after Holm's correction. The variants "fixed plan" and "variance" flew the same path and are one result. By stated cost, which holds under the model only, adapting is worth 0.0107 ± 0.0045.

*Stopping* (exploratory, 100 fields, a second costs 0.03): flights of 94 to 334 s, 206 s on average. Total cost against 240 s for all: −0.57 ± 0.76 per field. Against the lawnmower at its best fixed time, 200 s: +0.49 ± 1.25. No gain was shown.

## 7. What a flight trial would need

With the scatter found here, a difference of 10 % of the cost needs 117 fields flown twice, 20 % needs 31, 30 % needs 15; ten fields can detect 38 %. A trial of ten fields cannot decide between planner and pattern at the size found here. It can test the intervals and the noise law, and that is what it should be designed for. Ground truth has to be placed before the flights and measured blind to the maps. The crew needs the pattern as a fallback and limits that the planner cannot leave.

**The legal and operational rules for the place of flight have to be checked before the design is fixed**, with the competent authority and the operator, because the path is chosen on board. This report states no such rule and has not checked any.

## 8. Limitations and recommendation

Not in the simulation: wind, light, processing time, view angle, mixed plots, an index that changes during the flight, uncertain ground truth, and any link between the index and fluorescence. The wrong worlds were chosen by the author, one change at a time; their factors are not estimates.

**Recommendation.** The sealed rule says planner. We would not act on it: the gain is 2 to 6 % and the loss under a wrong noise law is 29 %. That is a judgement made after seeing the results, not part of the sealed rule. Measure the noise against altitude at three heights, and the offset with panels on several days. Until then fly the lawnmower, keep the offset in the map, and give areas with the joint interval. The planner is worth another look if the noise law holds and the threshold is fixed before take-off.
