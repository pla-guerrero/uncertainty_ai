# Uncertainty datasheet

| Field | Content |
|---|---|
| Product | map of stressed plots (10 m, index above 0.8), treated if the probability of stress exceeds 0.25; stressed area as a share of the field |
| Data | SIMULATED FIELDS, no aircraft, no camera |
| Flight | planner, 240 s including climb, stops and turns, return flight not counted; the path depends on the readings |
| Interval per plot | 90 %, m ± 1.77 sd; factor from 99 simulated fields of the believed world |
| Interval of the area | 90 %, from the joint posterior, widened by 0.000; mean width before widening 0.205 of the field |
| What the level means | average over fields of the believed world; for plots also over the plots of a field. No promise for a single field |
| Validation, model right | 300 simulated fields: plots 0.916 ± 0.008, area 0.940 ± 0.027 (95 % intervals over fields) |
| Validation, model wrong | lowest coverage among 4 wrong worlds: plots 0.71 (offset x3), area 0.56 (offset x3); 100 fields each |
| Validation on real fields | none |
| When the other flight is better | lawnmower; extra cost of the planner: patches 15 m, known (+9 %); threshold changed (+11 %); wrong: path noise x3 (+29 %) |
| Decision cost | 0.119 ± 0.008 per plot, a treated healthy plot costing 1 and a missed stressed one 3; planner minus lawnmower -0.0073 ± 0.0055 |
| Assumed, not measured | patch size 30 m; noise against altitude; calibration offset 0.2; displacement 1.5 m and 1° per axis; speeds and turns; both costs |
| Do not use for | another threshold than the stated one without new validation; adding plots as if independent; fields with smaller patches than assumed; any statement about a real flight |
| Pre-registration | sha256 663894fcc46f4732; deviations: none recorded |
