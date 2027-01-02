# Report template — a flight plan that looks where the decision is open

Eight pages of A4 at 11 pt, including tables and two figures; references, datasheet and appendix do not count. Write for a reader who flies a pattern today and wants to know whether to stop. Copy this file to `report.md` and replace the instructions.

| Section | Pages |
|---|---|
| Abstract | 0.25 |
| 1. Question, population, rules | 0.75 |
| 2. Simulated field, camera and vehicle | 1.0 |
| 3. Planner, pattern and map | 1.0 |
| 4. Planner against pattern | 1.25 |
| 5. Validity of the intervals | 1.25 |
| 6. When the pattern wins | 1.25 |
| 7. What a flight trial would need | 0.75 |
| 8. Limitations and recommendation | 0.5 |

General rules, which the rubric marks:

- Every comparison follows the reporting rule of Week 4.13. Counts are fields, not plots.
- Every coverage says in which world, for plots or for the area, and over how many fields.
- "Simulated" stands in the sentence, not only in section 2.
- A case has one of three verdicts: planner, lawnmower, open. "Open" is not "equal".

---

## Abstract (about 130 words)

**Must contain:** the primary difference with its interval and number of fields; the largest case in which the pattern wins; the coverage in the believed world and the lowest one found; any other run that changes the conclusion; that nothing was flown.

## 1. Question, population, rules

**Must contain:** the fields the statement is about; the seal with its commit; the adoption rule; deviations; the list of all runs made before the seal.

## 2. Simulated field, camera and vehicle

**Must contain:** **Table 1** with the origin of each size; what is shared by a flight; the approximation in the displacement term and its size.

## 3. Planner, pattern and map

**Must contain:** the objective in one equation; how the pattern was tuned; what is on the clock; how the area interval is formed; **Figure 1**.

**Typical mistake:** an opponent that nobody would fly.

## 4. Planner against pattern

**Must contain:** **Table 2**; the detectable difference; the verdict of the adoption rule; whether stated and realised cost agree.

**Typical mistakes:** a significant difference quoted without its size in per cent; error bars over plots.

## 5. Validity of the intervals

**Must contain:** **Table 3**; what calibration on simulated fields can and cannot repair; the joint against the independent area interval; what ground truth from a few fields would change.

## 6. When the pattern wins

**Must contain:** **Table 4** and **Figure 2**; for each loss its cause as far as it was examined, and whether it can be known before take-off; the ablation; the stopping rule against the best fixed time.

**Typical mistake:** to call a case an exception because it came out badly.

## 7. What a flight trial would need

**Must contain:** the number of fields for a difference that would matter; ground truth and how its places are chosen; fallback and limits; the statement that the rules for the place of flight must be checked, by whom and with whom. Do not quote a rule that you have not read in its current version.

## 8. Limitations and recommendation

**Must contain:** what you would fly next month and why; the one measurement that would change this; the datasheet as an appendix.

## Appendix (not counted)

- The datasheet. The pre-registration with its deviations. The list of runs. The proof of the brief's section 5B in your own words.
- Reproducibility: commit, command, seeds, version of numpy.
