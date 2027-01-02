# Report template — from raw frames to a datasheet

Eight pages of A4 at 11 pt, including tables and at most three figures; references, datasheet and appendix do not count. Write for a reader from remote sensing who will use the map. Copy this file to `report.md` and replace the instructions. Projects 1 to 3 are cited, not repeated.

| Section | Pages |
|---|---|
| Abstract | 0.25 |
| 1. Question, population, rules | 0.75 |
| 2. Data and instrument | 1.0 |
| 3. Retrieval and its uncertainty | 1.5 |
| 4. Results on the test days | 1.25 |
| 5. Shift and refusal | 0.75 |
| 6. What drives the uncertainty | 1.0 |
| 7. What one campaign can show | 0.75 |
| 8. Limitations and recommendation | 0.75 |

General rules, which the rubric marks:

- Every comparison follows the reporting rule of Week 4.13: population, unit, number of units, paired difference with its interval, sources redrawn and held fixed, family and correction.
- Counts are given in days first: "15 days, 30 flights", not "540 patches".
- Every coverage says against which label and which part of the interval it concerns.
- Every row of the effects table is marked measured, certificate or assumed.
- Results on generated frames carry that word in the sentence, not only in section 2.

---

## Abstract (about 130 words)

**Must contain:** the statement you would sign, with level, unit and domain; the adopted retrieval and its difference from the FLD with its interval; an unresolved comparison, if there is one; the leading row for a patch and for a mean; what was not tested.

## 1. Question, population, rules

**Must contain:** the future flights the statement is about; the pre-registration with its commit; the adoption rule; deviations.

**Typical mistakes:** "the test set" in place of a population; a rule in the past tense that was written after the result.

## 2. Data and instrument

**Must contain:** the filled-in table of the brief's section 3, including the items you could not supply; days by role; **Table 1**. Describe the cameras and the spectrometer from their documents, not from this course.

## 3. Retrieval and its uncertainty

**Must contain:** the corrected FLD in one equation; what was learned from which days; the bootstrap over days and how far its spread falls short; the calibration with its unit; the formula of the interval and which part the theorem covers.

## 4. Results on the test days

**Must contain:** **Table 2** and **Figure 1**; the verdict of the adoption rule; for every unresolved difference the detectable one.

**Typical mistakes:** "no significant difference" without the detectable difference; error bars over patches.

## 5. Shift and refusal

**Must contain:** **Table 3**; the three gates with their thresholds and the false-alarm probability; **Figure 3** if you have a map; what a user receives for a refused flight.

## 6. What drives the uncertainty

**Must contain:** **Table 4** and **Figure 2**; the scope of each row; one action per leading row; what an explanation of a *stated* variance cannot show.

## 7. What one campaign can show

**Must contain:** which sources the error bars redraw; the simulated comparison of the two targets; how many days or campaigns the next question needs.

## 8. Limitations and recommendation

**Must contain:** what was not tested, each with the measurement that would test it; what you would do before the next campaign; the datasheet as an appendix.

**Typical mistakes:** "more data" without a number of days.

## Appendix (not counted)

- The datasheet. The pre-registration with its deviations. The proof of the brief's section 5B in your own words.
- Reproducibility: commit, command, manifest, seeds, versions of numpy and torch.
