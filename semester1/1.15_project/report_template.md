# Report template — the instrument budget as a thesis-methods section

Six pages of A4 at 11 pt, including tables and at most four figures; references and the appendix do not count. Write it as the methods section of your thesis: a reader from your field, who has not taken this course, must be able to reproduce the budget from the text and to judge which of its numbers to trust.

Copy this file to `report.md` and replace the instructions by your text. The page budget adds up to six.

| Section | Pages |
|---|---|
| Abstract | 0.25 |
| 1. Measurand and measurement model | 0.75 |
| 2. Instrument, data and calibration | 1.0 |
| 3. Effects and their correlation structure | 1.0 |
| 4. Propagation | 0.75 |
| 5. Results: the budget | 1.0 |
| 6. Validation | 0.75 |
| 7. Limitations and sensitivity | 0.5 |

General rules, which the rubric marks:

- State every uncertainty as a **standard uncertainty** unless you say otherwise, with its unit, and for $F$ also as a share of $F$. If you quote an interval, give its coverage and how it was obtained.
- Two significant digits for an uncertainty; the estimate to the same decimal place.
- Every number in the text is in `results.json` or follows from it in one step that the text shows.
- Past tense for what was done, present tense for what holds.
- Mark every assumed number as assumed, at the place where it is used and in the table.
- "Error" for a difference from the truth, "uncertainty" for a stated dispersion (NOTATION.md). Do not write "accuracy of 5 %".

---

## Title

*Name the instrument, the measurand and the data.* Example form: "Uncertainty budget of sun-induced fluorescence at 760 nm from a two-camera UAV system: effects, propagation and validation". If the numbers come from the synthetic stand-in, the title says so.

## Abstract (about 120 words)

**Must contain:** the measurand; the two routes; the headline numbers ($u(F)$ per pixel and per plot, as value and as share of $F$, for the route you will use); the three largest effects at each scale; the outcome of the validation in one sentence; the main limitation in one sentence.

**Typical mistakes:** an abstract that describes what was done and contains no number; a single "the uncertainty is 5 %" without saying of what scale, of which route, with which coverage.

## 1. Measurand and measurement model

**Must contain:**

- The measurand in words and units: fluorescence radiance at the in-band wavelength, at the top of the canopy or at the sensor (say which), per pixel and as a plot mean, with the plot size.
- The measurement function from dark-corrected signals to $F$ for each route, with every symbol defined: the calibration line per camera, the band depth or the ratio of the reference signals, the path term.
- The assumptions under which the function holds (for the reference route, R1 to R3 of Week 1.7), each in one line.
- One sentence on why two routes are compared.

**Typical mistakes:** giving the FLD formula in radiances only, so that the calibration and the reference do not appear in the model and cannot appear in the budget; not saying at which level (sensor or canopy) $F$ is defined; symbols used before they are defined.

## 2. Instrument, data and calibration

**Must contain:**

- The instrument in four lines: cameras, bands (centre and width), field of view, bit depth.
- The data: calibration levels and frames per level, dark frames, flights, frames per flight, reference, exposure times. A small table is best.
- The noise model of each camera: gain, read noise, how obtained, and the check against flight frames.
- The calibration model: what is regressed on what; the noise covariance and where each part comes from; the prior with its numbers; what the model leaves out (exact regressor, linearity) with the evidence that this is acceptable.
- **Table 2:** posterior mean and standard deviation of the four parameters, their correlation matrix, and the common-mode and differential-mode uncertainty of the gains.
- One sentence for the reader who wants a single number: which part of the gain uncertainty affects $F$ and how strongly.

**Typical mistakes:** "gain $298.8 \pm 6.0$, offset $-1.1 \pm 3.7$" without the correlations, which makes the table useless for propagation; quoting the spectrometer's 2 % as the calibration uncertainty; a posterior standard deviation of the offset that is the prior's, reported as a measurement; no statement of the prior at all.

## 3. Effects and their correlation structure

**Must contain:**

- **Table 1:** the effects table. One row per effect; columns for where it enters the model, size, evaluation (A, B or assumed), distribution, and the error-correlation form along bands, pixels, frames and flights.
- For each row that is not obvious, one sentence of justification of its structure. The rows that decide the result deserve the most words.
- For each assumed row: the source of the number, and the measurement that would replace it.
- The effects that are known and not propagated, in one list with orders of magnitude.

**Typical mistakes:** a budget table with sizes only, so that nothing can be averaged correctly; "systematic" and "random" used without saying along which dimension; an effect counted twice under two names (for example temperature acting on offset and on gain); calling a ratio's error "common" when it is differential between the bands; leaving out the rows that are hard to quantify.

## 4. Propagation

**Must contain:**

- The law of propagation as used: how the sensitivities were obtained (analytic or by finite differences, with the step), and how the covariance between pixels was carried to the plot means.
- The Monte Carlo as used: what was drawn from which distribution, how many draws, and what the draws' own uncertainty is.
- The comparison of the two: ratio of standard uncertainties per pixel and per plot, the shift of the mean with its standard error, and the conclusion on whether first order suffices. If there is a strongly non-linear input, the size of its second-order term.
- How the structure along frames and flights was used to state the uncertainty of a mean over frames and over flights.

**Typical mistakes:** "Monte Carlo confirmed the result" without a number or a tolerance; reading Monte Carlo noise as a real difference, or the reverse; propagating per pixel and then dividing by $\sqrt N$ for the plot mean, which is wrong for every row that is not independent between pixels; Gaussian draws for a quantity that was stated as rectangular.

## 5. Results: the budget

**Must contain:**

- **Table 3:** the full budget of each route. Per effect: standard uncertainty for a typical pixel and a typical plot mean, and its share of the variance at each scale. Totals as values and as shares of $F$.
- **Figure 5:** the same as bars.
- The answer to the project's question in two sentences: $u(F)$ per pixel and per plot, and the three largest effects at each scale.
- The rule that turns the per-pixel ranking into the per-plot ranking, and what it implies for where to spend effort.
- The comparison of the routes: what the reference changes, in numbers.
- The uncertainty of a mean over several flights, and which rows do not shrink.

**Typical mistakes:** one ranking for all scales; shares that do not add to one without saying why; reporting the exercised budget of a simulation as the instrument's uncertainty; a total without its largest term named; percentages of $F$ without the value of $F$ they refer to.

## 6. Validation

**Must contain:**

- Each test in one sentence: what is known, what is compared, at which scale.
- **Table 4:** coverage of the 95 % interval per pixel, and for the plot means the number covered and $\chi^2$ with its degrees of freedom and $p$-value, for each test.
- **Figure 6.**
- Every failure met on the way, what caused it, and what was changed. A validation that passed at the first attempt is rare; say so if it did.
- For each test, what it is blind to. In particular: which rows of the budget no test in this report has checked.

**Typical mistakes:** validating per pixel only, where noise hides every smooth error; comparing plot means with independent uncertainties when the plots share errors; enlarging a row until the test passes; calling agreement between the law of propagation and Monte Carlo a validation (it tests the arithmetic, not the model); claiming that a budget is validated when the test exercises only some of its rows.

## 7. Limitations and sensitivity

**Must contain:**

- The sensitivity result: the weakest assumption, the range over which it was varied, and what happens to $u(F)$ and to the ranking.
- The effects outside the scope (brief, section 2) that matter for this instrument, each with one line.
- What the budget would need to become traceable: which rows lack a documented chain to a reference (Week 1.6, section 2).
- The next measurement you would make, and the row it would replace.

**Typical mistakes:** a list of generic caveats with no numbers; limitations that contradict the abstract's confidence; no statement of what would change the conclusion.

## References

Cite what you used: the GUM and its Supplement 1 by their JCGM numbers, the source of each Type B figure (certificate, data sheet), and papers on your instrument. Do not cite course notes in a thesis; cite what they cite.

## Appendix (not counted)

- **Assumptions register:** every assumed number, its value, its source, the row it feeds.
- **Reproducibility:** repository commit, command to run, data manifest, seed, software versions, and the date of each data set.
- **Number index:** for each number in the abstract and in section 5, the key in `results.json`.
