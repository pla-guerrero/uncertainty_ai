# Report template — three intervals and what each guarantees

Six pages of A4 at 11 pt, including tables and at most four figures; references and the appendix do not count. Write for a reader from remote sensing who knows error bars and has never asked what they promise. Project 1's report is the source of the budget: cite it, do not repeat it.

Copy this file to `report.md` and replace the instructions by your text. The page budget adds up to six.

| Section | Pages |
|---|---|
| Abstract | 0.25 |
| 1. Question and retrieval | 0.5 |
| 2. Evidence | 0.5 |
| 3. Three intervals | 1.5 |
| 4. What each interval states | 1.0 |
| 5. Failures | 1.0 |
| 6. Validation | 0.75 |
| 7. Recommendation and limitations | 0.5 |

General rules, which the rubric marks:

- Every interval has its level, its scale (pixel or plot) and its method beside it. "90 %" alone is not a statement.
- Every coverage says **coverage of what, averaged over what**, and whether it comes from the stand-in, the simulated campaign or your data.
- Write "the interval covers in 90 % of repetitions in which … is drawn again", or "the probability of $F$ given …", as the method allows. Do not use one sentence for all three.
- Give counts with their unit: "20 flights with 6 plots each", not "120 samples".
- Every number in the text is in `results.json` or follows from it in one step that the text shows.
- Mark every assumed number as assumed, at the place where it is used.

---

## Title

Name the measurand, the three methods and the data. If the numbers come from the synthetic stand-in and the simulation, the title says so.

## Abstract (about 120 words)

**Must contain:** the three methods; the width of the intervals per pixel and per plot; the one sentence on where they agree and why; the demonstrated failure of each with its coverage; the number of independent calibration units you have; the recommendation.

**Typical mistakes:** "all three methods agree" without saying that they share a model; a ranking of the methods by coverage.

## 1. Question and retrieval

**Must contain:** the measurand; the reference route in one equation with its symbols; which inputs come from Project 1; why the level is 90 %.

**Typical mistakes:** two pages on the budget, which has its own report.

## 2. Evidence

**Must contain:** the three kinds of evidence of the brief, section 3, and which result of the report rests on which; for the simulated campaign, what is drawn once per campaign, per flight and per plot; the number of flights with labels in your data.

**Typical mistakes:** simulated coverages reported as if they had been observed; the structure of the simulation left out, so that the reader cannot know what "a new flight" shares with the old ones.

## 3. Three intervals

**Must contain:**

- *GUM:* the coverage factor and why; normal against Monte Carlo interval.
- *Bayesian:* state, prior with numbers, model parameters; $A$ per pixel and per plot; the posterior standard deviation conditional on $\hat{\mathbf b}$ and with it integrated out.
- *Conformal:* the score; the labels; the unit; $K$, $m$ and the rank; $\hat q$ and what its distance from 1.645 means.
- **Table 2:** the three on the same data.

**Typical mistakes:** a posterior without its prior; $\hat S$ reported as the uncertainty of the product; a conformal quantile from pixels of one frame presented as a statement about other flights.

## 4. What each interval states

**Must contain:**

- **Table 1**, the statement table, in full.
- One paragraph per method that reads its row aloud for one plot of your data.
- The place where the methods make the same assumption. The coverage of the GUM interval and of the posterior with $\mathbf b$ rests on the same effects table.

**Typical mistakes:** "conformal is assumption-free"; "the Bayesian interval contains $F$ with probability 90 %" without the condition; averages left out, so that marginal coverage reads as coverage for this plot.

## 5. Failures

**Must contain:** one failure per method with what was done, what was expected, what happened, and how the user of the product could have noticed. **Figure 1** or **Figure 2**. **Table 3** with the seven intervals.

**Typical mistakes:** a failure explained by "the assumption was violated" without naming the effect; a failure that the reader cannot reproduce; concluding that the method that failed is bad.

## 6. Validation

**Must contain:** $\zeta$ and $E_n$ with the number of independent comparisons and the unit; which rows of the budget the references exercise; **Table 4** on labels; what remains untested.

**Typical mistakes:** counting pixels or plots as comparisons; "validated" for a budget of which the references exercise three rows; $|E_n| \le 1$ quoted as evidence of a correct budget.

## 7. Recommendation and limitations

**Must contain:** the interval you would deliver with a map of $F$, with the sentence that would stand beside it; the number of labelled flights that would change the recommendation; the row of the budget that no planned measurement would detect if it were three times larger; what the simulation cannot tell.

**Typical mistakes:** recommending all three; a recommendation without the sentence.

## References

The GUM and its Supplement 1 by their JCGM numbers; one source each for optimal estimation and conformal prediction; the source of every Type B figure. Do not cite course notes in a thesis; cite what they cite.

## Appendix (not counted)

- **The first statement table**, from M0, unchanged, with one line per cell that you changed.
- **The proof** of the brief's section 5C in your own words.
- **Assumptions register:** every assumed number, its value, its source, where it is used, including the prior.
- **Reproducibility:** repository commit, command to run, data manifest, seeds, the commit of Project 1's results.
