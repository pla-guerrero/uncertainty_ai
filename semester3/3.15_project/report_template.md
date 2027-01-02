# Report template — a learned retrieval under shift

Six pages of A4 at 11 pt, including tables and at most four figures; references and the appendix do not count. Write for a reader from remote sensing who has seen networks with small test errors and wants to know whether to use this one on the next flight. Projects 1 and 2 are the sources of the budget and of the calibration over flights: cite them, do not repeat them.

Copy this file to `report.md` and replace the instructions by your text. The page budget adds up to six.

| Section | Pages |
|---|---|
| Abstract | 0.25 |
| 1. Question and decision rule | 0.5 |
| 2. Evidence | 0.5 |
| 3. Retrievals | 1.0 |
| 4. Where the uncertainty comes from | 1.25 |
| 5. New flights and shift | 1.25 |
| 6. What the labels cannot show | 0.75 |
| 7. Recommendation and limitations | 0.5 |

General rules, which the rubric marks:

- Every error and every coverage says **on which flights**: held-out patches of the training flights, new flights like them, or shifted flights.
- Every coverage says **against which label**: injected on a panel, or the true $F$ of a simulation.
- Counts are given in flights first: "24 flights with 12 patches each", not "288 samples".
- "Better" is followed by: than what, in which score, by how much, with which interval.
- Every number in the text is in `results.json` or follows from it in one step that the text shows.
- Mark every assumed number as assumed, at the place where it is used.

---

## Title

Name the measurand, the kind of model and the shift. If the numbers come from a simulation, the title says so.

## Abstract (about 120 words)

**Must contain:** the decision rule in one clause; the verdict against the FLD with its budget, with the difference and its interval; the verdict against the repaired FLD; the coverage within the training flights and in new ones; the shifts under which the retrieval must not be used; the errors that no label tested.

**Typical mistakes:** a test error without its flights; "calibrated uncertainty" without the condition; leaving out the baseline that won.

## 1. Question and decision rule

**Must contain:** the measurand; the FLD in one equation; what a network could add and from which inputs; the decision rule with the date on which it was fixed.

**Typical mistakes:** a rule written after the result; a comparison of rms errors only, which ignores what each method says about its error.

## 2. Evidence

**Must contain:** the three kinds of evidence of the brief, section 3, and which result rests on which; what is drawn once per campaign, per flight and per patch; the number of flights used for training, calibration, test and for choosing settings, without overlap.

**Typical mistakes:** the pilot campaigns not mentioned; the twelve labelled patches per flight not recognised as a cost.

## 3. Retrievals

**Must contain:** the FLD with its eight rows and their check; hybrid, direct network and repair, one equation each; how the weight decay was chosen and what a choice by patches would have given; **Figure 1**.

**Typical mistakes:** the architecture described in more detail than the inputs; no word on inputs that are constant within a flight.

## 4. Where the uncertainty comes from

**Must contain:**

- **Table 1**, the component table, and **Table 2**, the ablation, with **Figure 2** if it adds to the table.
- Which rows of the budget are already in the learned noise, and why only the others are added.
- The mean of a flight: what the learned variance cannot say about it.

**Typical mistakes:** "epistemic" and "aleatoric" as labels in place of what was computed; the best coverage of the table recommended although it comes from counting twice.

## 5. New flights and shift

**Must contain:** **Table 3** with the verdicts; the final interval and which part of it a theorem covers; **Figure 3**; for each shift what the inputs show, what an in-flight test shows and what to do; **Figure 4** or the numbers of M7.

**Typical mistakes:** shifts listed without a decision; the repair missing from the table; an infinite conformal factor presented as a failure of the code.

## 6. What the labels cannot show

**Must contain:** **Table 4** with apparent and true coverage; Claim 1 of the brief in words; for each untested row the measurement that would test it.

**Typical mistakes:** "validated with injected fluorescence" without the list; the hidden rows described as small because their stated size is small.

## 7. Recommendation and limitations

**Must contain:** which retrieval you would put into the processing chain now, and the sentence that would stand beside its map; the number of labelled flights at which you would decide again; what the program does with a flight outside the training range; what the simulation cannot tell.

**Typical mistakes:** recommending the network because the project was about it; "more data" without a number of flights.

## References

The GUM by its JCGM number; one source each for mean–variance networks, ensembles and conformal prediction under shift; the source of every Type B figure. Do not cite course notes in a thesis; cite what they cite.

## Appendix (not counted)

- **The first versions** of the decision rule and the two tables, from M0, unchanged, with one line per cell that you changed.
- **The proofs** of the brief's section 5E in your own words.
- **Assumptions register:** every assumed number, its value, its source, where it is used, including the simulated season and the haze.
- **Reproducibility:** repository commit, command to run, data manifest, seeds, versions of numpy and torch.
