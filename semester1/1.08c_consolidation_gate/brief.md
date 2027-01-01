# Gate after Parts A and B — brief

One week, 10 h. Nothing new is taught. The week closes what is open, tests what should now be automatic, and decides whether Part C starts next week or after a repair.

## 1. Order of the week

| Step | What | Hours |
|---|---|---|
| 1 | Close any week whose "Done when" list is not ticked | as needed |
| 2 | Drills: the ten entries of `log/errors.md` with the highest cost, each redone closed-book | 3 |
| 3 | Re-derivations that are due on the ladder (`make due`) | 2 |
| 4 | Written gate, 60 minutes, closed-book | 1 + 1 marking |
| 5 | Oral gate, 20 minutes, transcript committed | 0.5 + 0.5 review |
| 6 | Concept inventory again; Brier score of your stated confidences | 1 |
| 7 | Diagnostic for Part C (`diagnostic_part_c.md`), 20 minutes | 0.5 |

## 2. The written gate

Take a **fresh** paper each time. `sample_gate.md` is one complete paper with solutions; use it as the first attempt or as the model for generating others.

**Rules.** Closed-book; a calculator or a Python prompt for arithmetic only; no notes, no course files. Write into `gate_attempt.md`, commit, then open `solutions/`.

**Specification.** Every paper has six questions and 50 points, in these proportions:

| # | Objective | From | Form | Points |
|---|---|---|---|---|
| 1 | Propagate uncertainty through the FLD with and without correlation, and read a budget | 1.1 | computation with a changed scene | 8 |
| 2 | Judge a coverage or calibration claim from counts; say what an interval does and does not mean | 1.2, 1.3 | computation and two sentences | 8 |
| 3 | Control error rates when many pixels or hypotheses are examined | 1.4 | computation | 6 |
| 4 | Obtain gain, read noise and noise regimes from a photon-transfer measurement; say what averaging does not remove | 1.5 | computation from two or three data points | 8 |
| 5 | Build the covariance of the two radiances from an effects table; split into common and differential modes; state a requirement | 1.6 | computation and one design judgement | 10 |
| 6 | Band-depth form, its sensitivity, the path to the sensor, what a reference buys | 1.7, 1.8 | computation and one derivation of at most six lines | 10 |

At least one question must ask for a derivation, and at least one for a judgement that no formula settles ("which would you improve first, and why").

**Generating a paper.** Give the oral-examiner prompt of `tutor/PROMPTS.md` this specification, `sample_gate.md` as a model, and the instruction: *"Write one new paper to this specification, with a different scene (change $E_\text{out}$, $d$, $r$ and $F$), different counts and different effect sizes. Do not show the solutions until I have committed my attempt. Then mark it against the rubric's categories."* Check the examiner's arithmetic on any item where you disagree: recompute with `uqcourse`, as `tests/test_solutions.py` does for the sample paper.

**Pass.** 40 of 50, and no question below half its points.

## 3. The oral gate

Twenty minutes with the oral-examiner prompt. It draws five questions from the pool below, asks one follow-up on each, and marks against `solutions/rubric.md`. Speak or type without notes; commit the transcript as `oral_<date>.md`.

**Pool.**

1. Why can the same input uncertainties give an uncertainty of $F$ of 0.5 % or 68 %?
2. What is the difference between an error and an uncertainty? Give an example where the first is large and the second small.
3. A colleague says a 95 % interval "contains the truth with 95 % probability". Respond.
4. Why does the standard uncertainty of a mean not contain errors common to all readings? What does?
5. When does the linear propagation formula fail, and how would you notice?
6. What does the bootstrap assume, and name one situation in remote sensing where that assumption is false.
7. You test 5000 pixels for an anomaly at the 5 % level and find 300. What have you learned?
8. Why does the slope of variance against mean give the gain of a camera?
9. Which noise does averaging frames not reduce? What does that mean for a mosaic?
10. What is an effects table, and what does it contain that an ordinary budget does not?
11. The spectrometer is good to 2 %. Why does that say almost nothing about the uncertainty of $F$?
12. Explain common mode and differential mode to someone who knows only the FLD formula.
13. Why is the correlation coefficient a poor summary of a two-band calibration?
14. What bias does a noisy reference instrument cause in a calibration line, and what does more data do to it?
15. What is the band depth of an instrument a property of?
16. Why must the retrieval be done per pixel and per frame, before mosaicking?
17. What does a non-fluorescent reference in the scene buy, and what are its conditions?
18. Why does out-of-band leakage look like fluorescence?
19. Why is fluorescence absorbed more strongly than reflected sunlight between canopy and sensor?
20. Why does a band not follow Beer–Lambert's law?
21. A cloud halves the irradiance. Does the retrieval care?
22. Rank the error sources of your own instrument by what you believe their contribution to $u(F)$ to be, and say which belief you trust least.

Question 22 is always asked.

**Pass.** 16 of 20 points.

## 4. Below the mark

Never skip a gate. Below the pass mark on either part:

| Weak objective | Repair |
|---|---|
| 1 | Week 1.1: derivation closed-book, problems P2–P4, lab part A |
| 2 | Weeks 1.2–1.3: coverage problems, and the lab cell that tests coverage by simulation |
| 3 | Week 1.4: problems P1–P3 |
| 4 | Week 1.5: derive the photon-transfer relation; redo the pair-difference part of the lab |
| 5 | Week 1.6: P1, P2, P5 and lab A1–A2 |
| 6 | Weeks 1.7–1.8: derive Result 3 of 1.7 and Result 1 of 1.8; labs A1 and A5 of 1.7, A1 of 1.8 |

Then take a fresh paper. Shift the calendar by the days this takes; do not stack the repair onto Week 1.9.

## 5. After the gate

- Update `log/progress.yaml` with both scores.
- Write five lines in `log/README.md`: what took longer than planned in Parts A and B, and what you will do differently in Part C.
- If the diagnostic for Part C is 8 of 10 or better, Week 1.9 may be done in sprint mode (problems first, notes only where a problem fails).
