# Gate after Parts G and H — brief

One week, 10 h. Nothing new is taught. The week closes what is open, tests what should now be automatic, and decides whether Part I starts next week or after a repair. Parts G and H are sixteen weeks: 2.8 to 2.14 (G, predictive uncertainty with guarantees) and 3.1 to 3.9 (H, uncertainty in deep learning).

## 1. Order of the week

| Step | What | Hours |
|---|---|---|
| 1 | Close any week whose "Done when" list is not ticked | as needed |
| 2 | Drills: the ten entries of `log/errors.md` with the highest cost, each redone closed-book | 3 |
| 3 | Re-derivations that are due on the ladder (`make due`) | 2 |
| 4 | Written gate, 60 minutes, closed-book | 1 + 1 marking |
| 5 | Oral gate, 20 minutes, transcript committed | 0.5 + 0.5 review |
| 6 | Concept inventory again; Brier score of your stated confidences | 1 |
| 7 | Diagnostic for Part I (`diagnostic_part_i.md`), 20 minutes | 0.5 |

## 2. The written gate

Take a **fresh** paper each time. `sample_gate.md` is one complete paper with solutions; use it as the first attempt or as the model for generating others.

**Rules.** Closed-book; a calculator or a Python prompt for arithmetic and for values of $\Phi$ and its inverse only; no notes, no course files. Write into `gate_attempt.md`, commit, then open `solutions/`.

**How a paper samples the objectives.** An hour cannot examine sixteen weeks. Three weeks are the fixed core, in every paper, because any uncertainty statement about a learned retrieval from your own instrument rests on them: 2.11 (what a conformal interval guarantees), 3.2 (the propagation of the input covariance) and 3.5 (the variance decomposition of an ensemble). The other thirteen are in four groups, and a paper takes one week from each group. A paper therefore examines seven of the sixteen weeks. The oral takes questions from the nine that are left (section 3).

**Specification.** Every paper has six questions and 50 points:

| # | Status | Objective | From | Form | Points |
|---|---|---|---|---|---|
| 1 | always | Build a split-conformal interval by rank; say over what its coverage is a probability; give the scatter of the coverage between calibration sets; tell guaranteed from not guaranteed statements | 2.11 | computation and four statements to judge | 8 |
| 2 | one of three | *2.8* Estimate an ECE and the level of a calibrated forecaster; temperature scaling. *2.9* One round of multicalibration; a test of calibration; a decision and its calibration. *2.10* Quantiles from the pinball loss; what a Gaussian variance absorbs; random against blocked split | 2.8, 2.9 or 2.10 | computation and a derivation of at most three lines | 8 |
| 3 | one of three | *2.12* Weighted or group-wise conformal quantiles; what weights cannot repair. *2.13* Plots as units; risk control; a prediction-powered mean. *3.7* The reject option; a risk–coverage curve; which shift can be seen without labels | 2.12, 2.13 or 3.7 | computation and one limit of the method | 7 |
| 4 | always | Ambiguity of an ensemble; derive bias, data and initialisation terms; say what the spread measures | 3.5 | computation, derivation of at most five lines, one interpretation | 8 |
| 5 | one of four | *3.1* Gradients of the Gaussian likelihood; what the variance output absorbs. *3.3* The reparametrised gradient; what a factorised posterior, dropout or a Langevin step gets wrong. *3.4* The linearised predictive from the Gauss–Newton matrix; when members are posterior samples. *3.6* The evidential predictive and the quantity its likelihood cannot determine | 3.1, 3.3, 3.4 or 3.6 | short derivation, computation, one interpretation | 7 |
| 6 | always | Derive the first-order propagation of an input covariance through a network; evaluate it by effect, for a pixel and a plot; add a term from the partner week; decide what to improve | 3.2, with one of 2.14, 3.8 or 3.9 | derivation of at most six lines, computation, one design judgement | 12 |

The partner of Question 6 supplies parts (d) and (e): *3.9* a displacement between the bands; *2.14* a comparison with a reference that has its own uncertainty and footprint; *3.8* an effect known only by its bound, and the interval that follows.

Every paper therefore contains the derivations of Questions 4(b) and 6(a), and at least one judgement that no formula settles alone ("which would you improve first, for whom, and on what condition").

**Rotation.** The sample is paper 1. The table gives each of the thirteen weeks at least one turn in four papers.

| Paper | Question 2 | Question 3 | Question 5 | Partner in Question 6 |
|---|---|---|---|---|
| 1 (sample) | 2.8 | 2.12 | 3.1 | 3.9 |
| 2 | 2.10 | 3.7 | 3.3 | 2.14 |
| 3 | 2.9 | 2.13 | 3.4 | 3.8 |
| 4 | your weakest of the three | your weakest of the three | 3.6 | your weakest of the three |

After a failed paper, a week on which you scored below half takes its group's place in the next paper, before the rotation continues.

**Generating a paper.** Give the oral-examiner prompt of `tutor/PROMPTS.md` this specification, `sample_gate.md` as a model, the number of the paper, and the instruction: *"Write one new paper to this specification, with a different scene (change $E_\text{out}$, $d$, $r$ and $F$), different calibration scores, sample sizes, ensemble outputs and error budget. State every assumption a question needs, including what is independent of what and which errors are shared between bands, pixels and plots. Do not show the solutions until I have committed my attempt. Then mark it against the rubric's categories."* Check the examiner's arithmetic on any item where you disagree: recompute it, as `tests/test_solutions.py` does for the sample paper.

**Pass.** 40 of 50, and no question below half its points.

## 3. The oral gate

Twenty minutes with the oral-examiner prompt and the numbers of this section (five questions, which replaces the six to eight of the prompt). Question 25 is always asked. The other four come from the pool below, each from a **different week that your written paper did not examine**. One exception: if you lost more than a quarter of the points on a core question of the paper (Questions 1, 4 or 6), the pool question of that week replaces one of the four. The examiner asks one follow-up on each answer and marks against `solutions/rubric.md`. Speak or type without notes; commit the transcript as `oral_<date>.md`. At least five weeks then remain that neither part has touched: write their numbers into `log/README.md` and do the derivation problem P2 of two of them closed-book before the week ends, the others in the review hours of the first weeks of Part I.

**Pool.** The week is given in brackets.

1. [2.8] The ECE of a classifier falls from 0.07 to 0.03 after recalibration. What do you need to know before you say that miscalibration is left?
2. [2.8] Temperature scaling leaves the accuracy unchanged. Why, and when does it not calibrate however many data you have?
3. [2.9] A forecast is calibrated on average and wrong in the shade. Why does the multicalibration algorithm stop, and what does a small group cost it?
4. [2.10] Why does minimising the pinball loss give a quantile, without any assumption on the noise?
5. [2.10] Intervals cover 90 % under random cross-validation and 70 % under a blocked one. Which number do you report for a new field, and how many test cases do you have?
6. [2.11] A colleague calibrates once on 100 plots and says "these intervals cover 90 %". Correct the sentence.
7. [2.12] Why can no method give 90 % coverage at every $x$ for every distribution with intervals of useful width, and what do groups buy instead?
8. [2.12] Flight 2 has more shade than flight 1. When does weighting repair the coverage, what does it cost, and which change between flights defeats it?
9. [2.13] Twenty reference plots of a hundred pixels each. How many calibration points do you have, and what goes wrong if you answer 2000?
10. [2.13] A map helps to estimate the mean of a field even when it is biased. How, and when does it make the estimate worse?
11. [2.14] How does triple collocation obtain an error variance without a truth, and which shared error ruins it?
12. [2.14] A regression of the product on a reference has a slope of 0.8. Give two explanations, and say how you would tell them apart.
13. [3.1] Why does a mean–variance network neglect the regions it fits worst, and what does the usual fix give up?
14. [3.2] A network has learned the retrieval. Why must the covariance between the two bands be propagated through it, and what does the propagated number leave out?
15. [3.3] Bayes by Backprop has converged. In which directions of function space is its uncertainty too small, and why does more training not help?
16. [3.3] The spread of MC dropout does not shrink with more data. Why, and what is it then a measure of?
17. [3.4] The linearised predictive is often better than sampling the same Gaussian over the weights. Explain with a network of two weights.
18. [3.5] The members of an ensemble agree. Give two reasons why they may all be wrong by the same amount.
19. [3.6] An evidential network reports a large epistemic uncertainty. What can the likelihood of single observations say about that number, and what has set it?
20. [3.7] You may abstain at a fixed cost. Derive the rule, and say what an overconfident classifier does with it.
21. [3.7] Which change between two flights can no score of unlabelled images detect, and what would detect it?
22. [3.8] A smaller network reports less epistemic and more aleatoric uncertainty. Has the sensor become noisier? Which experiment settles it?
23. [3.8] A calibration error is known only by its bound. Compare a uniform distribution with an interval of distributions. What does each claim about the mean of many plots?
24. [3.9] The bands are misregistered by a tenth of a pixel. Why does the error of $F$ depend on the scene, and which pixels decide its effect on a plot mean?
25. You attach a 90 % interval to the fluorescence of a plot from your own two-camera instrument, from a learned retrieval. Over what is the 90 % a probability, how many independent calibration units stand behind it, and which shared errors (band depth, calibration between the cameras, registration) does it not contain? Say which of your numbers you trust least and what measurement would replace it.

Question 25 is always asked.

**Pass.** 16 of 20 points.

## 4. Below the mark

Never skip a gate. Below the pass mark on either part, repair the weeks you missed:

| Weak objective | Repair |
|---|---|
| 2.8 | Derive Results 1 and 2; problems P1, P2, P3; lab A2 and A3 |
| 2.9 | Derive Result 3; P1, P2, P6; lab A4 |
| 2.10 | Derive Results 1, 2 and 3; P2, P3, P6; lab A1 and B4 |
| 2.11 | Derive Results 1, 2 and 3 closed-book; P1, P3, P4; lab A2 and A3 |
| 2.12 | Derive Result 3; P1, P3, P6; lab A2 and A4 |
| 2.13 | Derive Results 2 and 3; P1, P3, P6; lab A1 and A4 |
| 2.14 | Derive Results 2 and 4; P2, P3, P4; lab A2 and A4 |
| 3.1 | Derive Result 2; P1, P2, P6; lab A2 and B2 |
| 3.2 | Derive Results 1 and 3; P2, P3, P4; lab A2 and A3 |
| 3.3 | Derive Results 1 and 2; P2, P4, P5; lab A2 and A4 |
| 3.4 | Derive Results 1 and 2; P1, P2; lab A1 and A2 |
| 3.5 | Derive Results 1 and 2 closed-book; P1, P2, P3; lab A1 |
| 3.6 | Derive Results 1 and 2; P1, P2; lab A1 and A2 |
| 3.7 | Derive Results 1 and 4; P1, P2, P5; lab A1 and A3 |
| 3.8 | Derive Results 2 and 4; P1, P2, P5; lab A2 and A4 |
| 3.9 | Derive Results 1 and 2; P1, P2, P4; lab A1 and A2 |

Then take a fresh paper. If more than three weeks are weak, start with the three that are always examined. Shift the calendar by the days this takes; do not stack the repair onto Week 3.10.

## 5. After the gate

- Update `log/progress.yaml` with both scores.
- Write five lines in `log/README.md`: what took longer than planned in Parts G and H, which weeks the gate did not examine, and what you will do differently in Part I.
- If the diagnostic for Part I is 8 of 10 or better, a week of Part I whose subject you already know may be done in sprint mode (problems first, notes only where a problem fails).
