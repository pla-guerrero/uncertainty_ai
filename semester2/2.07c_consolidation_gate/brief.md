# Gate after Parts C to F — brief

One week, 10 h. Nothing new is taught. The week closes what is open, tests what should now be automatic, and decides whether Part G starts next week or after a repair. Parts C to F are thirteen weeks: 1.9 to 1.12 (C, Bayesian inference and decisions), 1.13 and 1.14 (D, computation), 2.1 and 2.2 (E, Gaussian processes and spatial statistics), 2.3 to 2.7 (F, models and simulators).

## 1. Order of the week

| Step | What | Hours |
|---|---|---|
| 1 | Close any week whose "Done when" list is not ticked | as needed |
| 2 | Drills: the ten entries of `log/errors.md` with the highest cost, each redone closed-book | 3 |
| 3 | Re-derivations that are due on the ladder (`make due`) | 2 |
| 4 | Written gate, 60 minutes, closed-book | 1 + 1 marking |
| 5 | Oral gate, 20 minutes, transcript committed | 0.5 + 0.5 review |
| 6 | Concept inventory again; Brier score of your stated confidences | 1 |
| 7 | Diagnostic for Part G (`diagnostic_part_g.md`), 20 minutes | 0.5 |

## 2. The written gate

Take a **fresh** paper each time. `sample_gate.md` is one complete paper with solutions; use it as the first attempt or as the model for generating others.

**Rules.** Closed-book; a calculator or a Python prompt for arithmetic and for values of $\Phi$ and its inverse only; no notes, no course files. Write into `gate_attempt.md`, commit, then open `solutions/`.

**How a paper samples the objectives.** An hour cannot examine thirteen weeks. Four weeks are in every paper, because the later parts and your own instrument rest on them: 1.9, 2.2, 2.4 and 2.6. The other nine are in three groups, and a paper takes one week from each group. A paper therefore examines seven of the thirteen weeks. The oral takes four questions from the six that are left (section 3).

**Specification.** Every paper has six questions and 50 points:

| # | Status | Objective | From | Form | Points |
|---|---|---|---|---|---|
| 1 | always | Update a Gaussian model by hand; separate parameter uncertainty from predictive uncertainty; say what the posterior does not show when the model is wrong | 1.9 | computation and two sentences | 8 |
| 2 | one of three | *1.10* Shrink a group estimate and state its uncertainty; compare models by evidence or leave-one-out. *1.11* Score a forecast; tell calibration from sharpness. *1.12* Turn a posterior and a loss into an action; value a measurement | 1.10, 1.11 or 1.12 | computation and one reason | 8 |
| 3 | one of two | *1.13* Error of a Monte Carlo or chain estimate; why an algorithm leaves its target invariant; what diagnostics cannot see. *1.14* Variance error of mean-field; the Laplace approximation and its coordinates; the forms of the ELBO | 1.13 or 1.14 | computation and a derivation of at most three lines | 7 |
| 4 | always | Uncertainty of a plot mean with independent, structured and common errors; the floor; what one map cannot show | 2.2 | computation and one comparison | 8 |
| 5 | one of four | *2.1* GP mean and variance from one or two data. *2.3* Decompose a variance; read first-order and total indices. *2.5* One cycle of a Kalman filter; what smoothing adds. *2.7* Tempered posterior; what a learning rate can and cannot repair | 2.1, 2.3, 2.5 or 2.7 | computation and one interpretation | 7 |
| 6 | always | Derive the retrieval error decomposition; evaluate its three terms; decide what to improve when the simulator's parameter is uncertain and the data cannot show it | 2.4, 2.6 | derivation of at most six lines, computation, one design judgement | 12 |

Every paper therefore contains the derivation of Question 6(a) or an equal one from 2.4 or 2.6, and at least one judgement that no formula settles alone ("which would you improve first, and why").

**Rotation.** The sample is paper 1. The table gives each of the nine weeks at least one turn in four papers.

| Paper | Question 2 | Question 3 | Question 5 |
|---|---|---|---|
| 1 (sample) | 1.12 | 1.13 | 2.3 |
| 2 | 1.11 | 1.14 | 2.5 |
| 3 | 1.10 | 1.13 | 2.1 |
| 4 | your weakest of the three | 1.14 | 2.7 |

After a failed paper, a week on which you scored below half takes its group's place in the next paper, before the rotation continues.

**Generating a paper.** Give the oral-examiner prompt of `tutor/PROMPTS.md` this specification, `sample_gate.md` as a model, the number of the paper, and the instruction: *"Write one new paper to this specification, with a different scene (change $E_\text{out}$, $d$, $r$ and $F$), different variances, costs and plot sizes. State every assumption a question needs, including which variances are known. Do not show the solutions until I have committed my attempt. Then mark it against the rubric's categories."* Check the examiner's arithmetic on any item where you disagree: recompute it, as `tests/test_solutions.py` does for the sample paper.

**Pass.** 40 of 50, and no question below half its points.

## 3. The oral gate

Twenty minutes with the oral-examiner prompt and the numbers of this section (five questions, which replaces the six to eight of the prompt). Question 25 is always asked. The other four come from the pool below, each from a **different week that your written paper did not examine**. One exception: if you lost more than a quarter of the points on one of the four weeks that are in every paper (1.9, 2.2, 2.4, 2.6), the pool question of that week replaces one of the four. The examiner asks one follow-up on each answer, and marks against `solutions/rubric.md`. Speak or type without notes; commit the transcript as `oral_<date>.md`. At least two weeks then remain that neither part has touched: write their numbers into `log/README.md` and do one problem from each, closed-book, before the week ends.

**Pool.** The week is given in brackets.

1. [1.9] A 95 % credible interval for the gain of your camera: what has probability 95 %, and why can its coverage for this one camera be lower?
2. [1.9] More data make the posterior narrower. When does it become narrower around the wrong value, and what shows it?
3. [1.10] Eight calibration sessions scatter by 0.2 %. Why should the estimate for one session use the other seven, and when should it not?
4. [1.10] Evidence and leave-one-out prefer different models. What question does each answer?
5. [1.11] What makes a scoring rule proper, and what does a forecaster do under an improper one?
6. [1.11] A forecast is calibrated and useless. Give an example, and say which score sees it.
7. [1.12] The same posterior leads two users to report different numbers. Neither is wrong. Explain.
8. [1.12] When is a measurement worth nothing, however precise it is?
9. [1.13] The error of plain Monte Carlo does not contain the dimension. Why does importance sampling still fail in high dimension?
10. [1.13] Which two properties of the leapfrog integrator does Hamiltonian Monte Carlo need, and what would be missing without each?
11. [1.13] Four chains agree and $\hat R = 1.00$. What has not been shown?
12. [1.14] Why does mean-field inference give variances that are too small for a correlated normal posterior, and why can a derived quantity still come out too wide?
13. [1.14] The Laplace approximation of a standard deviation changes when you work in its logarithm. Why, and which would you use?
14. [2.1] The posterior variance of a GP does not contain the measured values. Where is that useful, and where is it dangerous?
15. [2.1] Kriging, GP regression and Kalman smoothing can give the same numbers. Under which conditions?
16. [2.2] A plot has 10 000 pixels. Why is its mean not a hundred times more certain than a pixel?
17. [2.2] Which error can the variogram of a mosaic not show, and where do you get it from instead?
18. [2.3] An input has first-order index zero and a large total index. What does it do, and may you fix it?
19. [2.4] Name the three terms of the retrieval error. Which one averages down, which is a bias for a single scene, and which is missing from the posterior covariance?
20. [2.5] The drift rate is never observed. How does the Kalman filter learn it?
21. [2.5] Why does a very precise observation ruin a particle filter?
22. [2.6] Simulation-based calibration is passed perfectly. What do you know about your results on real flights?
23. [2.7] A posterior is too narrow because the noise was understated. Which learning rate repairs it, and what does the repaired interval cover?
24. [2.7] What does a PAC-Bayes bound guarantee that a posterior does not, and what does it assume about the data?
25. For a plot mean from your own two-camera instrument: which error terms does your posterior contain, which does it leave out, and which of the missing ones do you believe to be largest? Say which belief you trust least and what measurement would replace it.

Question 25 is always asked.

**Pass.** 16 of 20 points.

## 4. Below the mark

Never skip a gate. Below the pass mark on either part, repair the weeks you missed:

| Weak objective | Repair |
|---|---|
| 1.9 | Derive Result 2 closed-book; problems P2, P3, P5, P6; lab A2 and A3 |
| 1.10 | Derive Result 1; P1 and P5; lab A1 and A2 |
| 1.11 | P3 to P5; lab A3 and A4 |
| 1.12 | Derive Result 2; P1, P3, P5; lab A2 and A4 |
| 1.13 | Derive Result 3; P1, P2, P5; lab A1 and A3 |
| 1.14 | Derive the mean-field variance of a normal target; P3 and P4; lab A1 and A2 |
| 2.1 | Derive Result 2; P1 and P4; lab A2 |
| 2.2 | Derive Result 1; P1, P2, P4; lab A2 and A3 |
| 2.3 | Derive Result 3; P1 and P5; lab A1 |
| 2.4 | Derive Result 3; P1, P2, P5; lab A3 |
| 2.5 | Derive Result 1; P1 and P2; lab A1 and A2 |
| 2.6 | Derive Result 1; P3, P4, P6; lab A4 and B4 |
| 2.7 | Derive Results 2 and 3; P1 and P3; lab A2 and A3 |

Then take a fresh paper. If more than three weeks are weak, start with the four that are always examined. Shift the calendar by the days this takes; do not stack the repair onto Week 2.8.

## 5. After the gate

- Update `log/progress.yaml` with both scores.
- Write five lines in `log/README.md`: what took longer than planned in Parts C to F, which two weeks the gate did not examine, and what you will do differently in Part G.
- If the diagnostic for Part G is 8 of 10 or better, Week 2.8 may be done in sprint mode (problems first, notes only where a problem fails).
