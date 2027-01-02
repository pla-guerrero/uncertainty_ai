# Gate after Parts K and L — brief

One week, 10 h. Nothing new is taught. The week closes what is open, tests what should now be automatic, and decides whether the robotics capstone starts next week or after a repair. Parts K and L are thirteen weeks: 4.10 to 4.14 (K, foundation models, evaluation, standards) and 5.1 to 5.8 (L, estimate, map, plan, act). It is the last gate of the course.

Part K ended before the capstone of Semester 4, so its weeks are the older ones. Plan the re-derivations of step 3 accordingly.

## 1. Order of the week

| Step | What | Hours |
|---|---|---|
| 1 | Close any week whose "Done when" list is not ticked | as needed |
| 2 | Drills: the ten entries of `log/errors.md` with the highest cost, each redone closed-book | 3 |
| 3 | Re-derivations that are due on the ladder (`make due`) | 2 |
| 4 | Written gate, 60 minutes, closed-book | 1 + 1 marking |
| 5 | Oral gate, 20 minutes, transcript committed | 0.5 + 0.5 review |
| 6 | Concept inventory again; Brier score of your stated confidences | 1 |
| 7 | Diagnostic for the robotics capstone (`diagnostic_capstone.md`), 20 minutes | 0.5 |

## 2. The written gate

Take a **fresh** paper each time. `sample_gate.md` is one complete paper with solutions; use it as the first attempt or as the model for generating others.

**Rules.** Closed-book; a calculator or a Python prompt for arithmetic and for values of $\phi$, $\Phi$ and its inverse only; no notes, no course files. Write into `gate_attempt.md`, commit, then open `solutions/`.

**How a paper samples the objectives.** An hour cannot examine thirteen weeks. Three weeks are the fixed core, in every paper, because a map delivered from your own flights rests on them: 5.1 (where a pixel is, and whether the stated covariance is true), 4.13 (of what a comparison is a repetition) and 4.14 (what somebody does with the result). The other ten are in four groups, and a paper takes one week from each group. A paper therefore examines seven of the thirteen weeks. The oral takes questions from the six that are left (section 3).

**Specification.** Every paper has six questions and 50 points:

| # | Status | Objective | From | Form | Points |
|---|---|---|---|---|---|
| 1 | always | Derive the covariance of two compounded poses; carry a pose error to the ground; say what NEES and NIS can see | 5.1 | derivation of at most six lines, computation, one interpretation | 8 |
| 2 | one of three | *4.10* Entropy of meanings and the bias of its estimate; what no score of the model sees; the metric as part of the experiment. *4.11* The conformal filter and its unit; errors along a trajectory; imperfect annotators. *4.12* The last layer as a distance; what freezing leaves out; coverage in a new region | 4.10, 4.11 or 4.12 | derivation of at most six lines, computation, one corrected claim | 8 |
| 3 | one of two | *5.2* The Schur complement; fixed against marginalised; gauge and common errors; base and height. *5.3* The log-odds update and its independence; the variance of a rendered view and its diagonal approximation; what sparsification does not test | 5.2 or 5.3 | derivation of at most five lines, computation, one limit of the method | 7 |
| 4 | always | Derive the variance of a clustered paired difference; interval and size of a comparison; apply the unit of repetition to a consistency test | 4.13, with 5.1 | derivation of at most four lines, computation, one interpretation | 8 |
| 5 | one of three | *5.6* The two tightenings; barrier and filter; the unit of a conformal margin and the closed loop. *5.7* The contraction; persistent and redrawn model errors; pessimism and optimism. *5.8* The quadratic bound and recoverability; two modes; an alarm calibrated on episodes | 5.6, 5.7 or 5.8 | derivation of at most five lines, computation, one interpretation | 7 |
| 6 | always | Derive the range in which deferring is best; evaluate it; connect it with planning in the partner week; decide which measurement to buy | 4.14, with one of 5.4 or 5.5 | derivation of at most six lines, computation, one design judgement | 12 |

The partner of Question 6 supplies parts of (b) and (c): *5.5* the actions as alpha-vectors, the gross value of a look and the blindness of QMDP; *5.4* whether the plan needs the data, the labelling error after a look, and greedy selection with and without a travel budget.

Questions 4 and 6 are interleaved: each needs results of two weeks. Every paper contains the derivations of Questions 1(a), 4(a) and 6(a), and at least one judgement that no formula settles alone ("which measurement would you buy, for whom, and what is missing from the calculation").

**Rotation.** The sample is paper 1. The table gives each of the ten weeks at least one turn in four papers.

| Paper | Question 2 | Question 3 | Question 5 | Partner in Question 6 |
|---|---|---|---|---|
| 1 (sample) | 4.11 | 5.2 | 5.6 | 5.5 |
| 2 | 4.12 | 5.3 | 5.8 | 5.4 |
| 3 | 4.10 | your weaker of the two | 5.7 | your weaker of the two |
| 4 | your weakest of the three | the other one | your weakest of the three | the other one |

After a failed paper, a week on which you scored below half takes its group's place in the next paper, before the rotation continues.

**Generating a paper.** Give the oral-examiner prompt of `tutor/PROMPTS.md` this specification, `sample_gate.md` as a model, the number of the paper, and the instruction: *"Write one new paper to this specification, with different vehicles, costs, clusters and error budgets. State every assumption a question needs, including the pose convention, what is independent of what, which errors are shared between plots, frames or flights, and what was fixed before the data were seen. Mark every cost as invented. Do not show the solutions until I have committed my attempt. Then mark it against the rubric's categories."* Check the examiner's arithmetic on any item where you disagree: recompute it, as `tests/test_solutions.py` does for the sample paper.

**Pass.** 40 of 50, and no question below half its points.

## 3. The oral gate

Twenty minutes with the oral-examiner prompt and the numbers of this section (five questions, which replaces the six to eight of the prompt). Question 27 is always asked. The other four come from the pool below, each from a **different week that your written paper did not examine**. One exception: if you lost more than a quarter of the points on a core question of the paper (Questions 1, 4 or 6), a pool question of its core week (5.1, 4.13 or 4.14) replaces one of the four. The examiner asks one follow-up on each answer and marks against `solutions/rubric.md`. Speak or type without notes; commit the transcript as `oral_<date>.md`. At least two weeks then remain that neither part has touched: write their numbers into `log/README.md` and do the derivation problem of each closed-book before the capstone begins.

**Pool.** The week is given in brackets.

1. [4.10] Ten sampled answers all say the same thing. What do you know about the model, and what about the statement?
2. [4.10] Two papers rank the same confidence scores in opposite orders. How can the way in which answers are marked as correct do this?
3. [4.11] A filter keeps 90 % of answers free of false claims. Of what is this a rate, and why does a useless verifier satisfy it too?
4. [4.11] An agent redoes every step that its monitor flags. What happens to a threshold that was calibrated on trajectories without intervention?
5. [4.12] A colleague checks the last-layer uncertainty of a frozen encoder with a Mahalanobis distance in the same embedding and is reassured. What has he checked?
6. [4.12] A head on a frozen encoder covers 90 % at home. How can it have lost the quantity you want to map, and how would you find out without labels from elsewhere?
7. [4.13] One group repeats a comparison with 20 seeds, another with 20 training sets. Whose error bar is smaller, and whose statement is about more?
8. [4.13] Five flights, cluster-robust standard errors, and a factor of 1.96. What is still wrong, and what would you report?
9. [4.14] "We withhold the plots between 0.4 and 0.6, because those are uncertain." What has been assumed about costs, and about the second decision?
10. [4.14] A probability map is miscalibrated. When does this cost a user nothing, and what does a perfectly calibrated map not promise?
11. [5.1] Two programs report different covariances for the same pose, and both are right. Name the choices that explain it.
12. [5.1] A filter has one mean. Describe a flight on which it is confidently on the wrong side, and what a particle filter buys and costs there.
13. [5.2] An adjustment without control returns no covariance. Why, and what exactly have you decided when you hold the first image fixed?
14. [5.2] The residuals are a third of a pixel. Which errors of the block can be large all the same?
15. [5.3] A cell is read six times in one pass of the sensor and the map is sure of it. Which assumption has been used, and how do you repair the update?
16. [5.3] A rendered depth map has a low AUSE. For which use is this enough, and for which is it not?
17. [5.4] Your planner minimises the posterior variance and replans after every image. What does the replanning gain, and which change of the problem would give it a purpose?
18. [5.4] "Greedy is within 63 % of the best." For which set functions and which budgets, and which step of the proof does a flight path break?
19. [5.5] One look cannot change the decision. Is looking pointless? Explain with the value function over beliefs.
20. [5.5] QMDP reports the highest value of all planners. Why, and how does its choice react to a better sensor?
21. [5.6] A barrier filter is proved to keep the vehicle out of a region. Name three places where the proof and the vehicle part company.
22. [5.6] Each step violates its margin with a probability of 5 %. What can be said about a flight, and what about the next flight after the margin has been changed?
23. [5.7] A network predicts the distribution of the return. Is a wide distribution a reason to explore? Say what the other uncertainty is and how you would estimate it.
24. [5.7] A policy is to be improved from a fixed log of flights. What does pessimism guarantee, relative to which policy, and where is the assumption that carries it?
25. [5.8] A cloned policy agrees with the expert in 99.9 % of held-out states and leaves the track. Explain, and say when asking the expert again helps.
26. [5.8] An alarm was calibrated on successful episodes at 10 %. What does the number promise, and what does it not say about failures or about a new field?
27. You fly your own two-camera system over a field, and somebody will irrigate, fly again or do nothing on the strength of your map. Follow one plot from the pose of the camera to that decision. Which errors are shared by all plots of the flight, which would a second flight redraw, what is the unit in which you validated the map, and which of your costs are invented? Say which number you trust least and what measurement would replace it.

Question 27 is always asked.

**Pass.** 16 of 20 points.

## 4. Below the mark

Never skip a gate. Below the pass mark on either part, repair the weeks you missed:

| Weak objective | Repair |
|---|---|
| 4.10 | Derive Results 1 and 2; problems P1, P2, P4; lab A1 and A2 |
| 4.11 | Derive Results 1 and 4; P1, P2, P4; lab A2 and B2 |
| 4.12 | Derive Results 1 and 3; P1, P2, P4; lab A2 and A6 |
| 4.13 | Derive Results 1 and 2 closed-book; P1, P2, P3; lab A1 and A2 |
| 4.14 | Derive Results 1 and 3 closed-book; P1, P2, P4; lab A1 and A3 |
| 5.1 | Derive Results 1 and 4 closed-book; P1, P2, P4; lab A2 and A3 |
| 5.2 | Derive Results 2 and 3; P1, P2, P3; lab A3 and A4 |
| 5.3 | Derive Results 1 and 3; P1, P2, P4; lab A1 and B2 |
| 5.4 | Derive Results 1 and 3; P1, P2, P3; lab A1 and A3 |
| 5.5 | Derive Results 3 and 5; P1, P2, P4; lab A1 and A2 |
| 5.6 | Derive Results 2 and 4; P2, P3, P4; lab A2 and A4 |
| 5.7 | Derive Results 1 and 2; P1, P2, P4; lab A2 and A4 |
| 5.8 | Derive Results 1 and 4; P1, P2, P4; lab A1 and B4 |

Then take a fresh paper. If more than three weeks are weak, start with the three that are always examined. Shift the calendar by the days this takes; do not stack the repair onto the capstone.

## 5. After the gate

- Update `log/progress.yaml` with both scores.
- Write five lines in `log/README.md`: what took longer than planned in Parts K and L, which weeks the gate did not examine, and what you will do differently in the capstone.
- If the diagnostic for the capstone is 8 of 10 or better, start the capstone with its brief. Otherwise read the pointers given with the answers first.
