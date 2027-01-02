# Gate after Parts I and J — brief

One week, 10 h. Nothing new is taught. The week closes what is open, tests what should now be automatic, and decides whether Part K starts next week or after a repair. Parts I and J are fourteen weeks: 3.10 to 3.14 (I, generative and scientific machine learning) and 4.1 to 4.9 (J, explainability).

## 1. Order of the week

| Step | What | Hours |
|---|---|---|
| 1 | Close any week whose "Done when" list is not ticked | as needed |
| 2 | Drills: the ten entries of `log/errors.md` with the highest cost, each redone closed-book | 3 |
| 3 | Re-derivations that are due on the ladder (`make due`) | 2 |
| 4 | Written gate, 60 minutes, closed-book | 1 + 1 marking |
| 5 | Oral gate, 20 minutes, transcript committed | 0.5 + 0.5 review |
| 6 | Concept inventory again; Brier score of your stated confidences | 1 |
| 7 | Diagnostic for Part K (`diagnostic_part_k.md`), 20 minutes | 0.5 |

## 2. The written gate

Take a **fresh** paper each time. `sample_gate.md` is one complete paper with solutions; use it as the first attempt or as the model for generating others.

**Rules.** Closed-book; a calculator or a Python prompt for arithmetic and for values of $\Phi$ and its inverse only; no notes, no course files. Write into `gate_attempt.md`, commit, then open `solutions/`.

**How a paper samples the objectives.** An hour cannot examine fourteen weeks. Three weeks are the fixed core, in every paper, because any explanation of a result from your own instrument rests on them: 4.1 (what an attribution is a number about), 4.8 (what an effect on the retrieved fluorescence says about the plant) and 4.9 (which input an uncertainty is due to). The other eleven are in four groups, and a paper takes one week from each group. A paper therefore examines seven of the fourteen weeks. The oral takes questions from the seven that are left (section 3).

**Specification.** Every paper has six questions and 50 points:

| # | Status | Objective | From | Form | Points |
|---|---|---|---|---|---|
| 1 | always | Derive the Shapley value from the axioms; compute attributions and the indices they belong to; tell the marginal from the conditional value function | 4.1 | derivation of at most six lines, computation, one interpretation | 8 |
| 2 | one of three | *3.10* Density along a flow; the floor of a denoising or flow-matching loss; mass between modes. *3.11* Tweedie's formula; where guidance departs from Bayes' rule; scoring a small ensemble. *3.14* Predictive resampling; what a prior-fitted network returns and for which tasks | 3.10, 3.11 or 3.14 | derivation of at most five lines, computation, one check of the result | 8 |
| 3 | one of three | *4.2* Completeness; coordinates of an attribution. *4.3* Baselines; what an attribution cannot tell; the uncertainty of a ranking. *4.4* The concept derivative and its test; leakage; how a correction propagates | 4.2, 4.3 or 4.4 | computation, a proof of at most four lines, one limit of the method | 7 |
| 4 | always | Derive the adjustment formula; separate confounding from the artefact of the retrieval; keep attribution and effect apart | 4.8, with 4.1 | derivation of at most four lines, computation, one interpretation | 8 |
| 5 | one of three | *4.5* Influence and exact leave-one-out; the sandwich; where the first order fails. *4.6* Interference and superposition; presence against use; a patching effect with its uncertainty. *4.7* The L1 code and its shrinkage; what a random dictionary achieves | 4.5, 4.6 or 4.7 | derivation of at most five lines, computation, one interpretation | 7 |
| 6 | always | Derive the division of a variance by covariance; evaluate it in two coordinate systems; add a term from the partner week, for a pixel and a plot; decide what to improve | 4.9, with one of 3.12 or 3.13 | derivation of at most six lines, computation, one design judgement | 12 |

The partner of Question 6 supplies parts (c) and (d): *3.12* an emulator whose error is common to like pixels, and a simulator that lacks something; *3.13* the choice of the next measurement by its information about the target and by its effect on $u(F)$.

Questions 4 and 6 are interleaved: each needs results of two weeks. Every paper contains the derivations of Questions 1(a), 4(a) and 6(a), and at least one judgement that no formula settles alone ("which would you improve first, for whom, and what is missing from the budget").

**Rotation.** The sample is paper 1. The table gives each of the eleven weeks at least one turn in four papers.

| Paper | Question 2 | Question 3 | Question 5 | Partner in Question 6 |
|---|---|---|---|---|
| 1 (sample) | 3.11 | 4.3 | 4.5 | 3.12 |
| 2 | 3.10 | 4.2 | 4.7 | 3.13 |
| 3 | 3.14 | 4.4 | 4.6 | your weaker of the two |
| 4 | your weakest of the three | your weakest of the three | your weakest of the three | the other one |

After a failed paper, a week on which you scored below half takes its group's place in the next paper, before the rotation continues.

**Generating a paper.** Give the oral-examiner prompt of `tutor/PROMPTS.md` this specification, `sample_gate.md` as a model, the number of the paper, and the instruction: *"Write one new paper to this specification, with a different scene (change $E_\text{out}$, $d$, $r$ and $F$), different games, strata, training points and error budget. State every assumption a question needs, including the value function, the graph, what is independent of what, and which errors are shared between bands and pixels. Do not show the solutions until I have committed my attempt. Then mark it against the rubric's categories."* Check the examiner's arithmetic on any item where you disagree: recompute it, as `tests/test_solutions.py` does for the sample paper.

**Pass.** 40 of 50, and no question below half its points.

## 3. The oral gate

Twenty minutes with the oral-examiner prompt and the numbers of this section (five questions, which replaces the six to eight of the prompt). Question 25 is always asked. The other four come from the pool below, each from a **different week that your written paper did not examine**. One exception: if you lost more than a quarter of the points on a core question of the paper (Questions 1, 4 or 6), a pool question of its core week (4.1, 4.8 or 4.9) replaces one of the four. The examiner asks one follow-up on each answer and marks against `solutions/rubric.md`. Speak or type without notes; commit the transcript as `oral_<date>.md`. At least three weeks then remain that neither part has touched: write their numbers into `log/README.md` and do the derivation problem P2 of one of them closed-book before the week ends, the others in the review hours of the first weeks of Part K.

**Pool.** The week is given in brackets.

1. [3.10] A denoising loss stops falling well above zero. Why is that no sign of a bad network, and what would be?
2. [3.11] Diffusion posterior sampling changes one step of an exact identity. Which one, and why is the harm greatest when the measurement is good?
3. [3.12] An emulator is accurate to a tenth of a per cent in each band. Why may that not be enough for $F$, and why do a thousand pixels not help?
4. [3.12] A poor emulator can hide a wrong simulator. Explain how, and say what would reveal the simulator's error with only two bands.
5. [3.13] An acquisition rule that maximises information does worse than random choice. How is that possible, and which rule fits the purpose of an emulator?
6. [3.14] A network trained on synthetic tables returns an interval for your plots at once. What has it learned, and for which tasks does its coverage hold?
7. [4.1] "SHAP is the only fair explanation, because the Shapley value is unique." Correct the sentence.
8. [4.1] An input that the code never reads receives credit. Under which value function does this happen, and when is it the answer you want?
9. [4.2] An attribution to the two radiances is complete and cannot be read. Why, and what may you change without changing the prediction?
10. [4.2] Why is a map of attributions no substitute for the gradient in an uncertainty budget?
11. [4.3] What exactly does the impossibility theorem exclude? Name two ways of learning about local behaviour that it leaves open.
12. [4.3] A deletion metric ranks the methods. In what sense is the metric itself an explanation method, and what follows for the winner?
13. [4.4] Five hundred runs with new random sets make a concept highly significant. What has been tested, and which reference distribution would you use instead?
14. [4.4] A bottleneck predicts its concepts almost perfectly. How can it leak all the same, and how would you test for it?
15. [4.5] The influence function of a convex model is exact, and removing the example gives another number. Explain, and name the examples for which it matters most.
16. [4.5] TracIn, the influence function and the metagradient: which question does each answer?
17. [4.6] A probe reads a variable from a layer without error. What do you know about its use, and which experiment decides?
18. [4.6] A patching effect is reported with a small error bar from thousands of prompts on one network. Of which population is that the uncertainty?
19. [4.7] Why does an L1 autoencoder return codes that are too small however many samples it has, and how do you separate the choice of atoms from their size?
20. [4.7] A dictionary explains almost all variance of the activations. Give two reasons why it may have missed what the network uses, and the controls you would run.
21. [4.8] You have stressed plots, unstressed plots and a retrieval with a wrong band depth. Would a randomised experiment give you the effect of stress on fluorescence?
22. [4.8] Independent latent variables have been learned from canopy images. Why are they not thereby the causes, and what extra information would help?
23. [4.9] The share of one radiance in the variance of $F$ is negative. Is that a mistake, and what would you report instead?
24. [4.9] Uncertainty of an explanation, explanation of an uncertainty: show how both come from one matrix, and why an attribution can be less certain than the prediction.
25. You publish a map that says which effect dominates $u(F)$ in every cell of a flight with your own two-camera instrument. In which coordinates and for which pixel size does it hold, which effects have a share of zero only because they were left out, and what may a plant scientist not conclude from it about the cause of a low $F$? Say which of your numbers you trust least and what measurement would replace it.

Question 25 is always asked.

**Pass.** 16 of 20 points.

## 4. Below the mark

Never skip a gate. Below the pass mark on either part, repair the weeks you missed:

| Weak objective | Repair |
|---|---|
| 3.10 | Derive Results 3 and 5; problems P1, P2, P4; lab A2 and A5 |
| 3.11 | Derive Results 1 and 4; P1, P2, P3; lab A1 and A2 |
| 3.12 | Derive Results 1 and 3; P1, P2, P3; lab A2 and A5 |
| 3.13 | Derive Results 1 and 4; P1, P2, P4; lab A1 and A2 |
| 3.14 | Derive Results 1 and 3; P1, P2, P3; lab A1 and B2 |
| 4.1 | Derive Results 1 and 3 closed-book; P1, P2, P4; lab A1 and A2 |
| 4.2 | Derive Results 1 and 3; P1, P2; lab A1 and A2 |
| 4.3 | Derive Results 1 and 3; P1, P2, P6; lab A1 and A2 |
| 4.4 | Derive Results 1 and 3; P1, P2, P5; lab A2 and A6 |
| 4.5 | Derive Results 1 and 3; P1, P2, P3; lab A1 and A3 |
| 4.6 | Derive Results 1 and 2; P1, P2, P5; lab A1 and B4 |
| 4.7 | Derive Results 1 and 2; P1, P2, P6; lab A2 and A4 |
| 4.8 | Derive Result 1 closed-book; P1, P4, P6; lab A1 and A3 |
| 4.9 | Derive Results 2 and 4 closed-book; P2, P3, P4; lab A1 and A3 |

Then take a fresh paper. If more than three weeks are weak, start with the three that are always examined. Shift the calendar by the days this takes; do not stack the repair onto Week 4.10.

## 5. After the gate

- Update `log/progress.yaml` with both scores.
- Write five lines in `log/README.md`: what took longer than planned in Parts I and J, which weeks the gate did not examine, and what you will do differently in Part K.
- If the diagnostic for Part K is 8 of 10 or better, a week of Part K whose subject you already know may be done in sprint mode (problems first, notes only where a problem fails).
