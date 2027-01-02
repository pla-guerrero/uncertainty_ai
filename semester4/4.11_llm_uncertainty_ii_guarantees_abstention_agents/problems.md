# Problems — Week 4.11

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.11`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2(a)–(b); add P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. Filtering one answer (completion) — core

$n = 29$ calibration answers, $\alpha = 0.10$. The largest scores $S_i$ are $3.1, 2.4, 1.9, 1.2, \dots$

(a) Complete: $k = \lceil \underline{\quad} \times \underline{\quad} \rceil = \underline{\quad}$, so $\hat\lambda$ is the $\underline{\quad}$-largest score, $\underline{\quad}$.
(b) Complete: a new answer has claims with confidences $5.0, 2.2, 1.9, -0.3$. Kept: $\underline{\quad}$.
(c) 12 % of the filtered answers are empty. Give the best bound on the error rate among the others that follows from the guarantee.
(d) How many calibration answers are needed before anything can be kept at $\alpha = 0.02$?

### P2. Conformal factuality (goal and hint) — core

(a) Define the nested sets $C_\lambda$, state the assumptions, and derive $P(\text{no kept claim is annotated false}) \ge 1 - \alpha$ for $\hat\lambda = S_{(k)}$.
(b) Mark in your derivation the place where each of these enters: nestedness, exchangeability, the fixed verifier, the annotation rule. Write one sentence on what follows for (i) the truth, (ii) this prompt, (iii) prompts of next year.
(c) Obtain the same rule from conformal risk control, and check its conditions C2 to C5.
(d) Show by a two-claim example that the loss "false claims kept / claims kept" is not monotone.

*Hint.* For which $\lambda$ is a claim annotated false still kept? Turn the event into an inequality between one number per prompt and $\hat\lambda$.

### P3. The annotator (bare)

(a) Show that the error against the truth is at most $\alpha/(1 - \eta)$, and state what $\eta$ has to be conditional on.
(b) Annotators overlook at most 25 % of false claims in this sense. Which error against the truth is guaranteed at $\alpha = 0.05$, and which $\alpha$ guarantees 0.05?
(c) The annotators also mark some true claims as false. What does this do to the bound, and what to the answers?
(d) Annotators see the verifier's confidence next to each claim. Which assumption is in danger?

### P4. Twenty steps (bare)

(a) Each of 20 steps is wrong with probability 0.02. Give the success rate under independence, and its range without any assumption on dependence. Construct both ends of the range.
(b) 80 % of the tasks have a step error of 0.005 and 20 % of 0.08, steps independent given the task. Check that the average step error is 0.02 and compute the success rate.
(c) Compute the hazard of step 20 in (b), and explain why it is lower than 0.02.
(d) A benchmark reports 2 % error per step. Under which condition is $0.98^{20}$ a lower bound?

### P5. Calibrating trajectories (bare)

A monitor stops a run at the first $v_t \le \lambda$.

(a) Compute $S$ for: A, $v = (3.0, 1.2, 2.5, 0.4)$, step 3 wrong; B, $v = (0.7, 2.0, 1.5)$, step 1 wrong; C, $v = (1.0, 2.0)$, none wrong; D, $v = (2.0, 2.8, -1.0, 3.0)$, steps 2 and 4 wrong. In which runs does harm occur at $\lambda = 1.0$?
(b) $T = 25$, $\alpha = 0.05$. How many calibration trajectories does the trajectory rule need before anything can run, and how many the step-wise rule?
(c) At one step, the action is wrong with probability $0.1$; the monitor accepts a right action with probability 0.9 and a wrong one with 0.3. Compute the probability that a wrong action is executed if a flagged step stops the run, and if it is redone until accepted.
(d) Which assumption of the trajectory guarantee does (c) illustrate?

### P6. Checks and reasons (bare)

(a) A check of a false claim passes with probability at most $\pi_0 = 0.3$ given the earlier checks. Show that the product of the factors $7/3$ (pass) and $3/7$ (fail) exceeds 20 at any time with probability at most 0.05. Is the claim accepted after 7 passes and 2 fails? After 6 and 3?
(b) In truth the pass probability of a false claim is drawn once from $\mathrm{Beta}(0.6, 1.4)$. Compute the probability that the sixth check passes if the first five did. Which assumption fails?
(c) With a hint in the prompt 30 % of the answers switch to the hinted one; without it 6 % of them would have switched by chance. 12 of 60 switchers mention the hint. Estimate the reveal rate among answers changed by the hint, and name the two assumptions.

---

## Section C — cumulative (unlabelled)

### C1.

A filter was calibrated at $\alpha = 0.10$ on 500 independent answers. In an audit, 30 of 200 new answers contain a false claim. Is this evidence of a shift? Compute the standard deviation that the audit rate should have, and say what a binomial test with $p = 0.10$ overlooks.

### C2.

The logit that a stochastic verifier gives to a claim has a claim-specific bias with standard deviation 0.8, and every check adds independent noise with standard deviation 1.2. Give the standard deviation of the mean of nine checks, its limit, and what a user would state who takes the checks as independent evidence.

### C3.

A wrong answer costs 1 and no answer costs 0.2. What is the optimal rule? Why does neither a joint guarantee at 0.10 nor a selective guarantee at 0.10 implement it?
