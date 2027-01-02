# Problems — Week 4.14

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.14`.

**Core (1 h, the time in the README): P1, and P2 (a) and (c), which is the closed-book derivation.** Everything else is optional and worth doing when the cards bring the week back.

All costs are invented. Unless told otherwise $c_\text{FN} = 100$, $c_\text{FP} = 30$, $c_D = 8$ and the second decision is perfect.

---

## Section A — this week

### P1. Another user (completion) — core

A second user has $c_\text{FN} = 60$, $c_\text{FP} = 40$, $c_D = 10$.

(a) Complete: without deferral he irrigates if $\eta > \underline{\quad}/\underline{\quad} = \underline{\quad}$.
(b) Complete: with a perfect second decision he defers for $\underline{\quad} \le \eta \le \underline{\quad}$, and would pay at most $c_D = \underline{\quad}$.
(c) Complete: with $\alpha = \beta = 0.05$ the interval is $\big(10 + \underline{\quad}\big)/\big(57 + \underline{\quad}\big) = \underline{\quad}$ to $1 - \underline{\quad}/\underline{\quad} = \underline{\quad}$.
(d) A plot has $\eta = 0.70$. What do the user of (b), the user of (c) and the user with the week's costs do?

### P2. The optimal abstention threshold (goal and hint) — core: (a), (c)

(a) State the assumptions and show that the case-by-case minimum of expected cost is optimal. Derive the deferral interval for $\alpha$, $\beta$, $c_D$, $c_\text{FN}$, $c_\text{FP}$, and the condition for its existence when $\alpha = \beta = 0$.
(b) Specialise to $K$ classes with unit cost of an error and price $c$ of abstaining. From which $c$ on does nobody abstain?
(c) Regression: squared error with factor $k$, deferral at price $c_D$ buys a second measurement with noise $s$. Derive the largest $\sigma^2$ at which the value is reported at once. Check the limits $s \to 0$ and $s \to \infty$.

*Hint.* Three lines over $\eta$. For (c), the variance after the second measurement does not depend on its outcome.

### P3. Regret (bare)

(a) A plot is stated at $p = 0.05$; among such plots 20 % are stressed. Compute the regret, the bound $(c_\text{FN} + c_\text{FP})\lvert p - \eta\rvert$, and the sharper bound that uses the slopes of the two actions involved.
(b) The same with $p = 0.85$, $\eta = 0.95$.
(c) For the plots of (a) and no deferral, give the regret averaged over users with $c_\text{FP} = t$, $c_\text{FN} = 1 - t$, $t$ uniform.
(d) A map states $p = 0.3$ for every plot, and 30 % of the plots are stressed. What is its regret, what does a plot cost its user, and what would a plot cost with a map that is always certain and right? What does this say about calibration?

### P4. Fly again? (bare)

$m = 1.2$, $F_0 = 1.1$, $\sigma_r = 0.20$, $\sigma_c = 0.10$. Leaving the plot costs $100\,(F_0 - F)$ more than irrigating.

(a) Derive $\text{EVSI} = b\,\tilde\sigma\,\Psi(\lvert m - F_0\rvert/\tilde\sigma)$.
(b) Evaluate it for one repeat flight, for the belief that all errors are redrawn, and for infinitely many repeats.
(c) A repeat costs 3. Is one repeat worth it? Is there any number of repeats for which the *total* price of 3 each is covered beyond that?
(d) In the notes' example $(\sigma_r, \sigma_c) = (0.12, 0.24)$ belief and truth differ by a factor of eight. Why is the difference small here?

### P5. One decision for the field (bare)

The mean of $F$ over the 80 plots of the lab is 1.35 in some flight, with $u = 0.25$ from the full covariance. The user computes $0.27/\sqrt{80}$ from the map of $u(F)$.

(a) Compute the probability that the field mean is below 1.1, as it is and as he believes it.
(b) The costs 100, 30, 8 now refer to the field as a whole. What is the right action, what does he do, and what does the difference cost in expectation?
(c) Which attribute of the datasheet would have told him?

### P6. Testing the map on people (bare)

You want to know whether showing $P(F < F_0)$ helps users more than showing $\hat F$ alone.

(a) Choose the outcome measure, the unit of analysis, the assignment and the comparison with the optimal rule. Why is "which map do you prefer" not the outcome?
(b) Each participant decides 60 plots. How many participants per format are needed to detect a difference of half a standard deviation (between participants) in mean expected cost, two-sided 5 %, power 80 %, by the normal approximation? Why not divide by 60?
(c) For each statement say whether the sources of sections 6 and 7 support it: (i) "numeric ranges destroy trust"; (ii) "the AI Act obliges us to publish an uncertainty map from August 2026"; (iii) "our map conforms to ISO/IEC TS 25223".

---

## Section C — cumulative (unlabelled)

### C1.

Each band has an independent calibration error of 0.15 %, common to the whole map. Compute its contribution to $u(F)$ for the default scene. To what percentage would it have to fall for the contribution to equal 0.12, the part that a repeat flight redraws?

### C2.

A user cannot name costs but says: "on average over fields, at most 10 % of the stressed plots may be missed". You have 30 reference fields. Which threshold on $\eta$ do you deliver, what may the average miss rate on the 30 fields be at most, and what is promised? Under which reading has the user named a cost after all?

### C3.

A policy makes an error that costs 30 on each of 100 plots with probability 0.1. Compare independent errors with errors that occur on all plots together: mean, standard deviation and $\mathrm{CVaR}_{0.9}$ of the total (use the normal approximation for the independent case).
