# Problems — Week 2.9

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.9`. Budget 1.5 h including the derivation.

**Core (fits the budget): P1, P2 and P6.** P2 is the derivation of the week. P3, P4, P5 and C1–C3 are optional; take them in later reviews.

Notation as in the notes: set $S = g \cap \{f \in I_v\}$, share $\mu_S$, mean residual $\Delta_S = \mathbb E[Y - f \mid S]$, potential $\Phi(f) = \mathbb E(Y - f)^2$.

---

## Section A — this week

### P1. Two rounds by hand (completion, core)

One forecast $f_0 = 0.50$ for four cells. Groups: beet, wheat, nadir, oblique. Level sets: each distinct forecast value.

| Cell | share | $p^\ast$ |
|---|---|---|
| beet, nadir | 0.4 | 0.40 |
| beet, oblique | 0.2 | 0.60 |
| wheat, nadir | 0.3 | 0.50 |
| wheat, oblique | 0.1 | 0.70 |

(a) Complete: the mean outcome is $\underline{\quad}$, so $f_0$ is $\underline{\quad}$. The excess potential $\mathbb E(f_0 - p^\ast)^2$ is $\underline{\quad}$.
(b) Complete: the residuals $\Delta$ of beet, wheat, nadir, oblique are $\underline{\quad}, \underline{\quad}, \underline{\quad}, \underline{\quad}$ and the gains $\mu\Delta^2$ are $\underline{\quad}, \underline{\quad}, \underline{\quad}, \underline{\quad}$.
(c) Complete: the first update is on $\underline{\quad}$; afterwards the excess is $\underline{\quad}$. Recompute the gains of the sets at level 0.50: beet $\underline{\quad}$, wheat $\underline{\quad}$, nadir $\underline{\quad}$. The second update is on $\underline{\quad}$; afterwards the excess is $\underline{\quad}$.
(d) Complete: with $\varepsilon = 0.001$ the number of rounds is at most $\underline{\quad}$. How many are made?

### P2. Convergence (goal and hint, core)

The algorithm: while some set $S$ has $\mu_S\Delta_S^2 \ge \varepsilon$, add $\Delta_S$ to $f$ on $S$ and clip to $[0, 1]$. Outcomes lie in $[0, 1]$; $\mu_S$ and $\Delta_S$ are exact.

(a) Show that each round lowers $\Phi$ by at least $\varepsilon$, clipping included.
(b) Show that the number of rounds is at most $\mathbb E(f_0 - p^\ast)^2/\varepsilon$, and at most $1/(4\varepsilon)$ if $f_0$ is calibrated.
(c) Show that at the end $\sum_v P(f \in I_v \mid g)\,\lvert\Delta_{g,v}\rvert \le \sqrt{m\varepsilon/\mu_g}$ for every group.
(d) State what the proof guarantees if $\mu_S$ and $\Delta_S$ are computed from a calibration sample.

*Hint.* Write the change of $\Phi$ for a shift $c$ on $S$ and complete the square. For (b), split $Y - f$ at $p^\ast$.

### P3. How many plots a group needs (bare)

(a) A set fixed in advance holds $n_S$ cases with residual variance $s^2$. It is shifted by its sample mean residual. Show that the expected fall of the population potential is $\mu_S(\Delta_S^2 - s^2/n_S)$.
(b) Take $\Delta_S = 0.10$, $s^2 = 0.17$. From how many cases on is the update worth making? From how many on is the error expected to reach three standard errors?
(c) The group is 1 % of the survey and its cases spread evenly over four regions of $f$. How many calibration plots does the whole survey need in each case of (b)?
(d) Why is the answer to (b) optimistic for the sets the algorithm selects?

### P4. A binned test (bare)

600 test plots in three bins of 200; all forecasts in a bin are equal: 0.10, 0.30, 0.70. Observed frequencies: 0.14, 0.27, 0.76. Critical values at 5 %: $\chi^2_1$: 3.84; $\chi^2_3$: 7.81.

(a) Compute $Q$ with three bins and decide.
(b) Compute $Q$ with a single bin and decide. Why do the two disagree?
(c) The same gaps are found with twice as many plots. What is $Q$ with three bins?
(d) You test 174 sets separately and look at the largest $\lvert Z\rvert$. If the sets were independent, what would its 95 % point be?

### P5. CORP by hand (bare)

Six plots, sorted by forecast: $p = 0.1, 0.2, 0.3, 0.5, 0.6, 0.9$; $y = 0, 1, 0, 0, 1, 1$.

(a) Compute the isotonic fit, and MCB, DSC and UNC for the Brier score. Check the identity.
(b) Show that $\mathrm{MCB} \ge 0$ and $\mathrm{DSC} \ge 0$ for the Brier score on any sample.
(c) The MCB of (a) is large. Is the forecaster miscalibrated?

### P6. A decision and its region (bare, core)

Accepting a plot costs 20 minutes if its fluorescence is low ($Y = 1$); reflying costs 5. Refly if $f \ge 0.25$. In the shade, 70 % of the plots have $f < 0.25$, with mean forecast 0.10 and frequency of low plots 0.35; the other 30 % have mean forecast 0.45 and frequency 0.70.

(a) Compute the announced and the realised mean cost in the shade, and compare with reflying every shaded plot.
(b) Show that the announced cost is the realised cost if $\mathbb E[(Y - f)\mathbb 1\{f < 0.25\}] = 0$. Why does the error of the other region not matter here?
(c) The forecasts below 0.25 are all raised by the mean residual of their region. What happens to the decisions, and to the mean cost? What must the algorithm do next?
(d) Prove that if the condition holds in both regions, no one who sees only the recommended action can lower the mean cost by acting differently.

---

## Section C — cumulative (unlabelled, optional)

### C1.

Thirty-seven groups are each tested for calibration at the 5 % level, and three reject. How many rejections are expected if all groups are calibrated? Which level per group keeps the probability of any false rejection at 5 %, and why does overlap of the groups not invalidate it?

### C2.

Group errors scatter around zero with standard deviation $\tau = 0.10$. In a group with $n_S = 17$ calibration plots and residual variance 0.17 the observed mean residual is $\hat\Delta$. By which fraction of $\hat\Delta$ should the forecasts be shifted under quadratic loss? Show that the expected gain of this shrunken update, averaged over groups, is never negative.

### C3.

At oblique view the band depth used is too large by 0.1 %. In the default scene (reflectance 0.40), by how much does the retrieved $F$ move? For the population of this week's lab (spread of $F$ 0.35, noise 0.25) a plot sits exactly where $P(F < 1.2 \mid \hat F) = 0.5$. By how much does its probability of low fluorescence move?
