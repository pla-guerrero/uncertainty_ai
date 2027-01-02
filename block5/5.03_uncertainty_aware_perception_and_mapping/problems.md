# Problems — Week 5.3

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=5.3`. The budget is 1 h: the derivation of Result 1 from a blank page (20 min), then the **core problems P1, P2 and P4** (40 min). P3, P5, P6 and Section C are optional.

---

## Section A — this week

### P1. The update (completion) — core

A detector labels a cell "occupied" with probability 0.8 if it is and 0.1 if it is not. The prior is 0.2. Six readings: four "occupied", two "free".

(a) Complete: each "occupied" adds $\ln(\underline{\quad}/\underline{\quad}) = \underline{\quad}$, each "free" adds $\ln(\underline{\quad}/\underline{\quad}) = \underline{\quad}$.
(b) Complete: $\ell_0 = \underline{\quad}$, $\ell_6 = \underline{\quad}$, probability $\underline{\quad}$.
(c) A network gives the inverse model instead: after one "occupied" it outputs $p(m \mid z) = 0.667$, trained with the prior 0.2. A colleague adds $\operatorname{logit}0.667$ per reading and forgets to subtract $\ell_0$. What does he add for an "occupied", and what does he conclude from *one* such reading if he starts at $\ell_0$?

### P2. Which independence? (goal and hint) — core

Two cells with independent prior probability 0.5. A sensor returns, without error, whether at least one of the two is occupied. It has returned "yes" $n$ times.

(a) Give the exact posterior of the pair, the marginal of each cell, and show that they do not depend on $n$.
(b) Show that the grid update gives $2^n/(1 + 2^n)$ for each cell. Evaluate it at $n = 5$.
(c) Show directly that O2 fails: compare $p(z_2 = \text{yes} \mid m_1 = 0)$ with $p(z_2 = \text{yes} \mid m_1 = 0, z_1 = \text{yes})$.
(d) A planner multiplies the exact marginals to get the probability that both cells are free. What does it get, and what is right?

*Hint.* List the four maps. In (c), given $m_1 = 0$ the reading is the state of the second cell.

### P3. One pass (bare) — optional

Six readings of one pass follow the model of section 5 with $p_1 = 0.7$, $p_0 = 0.3$.

(a) For $c = 0.5$, compute the probability of an occupied cell after six readings "occupied", prior 0.5.
(b) For $c = 0.8$ and a very long pass, which long-run frequencies of "occupied" are possible, and what follows for the claim "one pass can never settle a cell"?

### P4. What one image does not say (bare) — core

A pixel shows one Gaussian with opacity $o = 0.6$ and brightness $b = 0.5$ over black: $R = ob$. $\sigma = 0.03$, prior standard deviation 0.5 on each parameter.

(a) Compute $J$, $H$, and the standard deviation of the rendered value for the same pixel, with $H$ and with its diagonal.
(b) The same for a view from behind, with a wall of brightness 1 as background.
(c) Compute the information gain of a second image from the same side and of a first image from behind, with $H$ ($\tfrac12\ln(1 + J_\ast H^{-1}J_\ast^\top/\sigma^2)$) and with the diagonal trace criterion ($\tfrac12\sum_iJ_{\ast i}^2/(\sigma^2H_{ii})$). Which view does each prefer?

### P5. A sparsification curve by hand (bare) — optional

Four pixels have absolute errors $4, 3, 2, 1$ and predicted standard deviations $2, 4, 1, 3$.

(a) Compute the sparsification curve, the oracle curve and the AUSE (convention of section 8).
(b) All standard deviations are multiplied by 0.01. What changes in (a), and what in the coverage of $\pm 1.96\,u$ intervals?
(c) Show that the oracle curve of standard normal errors is $(1 - e^{-t^2/2})/(2\Phi(t) - 1)$ at the kept fraction $2\Phi(t) - 1$.

### P6. The edge of a crown (bare) — optional

A pixel sees the crown top at 28 m with probability 0.3 and the ground at 30 m with probability 0.7.

(a) Which mean and standard deviation maximise the expected Gaussian log-likelihood?
(b) Which point prediction minimises the expected absolute error?
(c) Each of the two predictions is entered in an occupancy grid as a point. Describe the error each makes.

---

## Section C — cumulative (unlabelled), optional

### C1.

The average of six readings with pairwise correlation 0.64 and equal variance is worth how many independent readings? Compare with the table of section 5.

### C2.

A method covers 50 %, 62 %, 70 % and 66 % of the pixels in four scenes. Give a 95 % interval for its coverage in a new scene of the same kind, and explain why the number of pixels does not enter.

### C3.

Depths with $u(Z) > 0.3$ m are to be discarded before a canopy height is computed. Two methods have the same AUSE. Which further property decides whether the rule does what it says, and how do you test it?
