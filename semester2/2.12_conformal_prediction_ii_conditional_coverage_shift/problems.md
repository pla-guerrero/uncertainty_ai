# Problems — Week 2.12

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.12`. Time 1.5 h.

**Core, about 85 minutes:** P2 (30), P1 (10), P3 (15), P5 (15), C1 and C2 (15). **Optional:** P4, P6, C3.

Conformal rank $k = \lceil (n+1)(1-\alpha)\rceil$; weights $w_i$; $p_i = w_i/\sum_{j \le n+1} w_j$; $n_\text{eff} = (\sum_i w_i)^2/\sum_i w_i^2$ over the calibration points.

---

## Section A — this week

### P1. Weighted quantile (completion)

Five calibration scores with their likelihood-ratio weights:

| score | 0.1 | 0.2 | 0.3 | 0.4 | 0.6 |
|---|---|---|---|---|---|
| weight | 1 | 1 | 1 | 3 | 3 |

(a) Cumulative weights: $1, 2, \underline{\quad}, \underline{\quad}, \underline{\quad}$; $n_\text{eff} = \underline{\quad}$.
(b) $\alpha = 0.4$, test weight 1: the finite scores must carry $0.6 \times \underline{\quad} = \underline{\quad}$, so $\hat q = \underline{\quad}$.
(c) $\alpha = 0.4$, test weight 3: they must carry $\underline{\quad}$, so $\hat q = \underline{\quad}$.
(d) $\alpha = 0.2$, test weight 3: they must carry $\underline{\quad}$, so $\hat q = \underline{\quad}$. Give $p_{n+1}$.

### P2. Coverage under weighted exchangeability (goal and hint)

Calibration points independent from $P$, test point independent from $\tilde P$ with density $w$ with respect to $P$.

(a) Define weighted exchangeability and show that this setting satisfies it.
(b) Show that the weighted conformal set covers with probability at least $1 - \alpha$.
(c) Give the upper bound without ties.
(d) State what becomes of $w$ under covariate shift, and where the argument uses that $\tilde P$ has a density with respect to $P$.

*Hint.* Given the unordered set of the $n + 1$ values, what is the probability that the test point is the $i$-th of them? Then replace the unknown test score by $+\infty$.

### P3. Two crops (bare)

Flight 1 has 80 % barley and 20 % sugar beet, flight 2 half of each. Prediction errors are $\mathcal N(0, 1)$ in barley and $\mathcal N(0, 2^2)$ in beet, in both flights. $\alpha = 0.1$.

(a) For a very large calibration set from flight 1, the common quantile of $|y - \hat\mu|$ is 2.00. Verify this, and give the coverage in each crop and on flight 2.
(b) The calibration set holds 400 barley and 100 beet patches. Give the ranks that Mondrian uses. Is it valid on flight 2, and why are no weights needed?
(c) Weights instead: give $w$ for each crop and $n_\text{eff}$ of the 500 patches. What does weighting promise that differs from Mondrian?
(d) A third crop has 8 calibration patches. What does each method return for it?

### P4. Impossibility (bare, optional)

(a) A procedure is claimed to be conditionally valid for every distribution, with $n = 500$ and $\alpha = 0.1$. Illumination is continuous. Take a band $B$ of illumination that holds a fraction $10^{-4}$ of the patches. Show that, for almost every $x$ in $B$ and every interval $A$, the expected fraction of $A$ contained in $C(x)$ is at least 0.85.
(b) Fluorescence is known to lie in $[0, 5]$. What remains of the theorem?
(c) Name the assumption that each of these uses to escape: Mondrian by crop; the score $|y - \hat\mu|/u(x)$; kernel weights around $x$.

### P5. Adaptive conformal inference (bare)

(a) Derive $\big|\tfrac1T\sum\mathrm{err}_t - \alpha\big| \le \dfrac{\max(\alpha_1, 1 - \alpha_1) + \gamma}{T\gamma}$, stating the two conventions used.
(b) $\alpha = \alpha_1 = 0.1$. After how many steps is the miss rate guaranteed to be within 0.01 of $\alpha$, for $\gamma = 0.01$ and for $\gamma = 0.05$?
(c) Give a procedure that ignores the data and satisfies the long-run criterion. Which two numbers in a report would expose it?

### P6. Wrong weights (bare, optional)

(a) Derive the bound $1 - \alpha - d_\text{TV}(\hat P, \tilde P)$ for weights fixed before calibration.
(b) A patch has error standard deviation 0.26 and interval $\pm 0.428$. The band depth changes so that the error shifts by 0.306. Compute the actual coverage of this patch and the loss that the total variation distance allows.
(c) Explain why no function $\hat w(x)$ repairs this.

---

## Section C — cumulative (unlabelled)

### C1.

Flight 1 was flown at a solar zenith angle of 30°, flight 2 at 32°, with $E_\text{out} = 1200$ and the band depth of flight 1 used for both. What bias results in $F$ for $r = 0.40$, and for $r = 0.20$? Conformal half-width from flight 1: 0.30. What can weighting by reflectance do?

### C2.

Weighted intervals for flight 2, from 500 calibration patches with $n_\text{eff} = 124$, are checked on 400 labelled patches of flight 2. They cover 354. Is this evidence against the method?

### C3.

Thirty fields have 8 labelled patches each. Mondrian by field returns the whole line everywhere at $\alpha = 0.1$. What would partial pooling offer, and what would be lost?
