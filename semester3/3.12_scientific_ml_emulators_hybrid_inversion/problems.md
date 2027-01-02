# Problems — Week 3.12

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.12`. **Core (1 h, the time budget of this week): P2 first (30 min; it is the derivation of the week), then P1 and P3.** P4 to P6 and Section C are optional: about one further hour.

Two-band case study unless told otherwise: flat prior, $F$-row of the gain $\mathbf g = (1.667, -0.667)$, noise of 100 averaged pixel-frames $u_\epsilon(F) = 0.0636$.

---

## Section A — this week

### P1. Two bands through an emulator (completion)

An emulator returns both radiances with a standard deviation of 0.030 each; its two errors are uncorrelated.

(a) Complete: $u_\text{em}(F) = 0.030 \times \sqrt{\underline{\quad}^2 + \underline{\quad}^2} = \underline{\quad}$, and the total is $\sqrt{0.0636^2 + \underline{\quad}^2} = \underline{\quad}$.
(b) Complete: an interval computed without the emulator covers $2\Phi(1.96 \times \underline{\quad}/\underline{\quad}) - 1 = \underline{\quad}$.
(c) Complete: for the mean of 100 pixels with the same state, the noise part is $\underline{\quad}$, the emulator part $\underline{\quad}$, the total $\underline{\quad}$. Treated as independent, the pixels would give $\underline{\quad}$.
(d) What is $u_\text{em}(F)$ if the two errors are fully correlated? Does the emulator covariance change the *estimate* of $F$ in any of these cases?

### P2. Optimal estimation with the emulator covariance (goal and hint)

(a) State the assumptions under which $p(\mathbf x \mid \mathbf y, \mathcal D) \propto p(\mathbf x)\,\mathcal N\big(\mathbf y; \mathbf m(\mathbf x), S_\epsilon + S_\text{em}(\mathbf x)\big)$, and derive it.
(b) For linear $\mathbf m$ and constant $S_\text{em}$, derive $P(G)$ for an arbitrary gain and show that the optimal gain minimises it.
(c) Show that the naive retrieval has the error covariance $\hat S_\text{n} + G_\text{n}S_\text{em}G_\text{n}^\top$.
(d) Now let $S_\text{em}$ depend on $\mathbf x$. Show that the mean gradient of $\mathbf e^\top C^{-1}\mathbf e$ at the true state is $-\operatorname{tr}(C^{-1}\partial_kC)$, and derive the displacement of the minimiser if $\log\lvert C\rvert$ is dropped.

*Hint.* (a) Integrate over the unknown value $\mathbf u = \mathbf f(\mathbf x)$. (b) Complete the square in $G$ with $M = KS_aK^\top + C$. (d) $\partial C^{-1} = -C^{-1}(\partial C)C^{-1}$.

### P3. Re-weighting (bare)

Two channels measure the same quantity $x$ (flat prior, $K = (1, 1)^\top$) with independent noise of 0.03 and 0.05. The emulator has an error of 0.06 in the first channel and none in the second.

(a) Compute the naive weights, the standard deviation the naive retrieval states, and the one it has.
(b) Compute the optimal weights and their standard deviation.
(c) A colleague adds the emulator term to the naive budget afterwards. What does that achieve, and what does it not?

### P4. Dropping the log determinant (bare)

Twenty channels, $y_i = x + e_i$ with independent errors of standard deviation $\sigma(x) = 0.5\,e^{0.5x}$; flat prior; true $x = 0$.

(a) Compute $t = \operatorname{tr}(C^{-1}\partial C)$ and, with $\hat s^2 = \sigma^2(0)/20$, the first-order displacement of the minimiser without $\log\lvert C\rvert$. Express it in units of $\hat s$.
(b) Now let all channels share **one** emulator error: $C = S_\epsilon + v(x)\,\mathbf 1\mathbf 1^\top$ with $v \propto e^{x}$. Bound the displacement in units of $\hat s$, for $\hat s = 0.11$.
(c) State in one sentence when the term matters.

### P5. A residual and a wrong constant (bare)

A network satisfies $\hat u' + (\kappa(z) - 0.3)\hat u = 0$ exactly, with $\hat u(0) = u(0) = 1$. The true equation has $\kappa(z)$, with $\int_0^1\kappa = 2$.

(a) Compute the relative and the absolute error of $\hat u$ at $z = 1$.
(b) Compute the residual $\rho(z)$ of $\hat u$ with respect to the *true* equation and verify the identity of Result 4.
(c) Which measurement would reveal the error, and how accurate must it be to do so at three standard deviations?

### P6. Two treatments, and a hidden effect (bare)

(a) The emulator error of $F$ has a standard deviation of 0.05 at each of two mean states, with correlation $c$ between them. Compute the standard deviation of its contribution to the difference of two plot means for $c = 0.99$ and $c = 0.5$. Compare with the noise of that difference for 1000 pixels per plot.
(b) In the linear case a missing effect $\boldsymbol\Delta$ gives $J_{\min}$ a non-centrality $\boldsymbol\Delta^\top M^{-1}\boldsymbol\Delta$. Show that it vanishes for $m = n$, $K$ invertible and $S_a^{-1} \to 0$.
(c) What do (b) and the lab say about choosing between buying more simulator runs and buying more channels?

---

## Section C — cumulative (unlabelled)

### C1.

An emulator of the two radiances has a relative error of 0.1 %. Compute the error of $F$ for the default scene if this error is common to both bands, and if it is a difference between the bands.

### C2.

A network that retrieves $F$ from two bands was trained on simulations without an oxygen path between target and sensor. Its simulation-based calibration is perfect. It is flown at 30 m. Estimate the bias of $F$ from Week 1.8, compare it with $u_\epsilon(F) = 0.0636$, and say what the calibration test had shown.

### C3.

You hold back 19 simulator runs, with states drawn from the prior, and use the absolute errors of the emulator's $F$ to build a conformal band of 90 %. Which order statistic is the half-width? State exactly which future cases the guarantee covers.
