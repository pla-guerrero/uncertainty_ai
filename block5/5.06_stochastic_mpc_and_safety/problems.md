# Problems — Week 5.6

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=5.6`. Budget 1 h. **Core: P1, P2, P3, P4** (about 8, 20, 16 and 16 minutes; P2 is the derivation of the week). P5, P6 and section C are optional.

All values are teaching values. $z_{0.95} = 1.645$.

---

## Section A — this week

### P1. One MPPI update (completion) — core

One control, $\Sigma = 1$, $\lambda = 1$, current plan $\hat U = 0.5$. Three samples $\varepsilon = (-1, 0, 1)$ have costs $S = (4, 2, 2.5)$.

(a) Complete: the corrected costs are $c_k = S_k + \underline{\quad}\,\varepsilon_k = (\underline{\quad}, \underline{\quad}, \underline{\quad})$.
(b) Complete: relative to the smallest, the weights are proportional to $(\underline{\quad}, 1, \underline{\quad})$; normalised $(\underline{\quad}, \underline{\quad}, \underline{\quad})$.
(c) Complete: the new plan is $\underline{\quad}$ and the effective sample size $\underline{\quad}$.
(d) What changes in (c) if 7 is added to every cost? If every $S_k$ is multiplied by 10?

### P2. The weights from the duality (goal and hint) — core

(a) Show that $\mathbb E_q[S] + \lambda\,\mathrm{KL}(q\|p)$ is minimised by $q^\ast \propto e^{-S/\lambda}p$, and that the minimum is $-\lambda\log\mathbb E_p[e^{-S/\lambda}]$.
(b) For $p = \mathcal N(0, \Sigma)$, derive the plan $U$ that minimises $\mathrm{KL}(q^\ast\|\,\mathcal N(U, \Sigma))$, and its estimate from samples drawn around $\hat U$, including the cross term.
(c) Which quadratic control cost has been imposed by choosing $\Sigma$ and $\lambda$?

*Hint.* Solve the definition of $q^\ast$ for $S$ and insert it. For (b), the importance weight is $q^\ast/q_{\hat U}$.

### P3. Two tightenings (bare) — core

(a) For a random variable $Y$ with mean 0 and variance $\sigma^2$, derive $P(Y \ge t) \le \sigma^2/(\sigma^2 + t^2)$, $t > 0$, and from it the margin factor $\sqrt{(1 - \delta)/\delta}$.
(b) The filter needs $\mathbf n^\top(\mathbf u + \mathbf d) \ge 1.09$ with $\mathbf n^\top\mathbf d$ of mean $-0.64$ and standard deviation 0.38 (m/s²). Give the bound on $\mathbf n^\top\mathbf u$ for $\delta = 0.05$, Gaussian and distribution-free.
(c) The mean is in truth $-1.02$. What is the violation rate of the Gaussian margin?
(d) The requirement is now 5 % for 20 consecutive steps together. Give a sufficient Gaussian margin factor. Did you need independence?

### P4. Invariance and the filter (bare) — core

(a) Prove that $\dot h \ge -\gamma h$ along a solution and $h(0) \ge 0$ imply $h(t) \ge 0$.
(b) Derive the minimiser of $\tfrac12\lVert\mathbf u - \mathbf u_0\rVert^2$ subject to $\mathbf a^\top\mathbf u \ge c$.
(c) Keep-out circle of radius 1 m, $\ddot{\mathbf p} = \mathbf u$, $k_1 = k_2 = 2$; $\mathbf p = (0, 1.3)$, $\mathbf v = (1.5, -0.8)$, $\mathbf u_0 = (0.5, -1)$. Compute $h$, $\dot h$, $\psi$, the bound $c$ and the filtered control. Is the state inside the protected set?

### P5. What fails (bare) — optional

(a) $\dot x = u$, $h = x$, filter active, command held for $T_s$. For which $\gamma T_s$ is $x_k \ge 0$ at all samples, and for which does the iteration diverge?
(b) Let $\dot\psi + k_2\psi \ge -\epsilon$ and $\psi = \dot h + k_1h$. Show that $h \ge -\epsilon/(k_1k_2)$ for a suitable start, and name a case of equality.
(c) Both gains $k_1$ and $k_2$ are doubled. By which factor does the bound of (b) change, and what is the price?

### P6. Flights as units (bare) — optional

You have 30 flights of 70 steps with one controller.

(a) Which rank gives a 90 % margin for a whole flight, and what is its exact coverage if there are no ties? Which rank gives 95 %? Is 99 % possible?
(b) A colleague uses all 2100 steps and obtains a 99 % margin. What does it promise?
(c) The margin from (a) is installed. None of the next 30 flights enters the keep-out zone. Give a one-sided 95 % upper bound on the rate of entry. How many flights without entry are needed for a bound of 1 %?

---

## Section C — cumulative (unlabelled)

### C1.

A conformal margin comes from 200 independent flights at $\alpha = 0.1$. Give the distribution of its coverage given those flights, its mean and its standard deviation.

### C2.

A prediction error has standard deviation 0.5 m/s² at every step; any two steps of one flight have correlation 0.64. What is the standard deviation of the average error over 70 steps, and what would it be for independent steps?

### C3.

A residual model $\mathbf d(y)$ was learned on flights with controller A and is used with controller B, which flies at other positions $y$. Is this a covariate shift that weights on $y$ would repair?
