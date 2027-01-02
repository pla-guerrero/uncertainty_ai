# Problems — Week 3.10

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.10`. **Core, to fit the one hour of the time budget: P1, P2 and P4.** P2 is the derivation of the week. P3, P5, P6 and C1–C3 are optional this week (about 15 minutes each) and suit the review slots of the next weeks.

Notation as in the notes: $z$ data, $\varepsilon \sim \mathcal N(0, I)$, flow time $t$ from noise to data, diffusion time $\tau$ from data to noise.

---

## Section A — this week

### P1. A flow you can do by hand (completion) — core

One dimension, $z \sim \mathcal N(m, s_z^2)$ with $m = 0.8$, $s_z = 0.4$; straight path $x_t = tz + (1 - t)\varepsilon$.

(a) Complete: at $t = 0.5$ the mean of $x_t$ is $\underline{\quad}$ and its variance $V_t = \underline{\quad} + \underline{\quad} = \underline{\quad}$.
(b) Complete: the slope of $u_t(x)$ there is $(ts_z^2 - (1 - t))/V_t = \underline{\quad}$, so $u_{0.5}(0.4) = \underline{\quad}$ and $u_{0.5}(0.9) = \underline{\quad}$.
(c) Complete: $\int_0^1\nabla\cdot u_t\,dt = \log\underline{\quad} = \underline{\quad}$, so the density at the end of a trajectory is $\underline{\quad}$ times the base density at its start.
(d) A network reaches a conditional loss of 0.70 on this target. What is its rms velocity error?

### P2. Denoising equals explicit score matching (goal and hint) — core

(a) Show that $J_\text D(\phi) = J_\text E(\phi) + C$, state $C$, and say where each assumption is used.
(b) What function minimises $J_\text D$ over all functions of $\tilde x$? What is the minimum?
(c) Evaluate $C$ for $z \sim \mathcal N(0, 0.4^2)$, $\alpha = 1$, $\sigma = 0.3$. Check the claim for the candidate $s = 0$ by computing $J_\text E$ and $J_\text D$ directly.
(d) Repeat the argument in three lines for flow matching. What has to be replaced by what?

*Hint.* Write the score of $p_\sigma$ as a conditional expectation of the target given $\tilde x$, then expand the square around it.

### P3. Score matching without noise (bare)

Let $p$ be a density on $\mathbb R^D$ with score $\nabla\log p$.

(a) Show that $\tfrac12\mathbb E\lVert s - \nabla\log p\rVert^2 = \mathbb E\big[\tfrac12\lVert s\rVert^2 + \nabla\cdot s\big] + \text{const}$, and state the boundary condition.
(b) Apply it to the family $s(x) = -x/v$ and data with mean 0 and variance $V$. Which $v$ is found?
(c) Apply it to data uniform on $[0, 1]$ and the family $s(x) = -ax$. Which $a$ is found, which is right, and why do they differ?

### P4. How much must leak (bare) — core

A flow with base $\mathcal N(0, I)$ has half its mass below a gap of width $w = 1$.

(a) Derive $q(\text{gap}) \ge \Phi(\Phi^{-1}(q_A) + w/L) - q_A$ in one dimension for an increasing map $T$, without the isoperimetric inequality.
(b) Evaluate the bound for $L = 14$ and for $L = 500$. Which $L$ is necessary for a leak of 0.1 %?
(c) In one dimension, show that the map has slope $T'(u) = \varphi(u)/q(T(u))$. What is the slope at a point of the gap where $q = 10^{-4}$ and $u = 0$?
(d) A network with $L = 14$ has a conditional loss 4 % above the floor and right mean and standard deviation. Name one statement from its samples that you would not report, and one change of the model that removes the cause.

### P5. A score that is too small (bare)

Data $\mathcal N(0, 1)$, variance-preserving process, $B = \int_0^1\beta\,d\tau = 10.05$. The sampler of strength $\lambda$ uses $\gamma s$ instead of the exact score $s(x) = -x$ and starts from $\mathcal N(0, 1)$.

(a) With $b = \int_\tau^1\beta$ as clock, show that the variance of the samples obeys $dV/db = \big(1 - (1 + \lambda^2)\gamma\big)V + \lambda^2$.
(b) Solve for $\lambda = 0$ and $\lambda = 1$. Evaluate the final standard deviations for $\gamma = 0.8$ and $\gamma = 1.1$.
(c) What is the fixed point for $\lambda \to \infty$? Which density does it belong to?
(d) What does a comparison of the two samplers tell you about a learned score?

### P6. Score and velocity (bare)

(a) For $x = \alpha z + \sigma\varepsilon$ derive $u = \frac{\dot\alpha}{\alpha}x + \big(\frac{\dot\alpha\sigma^2}{\alpha} - \sigma\dot\sigma\big)s$.
(b) Show that for the variance-preserving process, in $\tau$, this is $f - \tfrac12g^2s$.
(c) Give the factor of $s$ for the straight path and its value at $t = 0.1$, $0.5$ and $0.9$. At which end does an error of a learned velocity turn into a small error of the score?

---

## Section C — cumulative (unlabelled)

### C1.

A sampler returns draws from $q = (1 - \delta)p + \delta h$, where $h$ lives where $p = 0$. Another returns draws from $p$ restricted to the sunlit mode, whose mass is 0.554. Both are reweighted with $p/q$. Give the large-sample effective sample size as a share of $N$ in both cases, for $\delta = 0.05$, and the reweighted probability of the sunlit mode in the second. What follows for the use of the effective sample size as a check?

### C2.

An amortised posterior is exact except that a share $\delta$ of its draws is stray: lower in posterior density than practically every true value. Simulation-based calibration uses the rank of the log density. Compute the probability that the normalised rank falls below 0.1, for many draws per replicate, and the number of replicates at which the deficit for $\delta = 0.01$ equals three standard errors.

### C3.

The exact posterior of the lab has two modes with weights 0.554 and 0.446. A report gives only its mean vector and covariance matrix, and readers use the corresponding normal. In working units (standardised $F$ and $r$) the entropy of the posterior and that of the normal differ by 1.526 nats. What is the expected loss in logarithmic score of using the normal? Compare it with the two flows of the lab (0.235 and 0.010 nats), and say which report you would give.
