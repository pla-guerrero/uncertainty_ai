# Problems — Week 1.13

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.13`. Suggested time 2 h.

Case-study numbers unless told otherwise: $L_\text{in} = 62.62$, $L_\text{out} = 154.29$, $d = 0.40$, $F = 1.5$; independent relative errors of 0.3 % on the two radiances. $\Phi$ is the standard normal distribution function; useful values: $\Phi(-3.412) = 3.22 \times 10^{-4}$, $\Phi(-6.825) = 4.41 \times 10^{-12}$.

---

## Section A — this week

### P1. A rare event (completion)

The retrieved fluorescence is $\hat F = F + \mathbf c^\top\mathbf z$ with $\mathbf z \sim \mathcal N(0, I_2)$ and $\mathbf c = \tfrac{u}{1 - d}(L_\text{in}, -d\,L_\text{out})$.

(a) Complete: $\mathbf c = (\underline{\quad}, \underline{\quad})$, $u(F) = \lVert\mathbf c\rVert = \underline{\quad}$, so $\hat F < 0$ lies $\beta = \underline{\quad}$ standard deviations out and has probability $P = \underline{\quad}$.

(b) Complete: plain Monte Carlo with $N = 10^4$ has relative standard error $\sqrt{(1 - P)/(PN)} = \underline{\quad}$, and returns no hit at all with probability $\underline{\quad}$. A relative error of 10 % needs $N = \underline{\quad}$.

(c) Importance sampling from $\mathcal N(\mathbf z^\ast, I)$, $\mathbf z^\ast = -\beta\,\mathbf c/\lVert\mathbf c\rVert$, has weight $w(\mathbf z) = \exp(\underline{\quad})$. Show that $\mathbb E_q[w^2\mathbb 1_A] = e^{\beta^2}\Phi(-2\beta)$, and complete: the relative variance per draw is $\underline{\quad}$, a relative error of 10 % needs $N = \underline{\quad}$, and the variance has fallen by a factor $\underline{\quad}$.

(d) Complete: for this proposal $\mathbb E_q[w^2] = \underline{\quad}$, so the effective sample size of the weights is the fraction $\underline{\quad}$ of $N$.

### P2. Detailed balance (goal and hint)

(a) Show that the Metropolis–Hastings kernel satisfies detailed balance with respect to $\pi$, and that detailed balance implies stationarity.

(b) Show that a Gibbs update of one coordinate is a Metropolis–Hastings move that is always accepted.

(c) Show that for the independence sampler, $q(x' \mid x) = q(x')$, the acceptance probability is $\min\big(1, w(x')/w(x)\big)$ with $w = \pi/q$. What does the chain do when it reaches a point where $w$ is very large?

(d) A target on three states has $\pi = (0.2, 0.3, 0.5)$. The proposal picks one of the other two states with probability $\tfrac12$ each. Write the $3 \times 3$ transition matrix, verify $\pi K = \pi$ and detailed balance for one pair of states, and give the fraction of time the chain stays put when in state 3.

*Hint.* Write $\pi(x)K(x, x')$ for $x \ne x'$ as a minimum of two terms. For (b), factor $\pi(x) = \pi(x_{-k})\,\pi(x_k \mid x_{-k})$.

### P3. Importance weights of a Gaussian (bare)

Target $\mathcal N(0, I_D)$, proposal $\mathcal N(0, s^2I_D)$.

(a) Show that $\mathbb E_q[w^2] = \big(s^2/\sqrt{2s^2 - 1}\big)^D$ for $s^2 > \tfrac12$, and that it is infinite otherwise.

(b) Evaluate the limiting fraction $N_\text{eff}/N$ for $s = 1.2$ in $D = 1, 10, 100$, and for $s = 2$ and $s = 0.8$ in $D = 1$.

(c) A colleague uses $s = 0.6$ in one dimension and reports an effective sample size of 390 from 1000 draws. What is wrong with the report, and in which direction will an estimate of $\mathbb E[x^2]$ typically err?

(d) How close to 1 must $s^2$ be for $N_\text{eff}/N = \tfrac12$ in $D$ dimensions, to leading order? Evaluate for $D = 100$.

### P4. The leapfrog integrator (bare)

(a) Prove that one leapfrog step preserves volume and that it is reversible under a momentum flip. State where the symmetry of the step is used.

(b) For $U(x) = \tfrac12\omega^2x^2$ and unit mass, write one step as a $2 \times 2$ matrix. Verify that its determinant is 1 and show that the iteration stays bounded if $\varepsilon\omega < 2$ and grows exponentially if $\varepsilon\omega > 2$.

(c) Do the same for explicit Euler, $x' = x + \varepsilon p$, $p' = p - \varepsilon\omega^2x$: determinant, and behaviour of the energy.

(d) The lab's target has $U(x) = \tfrac12x_1^2 + \tfrac{1}{2s^2}\big(x_2 - b(x_1^2 - 1)\big)^2$ with $b = 1$, $s = 0.5$. Compute the Hessian on the ridge $x_2 = b(x_1^2 - 1)$ and the largest stable step at $x_1 = 0$ and at $x_1 = 2$.

### P5. Correlated draws (bare)

(a) A stationary chain has autocorrelation $\rho_t = \rho^t$. Show that $\tau_\text{int} = (1 + \rho)/(1 - \rho)$.

(b) A bivariate normal with unit variances and correlation $r$ is sampled by Gibbs: $x_1 \mid x_2$, then $x_2 \mid x_1$. Show that the sequence of $x_1$ values has $\rho = r^2$. Evaluate $N_\text{eff}/N$ for $r = -0.892$ (the correlation in the retrieval posterior of the lab) and for $r = -0.99$.

(c) A sampler reports for $F$: mean 1.66, standard deviation 0.97, $N_\text{eff} = 447$. A grid calculation gives a mean of 1.688. Are the two compatible? How many effective draws are needed to quote the mean to $\pm 0.01$?

(d) Four split chains have within-chain variance $W = 1$ and means $-0.3$, $0.1$, $0.0$, $0.2$. Compute $\hat R$ for long chains. How many independent draws per chain would produce means that scatter this much?

### P6. The funnel (bare)

One group of a hierarchical model: $y \sim \mathcal N(\theta, s^2)$, $\theta \sim \mathcal N(0, \tau^2)$, with $\tau$ uncertain. Unit mass matrix.

(a) Centred form. Compute the curvature of $U$ in the direction of $\theta$ at fixed $\tau$, and the largest stable leapfrog step, for $s = 0.2$ at $\tau = 0.25$ and at $\tau = 0.01$. By what factor do the two steps differ?

(b) Non-centred form, $\theta = \tau z$. The same for the direction of $z$.

(c) Repeat both for a precisely measured group, $s = 0.01$. Which form would you choose in each case, and what decides?

---

## Section C — cumulative (unlabelled)

### C1.

The Monte Carlo method of Week 1.1 propagates distributions through the retrieval and reports a 95 % coverage interval from the 2.5 % and 97.5 % quantiles of the output sample. For an approximately normal output, how many trials are needed for each end of the interval to be known to 1 % of $u(F)$? Compare with the number needed for the mean.

### C2.

The linearised Gaussian of Week 1.1 served as an excellent importance-sampling proposal for the retrieval posterior in the lab. Week 1.9 gave a theorem that says when a posterior is close to a Gaussian. Which two of its conditions does the retrieval posterior of this week violate, and what does each violation do to the posterior?

### C3.

Week 1.10 scored models by leave-one-out. With draws $\theta^{(i)}$ from the full posterior, show that $p(y_j \mid y_{-j}) = 1/\mathbb E_\text{post}\big[1/p(y_j \mid \theta)\big]$, so that leave-one-out is importance sampling with weights $w \propto 1/p(y_j \mid \theta)$. For a group with $y_j \sim \mathcal N(\theta_j, s_j^2)$ whose posterior given the hyperparameters is $\mathcal N(\hat\theta_j, (1 - B_j)s_j^2)$, for which shrinkage factors $B_j$ do these weights have a finite variance? Which of the eight sessions ($s_j$ from 0.10 to 0.30, $\tau = 0.15$) are safe?
