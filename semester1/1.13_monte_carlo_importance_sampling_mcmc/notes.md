# Week 1.13 — Monte Carlo, importance sampling, MCMC

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\pi(x)$ target density on $\mathbb R^D$, known up to a constant; $h$ the function whose expectation $\mu = \mathbb E_\pi[h]$ is wanted; $q$ a proposal density; $w = \pi/q$ importance weight; $K(x, x')$ transition kernel; $\alpha$ acceptance probability; $\rho_t$ autocorrelation at lag $t$; $\tau_\text{int}$ integrated autocorrelation time; $N_\text{eff}$ effective sample size; $U(x) = -\log\pi(x)$ potential; $p$ momentum (in sections 6 and 7 only; elsewhere $p$ is a probability or a density); $H = U + \tfrac12 p^\top M^{-1}p$; $\varepsilon$ leapfrog step, $L$ number of steps; $\Phi_\varepsilon$ the leapfrog map; $R(x, p) = (x, -p)$ the momentum flip.

## 1. The problem

Part C wrote posteriors in closed form. Most posteriors are not like that: a positivity constraint, a non-linear forward model or an unknown variance is enough to lose conjugacy. What is wanted is never the density itself but integrals against it: a mean, an interval, a tail probability, a predictive distribution. A grid does the integral in two dimensions and fails in ten, because its cost is exponential in $D$. This week replaces the grid by random draws, in three stages: draws from $\pi$ itself (section 2), draws from something else, reweighted (section 3), and draws from a Markov chain whose stationary distribution is $\pi$ (sections 4 to 7). Each stage comes with a number that says how much the draws are worth, and with a way in which that number can mislead.

## 2. Result 1: the Monte Carlo error

**Assumptions.** **M1** $x_1, \dots, x_N$ are independent draws from $\pi$. **M2** $\sigma_h^2 = \mathbb V_\pi[h] < \infty$.

**Claim.** $\hat\mu = \tfrac1N\sum_i h(x_i)$ is unbiased with variance $\sigma_h^2/N$, and $\sqrt N(\hat\mu - \mu) \to \mathcal N(0, \sigma_h^2)$. The dimension $D$ does not appear.

*Derivation.* Linearity of expectation gives $\mathbb E[\hat\mu] = \mu$; independence gives $\mathbb V[\hat\mu] = N\sigma_h^2/N^2$; the central limit theorem (Week 1.2) gives the limit. $\qquad\blacksquare$

The rate $N^{-1/2}$ is slow and dimension-free; the constant $\sigma_h$ is where the difficulty hides. For a probability, $h = \mathbb 1_A$ and $\sigma_h^2 = P(1 - P)$, so the **relative** error is $\sqrt{(1 - P)/(PN)}$: events are found at the rate at which they occur. In the case study with 0.3 % independent errors on the two radiances and a known band depth, $u(F) = 0.440$, and a negative retrieved fluorescence is a $\beta = 1.5/0.440 = 3.41$ standard-deviation event, $P = 3.2 \times 10^{-4}$. Ten thousand simulated retrievals estimate it to 56 %, and return exactly zero in 4 % of runs.

## 3. Result 2: importance sampling and the effective sample size

**Assumptions.** **I1** $x_i \sim q$ independently, with $q > 0$ wherever $h\pi \ne 0$. **I2** $\mathbb E_q[w^2h^2] < \infty$.

**Claim.** (a) $\mathbb E_\pi[h] = \mathbb E_q[wh]$, so $\hat\mu_\text{IS} = \tfrac1N\sum_i w_ih_i$ is unbiased with variance $\mathbb V_q[wh]/N$; the variance is smallest for $q^\ast \propto \lvert h\rvert\pi$. (b) If $\pi$ is known only up to a constant, the **self-normalised** estimate $\hat\mu_\text{SN} = \sum_i w_ih_i/\sum_i w_i$ is consistent, and for an integrand unrelated to the weights its variance is $\sigma_h^2/N_\text{eff}$ with

$$N_\text{eff} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2} \;\to\; \frac{N\,(\mathbb E_q w)^2}{\mathbb E_q[w^2]} .$$

*Derivation.* (a) $\int h\pi\,dx = \int h\,(\pi/q)\,q\,dx$. The second moment $\int h^2\pi^2/q\,dx$ is minimised over densities $q$ by Cauchy–Schwarz, $\big(\int\lvert h\rvert\pi\big)^2 \le \int (h^2\pi^2/q)\int q$, with equality when $q \propto \lvert h\rvert\pi$. (b) Write $\hat\mu_\text{SN} - \mu = \big[\tfrac1N\sum_i w_i(h_i - \mu)\big]/\big[\tfrac1N\sum_i w_i\big]$. The numerator has mean zero and variance $\mathbb E_q[w^2(h - \mu)^2]/N$; the denominator tends to $\mathbb E_q w$. To first order (the delta method) $\mathbb V[\hat\mu_\text{SN}] \approx \mathbb E_q[w^2(h - \mu)^2]/\big(N(\mathbb E_qw)^2\big)$. If $(h - \mu)^2$ is uncorrelated with $w^2$ under $q$, the expectation factorises into $\mathbb E_q[w^2]\,\sigma_h^2$, where $\sigma_h^2$ is now the $q$-average of $(h - \mu)^2$. $\qquad\blacksquare$

**Two ways to fail**, both visible in one closed form. For $\pi = \mathcal N(0, I_D)$ and $q = \mathcal N(0, s^2I_D)$, $w = s^D\exp\big(-\tfrac12\lVert x\rVert^2(1 - s^{-2})\big)$ and

$$\mathbb E_q[w^2] = \int\frac{\pi^2}{q}\,dx = \Big(\frac{s^2}{\sqrt{2s^2 - 1}}\Big)^D \ \ (s^2 > \tfrac12), \qquad \infty \ \ (s^2 \le \tfrac12) .$$

- **Light tails.** A proposal whose standard deviation is below $1/\sqrt2$ of the target's gives weights of infinite variance. The computed $N_\text{eff}$ stays finite and looks respectable, because the draws that would reveal the problem are the ones that do not occur.
- **Dimension.** $N_\text{eff}/N = (\sqrt{2s^2 - 1}/s^2)^D$. For $s = 1.2$: 0.952 in one dimension, 0.613 in ten, 0.0074 in a hundred. Keeping half the sample in $D$ dimensions requires $s^2 - 1 \approx 1.18/\sqrt D$.

**Tailored proposals.** For the rare event of section 2, shift the proposal to the most probable failure point: $q = \mathcal N(\mathbf z^\ast, I)$ with $\lVert\mathbf z^\ast\rVert = \beta$. Then $\mathbb E_q[w^2\mathbb 1_A] = e^{\beta^2}\Phi(-2\beta)$, the relative variance per draw is 3.84 instead of 3104, and 384 draws reach 10 % where plain Monte Carlo needs 310 000: a factor of 807.

> **Why?** For that shifted proposal $N_\text{eff}/N = e^{-\beta^2} \approx 10^{-5}$. The estimate it gives is 800 times better than plain Monte Carlo. Reconcile the two statements.

## 4. Result 3: Metropolis–Hastings and detailed balance

When no good $q$ exists, build the sample by small moves. A Markov chain with kernel $K$ has **stationary** distribution $\pi$ if $\int\pi(x)K(x, x')\,dx = \pi(x')$. A sufficient condition is **detailed balance**: $\pi(x)K(x, x') = \pi(x')K(x', x)$ for all $x, x'$.

**Algorithm.** From $x$, propose $x' \sim q(\cdot \mid x)$ and accept it with probability

$$\alpha(x, x') = \min\Big(1,\ \frac{\pi(x')\,q(x \mid x')}{\pi(x)\,q(x' \mid x)}\Big);$$

otherwise stay at $x$ (and count $x$ again).

**Claim.** The Metropolis–Hastings kernel satisfies detailed balance with respect to $\pi$, so $\pi$ is stationary. Only ratios of $\pi$ enter, so the normalising constant is not needed.

*Derivation.* For $x' \ne x$ the kernel is $K(x, x') = q(x' \mid x)\,\alpha(x, x')$. Then

$$\pi(x)K(x, x') = \pi(x)q(x' \mid x)\min\Big(1, \frac{\pi(x')q(x \mid x')}{\pi(x)q(x' \mid x)}\Big) = \min\big(\pi(x)q(x' \mid x),\ \pi(x')q(x \mid x')\big),$$

which is symmetric under $x \leftrightarrow x'$, hence equal to $\pi(x')K(x', x)$. The rejected part of the kernel is a point mass at $x' = x$, for which the condition is trivial. Integrating detailed balance over $x$: $\int\pi(x)K(x, x')\,dx = \pi(x')\int K(x', x)\,dx = \pi(x')$. $\qquad\blacksquare$

Stationarity says the chain stays in $\pi$ once there. Convergence to $\pi$ from any start, and the law of large numbers for chain averages, need in addition that the chain can reach every region (irreducibility) and is not periodic; a random walk with a positive proposal density everywhere satisfies both.

**Special cases.**

- **Symmetric proposal** (random-walk Metropolis): $\alpha = \min(1, \pi(x')/\pi(x))$.
- **Independence sampler**, $q(x' \mid x) = q(x')$: $\alpha = \min(1, w(x')/w(x))$. The chain gets stuck at points of large weight: the failure of importance sampling in another form.
- **Gibbs.** Propose coordinate $k$ from its full conditional, $q(x' \mid x) = \pi(x_k' \mid x_{-k})$ with $x'_{-k} = x_{-k}$. Then $\pi(x')q(x \mid x') = \pi(x_{-k})\pi(x_k' \mid x_{-k})\pi(x_k \mid x_{-k}) = \pi(x)q(x' \mid x)$ and $\alpha = 1$: every proposal is accepted. Each coordinate update leaves $\pi$ invariant, hence so does a sweep (though a systematic sweep is not itself reversible).

**The price of dependence.** For a stationary chain, $\mathbb V[\hat\mu] \approx \sigma_h^2\,\tau_\text{int}/N$ with $\tau_\text{int} = 1 + 2\sum_{t \ge 1}\rho_t$, so $N_\text{eff} = N/\tau_\text{int}$. For an autoregressive chain with $\rho_t = \rho^t$, $\tau_\text{int} = (1 + \rho)/(1 - \rho)$. Gibbs sampling of a bivariate normal with correlation $r$ gives exactly that with $\rho = r^2$: for a normal with the correlation of the lab's retrieval posterior, $r = -0.892$, $N_\text{eff}/N = 0.114$.

**Scaling.** A random-walk proposal changes $\log\pi$ by a sum of $D$ terms, so the step must shrink as $D^{-1/2}$ to be accepted, and the chain needs of the order of $D$ steps to move a unit distance. The acceptance rate that maximises the distance travelled tends to 0.234 for product targets as $D \to \infty$ (about 0.44 for $D = 1$).

## 5. Diagnostics

A chain gives no error bar by itself. Three numbers are computed from several chains started at dispersed points.

- **Split-$\hat R$.** Split each chain in half, giving $m$ chains of length $n$. With $W$ the mean within-chain variance and $B/n$ the variance of the chain means, $\hat R = \sqrt{\big(\tfrac{n - 1}{n}W + \tfrac Bn\big)/W}$. Chains that have not found the same distribution, or that drift, have means that differ by more than $W$ explains. Require $\hat R < 1.01$. The test is one-sided: chains that are all confined to the same part of the target agree with one another.
- **Effective sample size.** Estimate $\rho_t$ from the chains and sum it, truncating where the estimate becomes noise (Geyer: sum adjacent pairs while they are positive and non-increasing). The **Monte Carlo standard error** of a posterior mean is $\mathrm{sd}/\sqrt{N_\text{eff}}$. A few hundred effective draws fix a mean to a few percent of the posterior standard deviation; a tail quantile needs more (cumulative problem C1).
- **Divergences** (HMC only): iterations in which the energy error of the numerical trajectory explodes. They mark regions where the step is too large for the local curvature (section 7), and they mean that those regions are under-sampled.

None of these can see a region that no chain has visited.

## 6. Result 4: the leapfrog integrator, and Hamiltonian Monte Carlo

**Idea.** Extend the state by a momentum $p \sim \mathcal N(0, M)$ independent of $x$. The joint density is $\bar\pi(x, p) \propto e^{-H(x, p)}$ with $H = U(x) + \tfrac12p^\top M^{-1}p$, and its $x$-marginal is $\pi$. Hamilton's equations, $\dot x = M^{-1}p$, $\dot p = -\nabla U(x)$, conserve $H$, so the exact flow would carry a point a long way along a contour of $\bar\pi$ and always be accepted. The flow is integrated numerically by the **leapfrog** step $\Phi_\varepsilon$:

$$p_{1/2} = p - \tfrac\varepsilon2\nabla U(x), \qquad x' = x + \varepsilon M^{-1}p_{1/2}, \qquad p' = p_{1/2} - \tfrac\varepsilon2\nabla U(x') .$$

**Claim A (volume preservation).** $\lvert\det D\Phi_\varepsilon\rvert = 1$ for every $\varepsilon$ and every differentiable $U$; hence also for $L$ steps.

*Derivation.* $\Phi_\varepsilon$ is a composition of three maps. A "kick" $(x, p) \mapsto (x, p - \tfrac\varepsilon2\nabla U(x))$ has the Jacobian $\begin{pmatrix} I & 0 \\ -\tfrac\varepsilon2\nabla^2U(x) & I\end{pmatrix}$; a "drift" $(x, p) \mapsto (x + \varepsilon M^{-1}p, p)$ has $\begin{pmatrix} I & \varepsilon M^{-1} \\ 0 & I\end{pmatrix}$. Both are block triangular with identity blocks on the diagonal, so each has determinant 1: each map is a shear, which changes one half of the coordinates by a function of the other half only. The determinant of a composition is the product of the determinants. $\qquad\blacksquare$

**Claim B (reversibility).** $R\,\Phi_\varepsilon\,R\,\Phi_\varepsilon = \mathrm{id}$: integrating, flipping the momentum, integrating again and flipping returns the starting point. Equivalently $\Phi_\varepsilon^{-1} = R\,\Phi_\varepsilon\,R$, and the same holds for $\Phi_\varepsilon^L$.

*Derivation.* Apply $\Phi_\varepsilon$ to $(x', -p')$. First kick: $-p' - \tfrac\varepsilon2\nabla U(x') = -p_{1/2}$, by the third line of the definition. Drift: $x' + \varepsilon M^{-1}(-p_{1/2}) = x$, by the second. Second kick: $-p_{1/2} - \tfrac\varepsilon2\nabla U(x) = -p$, by the first. The result is $(x, -p)$, and the flip gives $(x, p)$. For $L$ steps, $(R\Phi_\varepsilon R)^L = R\Phi_\varepsilon^LR$ because $R^2 = \mathrm{id}$, so $(\Phi_\varepsilon^L)^{-1} = (\Phi_\varepsilon^{-1})^L = R\Phi_\varepsilon^LR$. $\qquad\blacksquare$

The step is symmetric (kick, drift, kick), which is what makes the proof work, and which also makes the method second order: the energy error of a trajectory of fixed length is $O(\varepsilon^2)$, and it stays bounded over long trajectories instead of drifting.

**Claim C (HMC leaves $\bar\pi$ invariant).** Let $T = R\,\Phi_\varepsilon^L$. Proposing $z' = T(z)$ from $z = (x, p)$ and accepting with probability $\alpha(z) = \min\big(1, e^{-(H(Tz) - H(z))}\big)$ satisfies detailed balance with respect to $\bar\pi$.

*Derivation.* By Claim B, $T$ is an involution, $T(T(z)) = z$; by Claim A and $\lvert\det R\rvert = 1$ it preserves volume. For sets $A$ and $B$, the probability flow from $A$ to $B$ is $\int_A\bar\pi(z)\alpha(z)\,\mathbb 1[Tz \in B]\,dz$. Now $\bar\pi(z)\alpha(z) = \min\big(\bar\pi(z), \bar\pi(Tz)\big) =: m(z)$, and $m(Tz) = m(z)$ because $T$ is an involution. Substituting $z = Tz'$, with unit Jacobian, the flow becomes $\int\mathbb 1[Tz' \in A]\,m(z')\,\mathbb 1[z' \in B]\,dz' = \int_B\bar\pi(z')\alpha(z')\,\mathbb 1[Tz' \in A]\,dz'$: the flow from $B$ to $A$. $\qquad\blacksquare$

One HMC iteration: draw a fresh $p \sim \mathcal N(0, M)$ (a Gibbs step, exact); propose $T(x, p)$; accept or reject. The flip in $T$ has no practical effect since $H$ is even in $p$ and $p$ is redrawn. Both properties were used: without volume preservation the acceptance ratio would need a Jacobian, and without reversibility the reverse move would not exist.

**Stability.** For $U = \tfrac12\omega^2x^2$ (unit mass) one leapfrog step is the linear map $\begin{pmatrix} 1 - \tfrac12\varepsilon^2\omega^2 & \varepsilon \\ -\varepsilon\omega^2(1 - \tfrac14\varepsilon^2\omega^2) & 1 - \tfrac12\varepsilon^2\omega^2\end{pmatrix}$, with determinant 1 (Claim A) and trace $2 - \varepsilon^2\omega^2$. For $\lvert\text{trace}\rvert < 2$, that is $\varepsilon\omega < 2$, its eigenvalues are a complex-conjugate pair on the unit circle and the trajectory stays bounded. For $\varepsilon\omega > 2$ they are real, one exceeds 1 in modulus, and the trajectory grows exponentially (at $\varepsilon\omega = 2$ exactly the growth is linear). The step is limited by the largest curvature of $U$ anywhere the chain goes.

**Tuning, and what NUTS does.**

- The energy error is a sum over $D$ directions; keeping the acceptance fixed needs $\varepsilon \propto D^{-1/4}$, against $D^{-1/2}$ for a random walk, and the best acceptance is about 0.65. The trajectory length $\varepsilon L$ should be comparable with the scale of the target: too short is a random walk, too long wastes gradients.
- $M$ acts as a linear change of variables. $M^{-1}$ close to the posterior covariance makes all directions alike; a diagonal $M$ corrects scales, a dense one also correlations.
- **NUTS** doubles the trajectory forwards and backwards until it begins to turn back on itself, and draws the next state from the whole trajectory; the warm-up adapts $\varepsilon$ to a target acceptance and estimates $M$. It removes the two tuning constants, not the dependence on geometry.

> **Why?** The exact Hamiltonian flow conserves $H$, so why is an accept–reject step needed at all? And what would go wrong if the leapfrog step were replaced by explicit Euler, keeping the accept–reject step?

## 7. Geometry: the funnel, and writing a model for the sampler

In the hierarchical model of Week 1.10, $\theta_j \mid \mu, \tau \sim \mathcal N(\mu, \tau^2)$, the curvature of $U$ in the direction of $\theta_j$ is $1/\tau^2 + 1/s_j^2$. Where the posterior allows small $\tau$ this is unbounded: the region of appreciable density, drawn against $\log\tau$, is a funnel, and no single step is stable in the neck and efficient in the mouth. The sampler diverges at the neck and returns draws without the small values of $\tau$.

- **Non-centred form**: sample $z_j \sim \mathcal N(0, 1)$ and set $\theta_j = \mu + \tau z_j$. The curvature in $z_j$ is $1 + \tau^2/s_j^2$, bounded as $\tau \to 0$. It is the better form when the data are weak relative to the population ($\tau \lesssim s_j$).
- **Centred form** is the better one when each group is measured precisely ($s_j \ll \tau$): then $1 + \tau^2/s_j^2$ is the quantity that varies wildly.
- **Marginal form**: when the $\theta_j$ can be integrated out by hand, $y_j \sim \mathcal N(\mu, s_j^2 + \tau^2)$, do it, sample $(\mu, \tau)$, and draw the $\theta_j$ afterwards from their conditional (Week 1.10, Result 1).

The geometry depends on the data, so the choice is made per data set, by the diagnostics.

## 8. Worked example

**A tail probability.** $u(F) = 0.003\sqrt{62.62^2 + (0.4 \times 154.29)^2}/0.6 = 0.440$; $\beta = 3.412$; $P = \Phi(-3.412) = 3.22 \times 10^{-4}$.

1. Plain Monte Carlo, $N = 10^4$: relative error $\sqrt{(1 - P)/(PN)} = 0.557$; probability of no hit $(1 - P)^N = 0.040$.
2. Shifted proposal: relative variance per draw $e^{\beta^2}\Phi(-2\beta)/P^2 - 1 = 3.84$; at $N = 10^4$ the relative error is 0.0196.

**A posterior.** Radiances at their noise-free values with 0.3 % noise, $d \sim \mathcal N(0.400, 0.004^2)$, $F \ge 0$, reflected radiance integrated out (lab, A5).

3. Linearised (Week 1.1): $\partial F/\partial d = -254.6$, so $u(F) = \sqrt{(254.6 \times 0.004)^2 + 0.440^2} = 1.11$, correlation of $d$ and $F$ $-0.918$; a normal distribution with that width puts 8.8 % of its mass at $F < 0$.
4. Exact, on a grid: $F = 1.69 \pm 0.94$, 95 % interval $[0.14, 3.68]$; $d = 0.3994 \pm 0.0035$; correlation $-0.892$. The constraint $F \ge 0$ caps $d$ near $L_\text{in}/L_\text{out} = 0.4058$: the prior puts 7.2 % above that value, the posterior 1.8 %.
5. A NUTS run of the lab returned $F = 1.66 \pm 0.97$ with $N_\text{eff} = 447$: Monte Carlo standard error $0.97/\sqrt{447} = 0.046$, and the grid value is 0.6 standard errors away. To quote the mean to $\pm 0.01$ would need $(0.97/0.01)^2 \approx 9400$ effective draws.

**A step size.** On the ridge of the lab's banana at $x_1 = 2.5$ the largest eigenvalue of $\nabla^2U$ is 105, so $\varepsilon < 2/\sqrt{105} = 0.195$; at the centre it is 4 and $\varepsilon < 1$. A step of 0.3 is stable only for $\lvert x_1\rvert < 1.57$, and 12 % of the mass lies beyond.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| M2, finite variance of $h$ | The $N^{-1/2}$ rate and the reported standard error are meaningless; heavy-tailed $h$ needs a different estimator |
| I2, proposal tails heavier than the target's | Infinite-variance weights; $N_\text{eff}$ looks fine and the estimate is wrong |
| Integrand unrelated to the weights | $N_\text{eff}$ says nothing about a tailored proposal, in either direction |
| Chain irreducible in practice | Separated modes are never joined; all chains may agree on one of them |
| Chain has reached stationarity | Early draws carry the starting point; discard the warm-up and check $\hat R$ |
| Smooth $U$ with bounded curvature | Divergences; bias in the under-visited region (funnel, hard boundaries, arms of a banana) |
| Gradient available | No HMC for discrete parameters: marginalise them, or use Gibbs for that block |

## 10. Common misconceptions

1. *"Monte Carlo suffers from the curse of dimensionality."* The rate does not depend on $D$. The constant can, and so does the difficulty of producing the draws.
2. *"A high acceptance rate means the sampler works."* It means the steps are small. Random walk: aim for 0.2 to 0.4; HMC: 0.6 to 0.9.
3. *"$\hat R \approx 1$ proves convergence."* It shows the chains agree with one another, which they also do when all of them miss the same region.
4. *"Divergences are warnings to silence."* They locate where the posterior was not explored. Change the step or the parametrisation.
5. *"The effective sample size of importance weights measures the quality of my estimate."* Only for integrands unrelated to the weights, and only if the weights have a finite variance.
6. *"NUTS makes the parametrisation irrelevant."* It adapts the step and the trajectory length, not the geometry.

## 11. Further threads

- Importance weights for leave-one-out (Week 1.10) have exactly the light-tail problem of section 3; Pareto smoothing of the largest weights is the standard repair (cumulative problem C3).
- When sampling is too slow, approximate the posterior by a tractable family instead: Week 1.14.
- Samplers that need no likelihood, and learned samplers, come in Semesters 2 and 3; the HMC posterior of this week is the reference they will be checked against.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Monte Carlo error | $\mathbb V[\hat\mu] = \sigma_h^2/N$; relative error of a probability $\sqrt{(1 - P)/(PN)}$ | independent draws, finite variance |
| Importance sampling | $\mathbb E_\pi[h] = \mathbb E_q[wh]$; best $q \propto \lvert h\rvert\pi$ | $q$ covers $h\pi$ |
| Effective sample size | $(\sum w)^2/\sum w^2$; Gaussian case $(\sqrt{2s^2 - 1}/s^2)^D$ | finite $\mathbb E_q[w^2]$; generic integrand |
| Metropolis–Hastings | $\alpha = \min\big(1, \pi(x')q(x \mid x')/\pi(x)q(x' \mid x)\big)$ gives detailed balance | irreducible, aperiodic chain for convergence |
| Gibbs | full-conditional proposals have $\alpha = 1$ | conditionals that can be sampled |
| Chain error | $N_\text{eff} = N/\tau_\text{int}$, $\tau_\text{int} = 1 + 2\sum\rho_t$ | stationarity |
| Leapfrog | volume-preserving; $\Phi^{-1} = R\Phi R$; energy error $O(\varepsilon^2)$; stable iff $\varepsilon\omega < 2$ | differentiable $U$ |
| HMC | accept with $\min(1, e^{-\Delta H})$: no Jacobian, no proposal ratio | the two leapfrog properties |

- Monte Carlo and importance sampling: Robert & Casella, *Monte Carlo Statistical Methods* (2nd ed.), the chapters on Monte Carlo integration; Murphy, *Probabilistic Machine Learning: Advanced Topics*, chapter 11.
- Metropolis–Hastings, Gibbs, HMC: Murphy, *Advanced Topics*, chapter 12; Gelman et al., *Bayesian Data Analysis* (3rd ed.), chapters 11 and 12. Optimal acceptance of the random walk: Roberts, Gelman & Gilks, Annals of Applied Probability 7 (1997).
- Hamiltonian Monte Carlo, its geometry and its diagnostics: Betancourt, *A conceptual introduction to Hamiltonian Monte Carlo* (arXiv:1701.02434); Neal, "MCMC using Hamiltonian dynamics", in *Handbook of Markov Chain Monte Carlo* (2011). NUTS: Hoffman & Gelman, Journal of Machine Learning Research 15 (2014).
- $\hat R$ and effective sample size as implemented in ArviZ: Vehtari, Gelman, Simpson, Carpenter & Bürkner, Bayesian Analysis 16 (2021); the truncation rule: Geyer, Statistical Science 7 (1992).
- Centred and non-centred forms: Papaspiliopoulos, Roberts & Sköld, Statistical Science 22 (2007).
- Numbers of this week: `tests/test_solutions.py` (analytic and grid values) and `tests/test_lab.py` (values quoted from the lab) in this folder.
