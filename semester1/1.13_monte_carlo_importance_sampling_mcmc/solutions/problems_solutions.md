# Solutions — Week 1.13

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`; values quoted from the lab are checked by `tests/test_lab.py`.

---

## W. The *Why?* prompts

**Section 3.** The effective sample size $(\sum w)^2/\sum w^2$ describes the weights alone. It is the answer to: if this weighted sample were used in place of a sample from $\pi$, for an integrand chosen without regard to the weights, how many independent draws would it be worth? For that purpose the shifted proposal is nearly useless: its draws sit 3.4 standard deviations from where $\pi$ has its mass, and a draw near the origin carries a weight $e^{\beta^2} \approx 10^5$ times that of a draw at the proposal's centre. The variance of one particular estimate depends on $w\,h$. Here $h$ is the indicator of the failure region, which is exactly where the proposal was centred: the indicator discards the draws on the safe side, which are the ones with the large weights, and on the failure side the weights are small and vary by a modest factor. Both statements are correct; they are about different integrands. The optimal proposal for $h$ is proportional to $\lvert h\rvert\pi$, which is the worst possible proposal for any integrand supported where $h$ vanishes. Use $N_\text{eff}$ of the weights when the sample will serve many expectations, as a posterior sample does; use the standard error of $w\,h$ when there is one integrand.

**Section 6.** The exact flow conserves $H$; the leapfrog trajectory does not. Its energy error is $O(\varepsilon^2)$, so without the test the chain would sample a distribution that differs from $\bar\pi$ at that order, and the error would be invisible in the output. The accept–reject step removes the bias completely for any $\varepsilon$ at which the integrator is stable, and turns the discretisation error into a rejection rate, which is visible. That the correction is as simple as $\min(1, e^{-\Delta H})$ rests on the two properties of the integrator: the proposal is a volume-preserving involution. Explicit Euler has neither. It expands phase-space volume at every step, so a correct acceptance ratio would need the Jacobian determinant of the whole trajectory; and it is not reversible under a momentum flip, so the reverse of a proposed move is never proposed and detailed balance cannot be arranged by any acceptance rule of this kind. Keeping $\min(1, e^{-\Delta H})$ regardless would give a chain whose stationary distribution is not $\bar\pi$. Separately, Euler's energy grows at every step, so long trajectories would be rejected almost always.

---

## P1

(a) $\mathbf c = 0.005 \times (62.62, -61.72) = (0.3131, -0.3086)$; $u(F) = 0.4396$; $\beta = 1.5/0.4396 = 3.412$; $P = \Phi(-3.412) = 3.22 \times 10^{-4}$.

(b) $\sqrt{(1 - P)/(PN)} = \sqrt{3104/10^4} = 0.557$. No hit: $(1 - P)^{N} = e^{-3.22} = 0.040$. For 10 %: $N = 3104/0.01 = 3.1 \times 10^5$.

(c) $w = p(\mathbf z)/q(\mathbf z) = \exp\big(-\tfrac12\lVert\mathbf z\rVert^2 + \tfrac12\lVert\mathbf z - \mathbf z^\ast\rVert^2\big) = \exp\big(-\mathbf z^\top\mathbf z^\ast + \tfrac12\beta^2\big)$. With $t$ the component of $\mathbf z$ along $\mathbf z^\ast$, failure is $t > \beta$ and $w = e^{-\beta t + \beta^2/2}$. Then $\mathbb E_q[w^2\mathbb 1_A] = \mathbb E_p[w\,\mathbb 1_A] = \int_\beta^\infty e^{-\beta t + \beta^2/2}\phi(t)\,dt$. Completing the square, $-\beta t - \tfrac12t^2 = -\tfrac12(t + \beta)^2 + \tfrac12\beta^2$, so the integral is $e^{\beta^2}\int_\beta^\infty\phi(t + \beta)\,dt = e^{\beta^2}\Phi(-2\beta)$. Relative variance per draw: $e^{\beta^2}\Phi(-2\beta)/P^2 - 1 = 1.14 \times 10^5 \times 4.41 \times 10^{-12}/(3.22 \times 10^{-4})^2 - 1 = 3.84$. For 10 %: $N = 384$. The variance has fallen by $3104/3.84 = 807$.

(d) The same integral over all $t$: $\mathbb E_q[w^2] = e^{\beta^2} = 1.14 \times 10^5$, and since $\mathbb E_q[w] = 1$ the fraction is $e^{-\beta^2} = 8.8 \times 10^{-6}$. Of ten thousand draws, fewer than one is "effective" for a generic integrand, and the estimate of this particular probability is good to 2 %.

## P2

(a) For $x \ne x'$, $K(x, x') = q(x' \mid x)\alpha(x, x')$ and

$$\pi(x)K(x, x') = \pi(x)q(x' \mid x)\min\Big(1, \frac{\pi(x')q(x \mid x')}{\pi(x)q(x' \mid x)}\Big) = \min\big(\pi(x)q(x' \mid x),\ \pi(x')q(x \mid x')\big) .$$

The right-hand side is unchanged when $x$ and $x'$ are exchanged, so $\pi(x)K(x, x') = \pi(x')K(x', x)$. The rejection part of the kernel moves nothing and satisfies the condition trivially. Integrating over $x$: $\int\pi(x)K(x, x')\,dx = \pi(x')\int K(x', x)\,dx = \pi(x')$, because a kernel integrates to 1 over its second argument.

(b) The proposal changes only coordinate $k$: $q(x' \mid x) = \pi(x_k' \mid x_{-k})$, $x'_{-k} = x_{-k}$. Then $\pi(x')\,q(x \mid x') = \pi(x_{-k})\pi(x_k' \mid x_{-k})\,\pi(x_k \mid x_{-k})$ and $\pi(x)\,q(x' \mid x) = \pi(x_{-k})\pi(x_k \mid x_{-k})\,\pi(x_k' \mid x_{-k})$: the ratio is 1 and $\alpha = 1$.

(c) $\dfrac{\pi(x')q(x)}{\pi(x)q(x')} = \dfrac{w(x')}{w(x)}$. At a point of very large weight almost every proposal has a smaller weight and is accepted with probability $w(x')/w(x) \ll 1$: the chain sits there for a long time. That is how the chain gives the point its due share, and it is the Markov-chain form of one draw dominating an importance sample. If $w$ is unbounded (proposal tails lighter than the target's) the waiting times have no finite scale and the chain does not converge geometrically.

(d) $K_{12} = \tfrac12\min(1, 1.5) = \tfrac12$, $K_{13} = \tfrac12$, $K_{11} = 0$; $K_{21} = \tfrac12 \times \tfrac23 = \tfrac13$, $K_{23} = \tfrac12$, $K_{22} = \tfrac16$; $K_{31} = \tfrac12 \times 0.4 = 0.2$, $K_{32} = \tfrac12 \times 0.6 = 0.3$, $K_{33} = 0.5$.

$$K = \begin{pmatrix} 0 & 1/2 & 1/2 \\ 1/3 & 1/6 & 1/2 \\ 1/5 & 3/10 & 1/2\end{pmatrix}, \qquad \pi K = (0.1 + 0.1,\ 0.1 + 0.05 + 0.15,\ 0.1 + 0.15 + 0.25) = (0.2, 0.3, 0.5) .$$

Detailed balance for the pair (1, 2): $\pi_1K_{12} = 0.2 \times 0.5 = 0.1 = 0.3 \times \tfrac13 = \pi_2K_{21}$. In state 3 the chain stays put half the time. The eigenvalues of $K$ are $1$, $0$ and $-\tfrac13$: the chain forgets its start at the rate $3^{-t}$.

## P3

(a) $w = \pi/q = s^D\exp\big(-\tfrac12\lVert x\rVert^2(1 - s^{-2})\big)$ and $\mathbb E_q[w^2] = \int\pi^2/q\,dx$, which factorises over coordinates. In one dimension, $\pi^2/q = \dfrac{s}{\sqrt{2\pi}}\exp\big(-x^2(1 - \tfrac{1}{2s^2})\big)$. The integral converges iff $1 - \tfrac{1}{2s^2} > 0$, and then equals $\dfrac{s}{\sqrt{2\pi}}\sqrt{\dfrac{\pi}{1 - 1/(2s^2)}} = \dfrac{s}{\sqrt{2 - 1/s^2}} = \dfrac{s^2}{\sqrt{2s^2 - 1}}$. Since $\mathbb E_q[w] = 1$, $N_\text{eff}/N \to (\sqrt{2s^2 - 1}/s^2)^D$.

(b) $s = 1.2$: $\sqrt{1.88}/1.44 = 0.952$; to the tenth power 0.613; to the hundredth 0.0074. $s = 2$: $\sqrt7/4 = 0.661$. $s = 0.8$: $\sqrt{0.28}/0.64 = 0.827$.

(c) $s^2 = 0.36 < \tfrac12$: the weights have infinite variance, the limiting $N_\text{eff}/N$ is zero, and no central limit theorem protects the estimate. The 390 is the second moment of the weights that happened to be drawn; the draws that would make it large are tail draws, which a narrow proposal almost never produces. Most runs therefore miss the tails of the target and give a second moment that is too small (three runs in four, in the lab); occasionally one tail draw with a huge weight overshoots.

(d) With $v = s^2$, $\log(N_\text{eff}/N) = D\big[\tfrac12\log(2v - 1) - \log v\big] \approx -\tfrac12D(v - 1)^2$: the first derivative vanishes at $v = 1$ and the second is $-1$. Setting this to $\log\tfrac12$: $v - 1 = \sqrt{2\ln2/D} = 1.18/\sqrt D$. For $D = 100$: $s^2 = 1.118$, $s = 1.057$. A proposal 6 % too wide in each direction loses half the sample (the exact value at that $s$ is 0.57; the cubic term helps a little). Importance sampling in high dimension needs the proposal's scale right to order $D^{-1/2}$ in every direction.

## P4

(a) The step is kick–drift–kick: $p_{1/2} = p - \tfrac\varepsilon2\nabla U(x)$; $x' = x + \varepsilon M^{-1}p_{1/2}$; $p' = p_{1/2} - \tfrac\varepsilon2\nabla U(x')$.

*Volume.* The Jacobian of a kick with respect to $(x, p)$ is $\begin{pmatrix} I & 0 \\ -\tfrac\varepsilon2\nabla^2U & I\end{pmatrix}$ and that of the drift is $\begin{pmatrix} I & \varepsilon M^{-1} \\ 0 & I\end{pmatrix}$. Each is block triangular with unit diagonal blocks: determinant 1. By the chain rule the Jacobian of the step is the product of the three, and its determinant is 1. No property of $U$ beyond differentiability was used, and $\varepsilon$ is arbitrary.

*Reversibility.* Start from $(x', -p')$ and apply the step. Kick: $-p' - \tfrac\varepsilon2\nabla U(x') = -p_{1/2}$ (third equation). Drift: $x' - \varepsilon M^{-1}p_{1/2} = x$ (second). Kick: $-p_{1/2} - \tfrac\varepsilon2\nabla U(x) = -p$ (first). So $\Phi_\varepsilon(x', -p') = (x, -p)$, that is $\Phi_\varepsilon R\,\Phi_\varepsilon = R$, or $\Phi_\varepsilon^{-1} = R\,\Phi_\varepsilon R$.

The symmetry of the step is what makes the reversed sequence the same sequence: the three equations are undone in reverse order, and kick–drift–kick reversed is again kick–drift–kick. For the unsymmetric kick–drift (symplectic Euler) volume is still preserved but the reverse of a step is drift–kick, a different map. The gradient at $x'$ used in the last kick is the one the reversed step uses in its first; that is also why a trajectory of $L$ steps costs $L + 1$ gradients and not $2L$.

(b) $x' = (1 - \tfrac12\varepsilon^2\omega^2)x + \varepsilon p$ and $p' = -\varepsilon\omega^2(1 - \tfrac14\varepsilon^2\omega^2)x + (1 - \tfrac12\varepsilon^2\omega^2)p$. With $a = \varepsilon^2\omega^2$: determinant $(1 - \tfrac a2)^2 + a(1 - \tfrac a4) = 1$; trace $2 - a$. The eigenvalues satisfy $\lambda^2 - (2 - a)\lambda + 1 = 0$: their product is 1. For $(2 - a)^2 < 4$, that is $0 < a < 4$ or $\varepsilon\omega < 2$, they are a complex-conjugate pair of modulus 1, the step is a rotation in suitable coordinates, and the iteration stays bounded. For $a > 4$ they are real, one of modulus greater than 1, and the iteration diverges exponentially. At $a = 4$ exactly the matrix is $\begin{pmatrix} -1 & \varepsilon \\ 0 & -1\end{pmatrix}$, a double eigenvalue $-1$ with one eigenvector, and the iteration grows linearly: the bound is strict.

(c) Euler: $\begin{pmatrix} 1 & \varepsilon \\ -\varepsilon\omega^2 & 1\end{pmatrix}$, determinant $1 + \varepsilon^2\omega^2 > 1$, eigenvalues $1 \pm i\varepsilon\omega$ of modulus $\sqrt{1 + \varepsilon^2\omega^2}$. The energy is multiplied by exactly $1 + \varepsilon^2\omega^2$ at every step: $\tfrac12\omega^2(x + \varepsilon p)^2 + \tfrac12(p - \varepsilon\omega^2x)^2 = (1 + \varepsilon^2\omega^2)\big(\tfrac12\omega^2x^2 + \tfrac12p^2\big)$. It is unstable for every step size and expands volume at the same rate.

(d) $\nabla^2U = \begin{pmatrix} 1 + \big[(2bx_1)^2 - 2b\,(x_2 - b(x_1^2 - 1))\big]/s^2 & -2bx_1/s^2 \\ -2bx_1/s^2 & 1/s^2\end{pmatrix}$, and on the ridge the bracket reduces to $(2bx_1)^2$: $\begin{pmatrix} 1 + 16x_1^2 & -8x_1 \\ -8x_1 & 4\end{pmatrix}$. Its determinant is 4 for every $x_1$, and its trace is $5 + 16x_1^2$.

- $x_1 = 0$: eigenvalues 1 and 4; $\omega = 2$; $\varepsilon < 1$.
- $x_1 = 2$: trace 69, determinant 4, largest eigenvalue 68.9; $\omega = 8.30$; $\varepsilon < 0.241$.

The admissible step falls by a factor of four between the centre and two standard deviations out. A step tuned in the centre diverges in the arms.

## P5

(a) $\tau_\text{int} = 1 + 2\sum_{t \ge 1}\rho^t = 1 + \dfrac{2\rho}{1 - \rho} = \dfrac{1 + \rho}{1 - \rho}$.

(b) $x_2^{(t+1)} = r\,x_1^{(t)} + \sqrt{1 - r^2}\,\xi$ and $x_1^{(t+1)} = r\,x_2^{(t+1)} + \sqrt{1 - r^2}\,\xi'$, so $x_1^{(t+1)} = r^2x_1^{(t)} + \text{noise}$: an autoregression with coefficient $r^2$. $N_\text{eff}/N = (1 - r^2)/(1 + r^2)$: for $r = -0.892$, $r^2 = 0.796$ and the fraction is 0.114; for $r = -0.99$ it is 0.010. Coordinate-wise updates crawl along a ridge that is not aligned with the axes.

(c) Monte Carlo standard error $0.97/\sqrt{447} = 0.046$. The difference from the grid is $0.028$, or 0.6 standard errors: compatible. For $\pm 0.01$: $N_\text{eff} = (0.97/0.01)^2 \approx 9400$, twenty times more. The posterior standard deviation is 0.94, so quoting the mean to 0.05 is already more than the problem deserves.

(d) The means have average 0 and sample variance $(0.09 + 0.01 + 0 + 0.04)/3 = 0.0467 = B/n$. For long chains $\hat R = \sqrt{1 + 0.0467} = 1.023$. Independent draws would give chain means with variance $W/n$, so the scatter corresponds to $n = 1/0.0467 \approx 21$ independent draws per chain, 86 in all. An $\hat R$ of 1.02 is not "nearly 1": it says each chain is worth about twenty draws.

## P6

(a) Centred: $U = \theta^2/2\tau^2 + (y - \theta)^2/2s^2 + \dots$, curvature $1/\tau^2 + 1/s^2$. At $\tau = 0.25$: $16 + 25 = 41$, step below $2/\sqrt{41} = 0.312$. At $\tau = 0.01$: $10\,000 + 25$, step below 0.020. Factor 15.6.

(b) Non-centred: $U = z^2/2 + (y - \tau z)^2/2s^2 + \dots$, curvature $1 + \tau^2/s^2$. At $\tau = 0.25$: 2.56, step below 1.25. At $\tau = 0.01$: 1.0025, step below 2.00. Factor 1.6.

(c) $s = 0.01$. Centred: $16 + 10^4$ and $2 \times 10^4$, steps 0.0200 and 0.0141, factor 1.4. Non-centred: $1 + 625 = 626$ and 2, steps 0.080 and 1.41, factor 17.7.

With weak data ($s$ comparable with or larger than $\tau$) the prior term $1/\tau^2$ dominates the centred curvature and varies over orders of magnitude with $\tau$: choose the non-centred form. With precise data the likelihood term dominates: in the centred form it is the constant $1/s^2$, in the non-centred form it is $\tau^2/s^2$, which now carries the variation: choose the centred form. What decides is the ratio $\tau/s_j$ over the range of $\tau$ the posterior allows, which is a property of the data. If that range straddles $s_j$, neither form is uniform, and integrating $\theta$ out removes the problem (lab, Part B).

---

## C1

The fraction $\hat p$ of the $N$ trials below the true quantile $q_p$ is a binomial proportion with standard deviation $\sqrt{p(1 - p)/N}$ (Week 1.2). The sample quantile is where the empirical distribution function reaches $p$; near $q_p$ that function has slope $f(q_p)$, the density, so an error $\delta$ in $\hat p$ moves the sample quantile by $-\delta/f(q_p)$ (the delta method of Week 1.3). The standard error of a sample quantile is therefore $\sqrt{p(1 - p)/N}/f(q_p)$. For a normal output at $p = 0.975$, $f = \phi(1.96)/\sigma = 0.0584/\sigma$, so the standard error is $\sqrt{0.025 \times 0.975}/0.0584 \times \sigma/\sqrt N = 2.67\,\sigma/\sqrt N$. For $0.01\sigma$: $N = 267^2 \approx 71\,000$. The mean needs $N = 10^4$ for the same precision: a tail quantile costs seven times more, because only 2.5 % of the draws fall beyond it. It is why a Monte Carlo evaluation of a coverage interval is run with far more trials than an evaluation of the estimate alone: the GUM's Monte Carlo supplement (JCGM 101) works with the order of $10^6$.

## C2

Bernstein–von Mises (Week 1.9) needs, among other things, a true parameter in the interior of the parameter space and a likelihood that identifies it. (i) *Interior.* The true $F = 1.5$ is 1.35 linearised standard deviations from the boundary $F = 0$; a Gaussian centred there would put 8.8 % of its mass at negative values. The posterior is a truncated distribution: skewed, with its mean (1.69) above its mode, and the truncation feeds back into $d$. More pixel-frames do not move the boundary further away in these units, because (ii) *identification* fails too: two radiances cannot determine $d$, $F$ and the reflected radiance. The width of the posterior of $F$ is $\lvert\partial F/\partial d\rvert$ times the prior width of $d$, 1.02, at any noise level; the prior never washes out. The linearised Gaussian was a good proposal for the shape of the ridge, not because the posterior is asymptotically normal, and the importance weights did the rest: they zeroed the 9 % of draws beyond the boundary.

## C3

Since $p(\theta \mid y) \propto p(\theta \mid y_{-j})\,p(y_j \mid \theta)$, we have $p(\theta \mid y_{-j}) = \dfrac{p(\theta \mid y)/p(y_j \mid \theta)}{\int p(\theta \mid y)/p(y_j \mid \theta)\,d\theta}$ and

$$p(y_j \mid y_{-j}) = \int p(y_j \mid \theta)\,p(\theta \mid y_{-j})\,d\theta = \frac{\int p(\theta \mid y)\,d\theta}{\int p(\theta \mid y)/p(y_j \mid \theta)\,d\theta} = \frac{1}{\mathbb E_\text{post}\big[1/p(y_j \mid \theta)\big]} .$$

This is self-normalised importance sampling from the full posterior to the leave-one-out posterior, with $w \propto 1/p(y_j \mid \theta) \propto \exp\big((y_j - \theta_j)^2/2s_j^2\big)$. Then $w^2 \propto \exp\big((y_j - \theta_j)^2/s_j^2\big)$, and its integral against a normal density of variance $v$ converges iff $1/s_j^2 < 1/(2v)$, that is $v < s_j^2/2$. With $v = (1 - B_j)s_j^2$ the condition is $B_j > \tfrac12$, or $s_j > \tau$: the session must be noisier than the between-session spread. For $\tau = 0.15$ the shrinkage factors are 0.31, 0.31, 0.50, 0.50, 0.64, 0.64, 0.80, 0.80: the four sessions with $s_j \ge 0.20$ are safe, the two at 0.15 sit exactly on the boundary (infinite variance), and the two most precise sessions are not safe. The proposal (the full posterior) is narrower than the target (the posterior without session $j$) exactly when session $j$ is influential: the light-tail failure of section 3, and the reason the largest weights are smoothed in practice.
