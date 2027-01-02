# Solutions — Week 3.10

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** You need the constant $C$, the part of the loss that no network can remove. In the lab it is 4.34, so that network would be at the optimum and a larger one would change nothing. In a real problem $C$ is unknown, because it depends on the data distribution. Three substitutes: compare losses of models of different size on the same held-out draws, where $C$ cancels; compute $C$ on a synthetic target of similar shape; or judge the samples and densities instead of the loss.

**Section 6.** Both losses contain the same constant $C' = 2.162$. The errors are $2.258 - 2.162 = 0.096$ and $2.166 - 2.162 = 0.004$: a factor of 25, where the ratio of the losses is 1.04. In the difference of the two losses the constant cancels, $2.258 - 2.166 = 0.092 = 0.096 - 0.004$. So differences rank models, and ratios mean nothing unless the floor is known.

---

## P1

(a) Mean $0.5 \times 0.8 = 0.40$. Variance $0.25 \times 0.16 + 0.25 = 0.04 + 0.25 = 0.29$.

(b) Slope $(0.08 - 0.5)/0.29 = -1.448$. $u_{0.5}(0.4) = m = 0.80$. $u_{0.5}(0.9) = 0.80 - 1.448 \times 0.5 = 0.076$: a point that is already close to the data hardly moves.

(c) The slope is $\tfrac12\,d\log V_t/dt$, with $V_0 = 1$, $V_1 = s_z^2$; the integral is $\log s_z = \log 0.4 = -0.916$. The density is $e^{0.916} = 2.5$ times the base density at the start, as for the linear map $x = m + s_zu$.

(d) Floor $\pi \times 0.4/2 = 0.628$; excess $0.70 - 0.628 = 0.072$; rms velocity error $\sqrt{0.072} = 0.27$.

## P2

(a) Let $g = \nabla_{\tilde x}\log p(\tilde x \mid z) = -\varepsilon/\sigma$. Because $\sigma > 0$ the normal kernel is smooth and the gradient passes under the integral:

$$\nabla\log p_\sigma(\tilde x) = \frac{1}{p_\sigma(\tilde x)}\int g\,p(\tilde x \mid z)\,p_\text{data}(z)\,dz = \mathbb E[g \mid \tilde x] =: \bar g(\tilde x).$$

Expand $\lVert s - g\rVert^2 = \lVert s - \bar g\rVert^2 + 2\langle s - \bar g, \bar g - g\rangle + \lVert\bar g - g\rVert^2$. Conditional on $\tilde x$ the factor $s - \bar g$ is fixed and $\mathbb E[\bar g - g \mid \tilde x] = 0$, so the middle term has expectation zero; finite second moments of $s$ and $g$ make the expectation exist. Half the expectation of the first term is $J_\text E$, and $C = \tfrac12\mathbb E\lVert g - \bar g\rVert^2 = \tfrac12\mathbb E\operatorname{tr}\mathrm{Cov}[g \mid \tilde x]$ does not contain $s$.

(b) $s = \bar g = \nabla\log p_\sigma$, where $J_\text E = 0$. The minimum is $C$.

(c) $\tilde x \sim \mathcal N(0, 0.25)$, score $-\tilde x/0.25$. $C = \tfrac12\big(1/\sigma^2 - 1/(s_z^2 + \sigma^2)\big) = \tfrac12(11.111 - 4) = 3.556$. For $s = 0$: $J_\text E = \tfrac12\mathbb E[\tilde x^2]/0.25^2 = \tfrac12 \times 4 = 2$, and $J_\text D = \tfrac12\mathbb E[\varepsilon^2]/\sigma^2 = 5.556 = 2 + 3.556$.

(d) Replace $g$ by $u_t(x_t \mid z) = z - \varepsilon$ and $\bar g$ by $u_t(x_t) = \mathbb E[z - \varepsilon \mid x_t]$. The expansion and the vanishing cross term are the same for each $t$; average over $t$. What is needed in addition is that $u_t$ generates $p_t$, which follows from the linearity of the continuity equation in $p\,u$ (notes, section 6a).

## P3

(a) The cross term is $-\mathbb E\langle s, \nabla\log p\rangle = -\int\langle s, \nabla p\rangle\,dx = \int p\,\nabla\cdot s\,dx$, if the flux $p\,s$ through a large sphere vanishes. The term $\tfrac12\mathbb E\lVert\nabla\log p\rVert^2$ does not depend on $s$.

(b) The objective is $\tfrac12V/v^2 - 1/v$. Its derivative $-V/v^3 + 1/v^2$ vanishes at $v = V$: the variance.

(c) Inside the interval the density is constant, so the true score is 0 and the right answer is $a = 0$: the explicit loss is $\tfrac12a^2\,\mathbb E[x^2] = a^2/6$. The formula gives $\mathbb E[\tfrac12a^2x^2 - a] = a^2/6 - a$, minimal at $a = 3$ with the value $-1.5$. The difference $-a$ is not a constant: it is the boundary term $[p\,s]_0^1 = s(1) - s(0) = -a$ that the integration by parts has dropped. A density with an edge, such as a uniform prior, violates the boundary condition and cannot be fitted this way. Denoising avoids the problem, because $p_\sigma$ has no edge.

## P4

(a) $T$ is increasing, $A = (-\infty, a]$, so $A' = (-\infty, \Phi^{-1}(q_A)]$. The preimage of the gap $(a, a + w)$ is an interval starting at $\Phi^{-1}(q_A)$ whose length $\ell$ satisfies $w \le L\ell$. Its probability is $\Phi(\Phi^{-1}(q_A) + \ell) - q_A$, which increases with $\ell \ge w/L$.

(b) $L = 14$: $\Phi(1/14) - 0.5 = 2.85\,\%$. $L = 500$: 0.080 %. For 0.1 %: $1/L \le \Phi^{-1}(0.501) = 0.00251$, $L \ge 399$.

(c) $q(T(u))\,T'(u) = \varphi(u)$ is Result 1. With $\varphi(0) = 0.399$ and $q = 10^{-4}$ the slope is 3989.

(d) Do not report the probability of an intermediate reflectance (or anything conditional on it), since at least 2.85 % of the draws are there by construction. Give the model the class as a discrete variable, with one flow per class: each flow then has a connected target.

## P5

(a) Backwards in $\tau$, with $db = \beta\,\lvert d\tau\rvert$: $dx = \big[\tfrac12x + \tfrac{1 + \lambda^2}{2}\gamma s(x)\big]db + \lambda\,dw_b = \tfrac12\big(1 - (1 + \lambda^2)\gamma\big)x\,db + \lambda\,dw_b$. For a linear equation $dx = ax\,db + \lambda\,dw_b$, Itô's formula for $x^2$ gives $dV/db = 2aV + \lambda^2$.

(b) $\lambda = 0$: $V = e^{(1 - \gamma)b}$. $\lambda = 1$: $V = V_\infty + (1 - V_\infty)e^{-(2\gamma - 1)b}$ with $V_\infty = 1/(2\gamma - 1)$. At $b = 10.05$:

| | $\gamma = 0.8$ | $\gamma = 1.1$ |
|---|---|---|
| ODE | $\sqrt{e^{2.01}} = 2.73$ | $\sqrt{e^{-1.005}} = 0.61$ |
| SDE | $\sqrt{1.665} = 1.29$ | $\sqrt{0.833} = 0.91$ |

(c) $\lambda^2/\big((1 + \lambda^2)\gamma - 1\big) \to 1/\gamma$. This is the variance of the density proportional to $p^\gamma$, whose score is $\gamma s$. Strong noise makes the sampler a Langevin sampler, which forgets its start and samples the density that the supplied score belongs to.

(d) If they disagree, the score (or the step size) is wrong. If they agree, both may still be wrong: agreement is necessary, not sufficient.

## P6

(a) Given $z$ and $\varepsilon$, $\dot x = \dot\alpha z + \dot\sigma\varepsilon = \dot\alpha(x - \sigma\varepsilon)/\alpha + \dot\sigma\varepsilon = \frac{\dot\alpha}{\alpha}x + \big(\dot\sigma - \frac{\dot\alpha\sigma}{\alpha}\big)\varepsilon$. Take the expectation given $x$ and insert $\mathbb E[\varepsilon \mid x] = -\sigma s$.

(b) $\dot\alpha/\alpha = -\tfrac12\beta$; $\sigma\dot\sigma = -\alpha\dot\alpha = \tfrac12\beta\alpha^2$. The factor of $s$ is $-\tfrac12\beta\sigma^2 - \tfrac12\beta\alpha^2 = -\tfrac12\beta$. With $f = -\tfrac12\beta x$, $g^2 = \beta$ this is $f - \tfrac12g^2s$.

(c) $\dot\alpha = 1$, $\dot\sigma = -1$: $(1 - t)^2/t + (1 - t) = (1 - t)/t$. Values 9, 1, 0.111. Solving for the score, $\delta s = \frac{t}{1 - t}\,\delta v$: the error is small near the noise end ($t \to 0$) and is amplified near the data end, by a factor 9 at $t = 0.9$.

## C1

First case: the weight is $1/(1 - \delta)$ on the share $1 - \delta$ of draws from $p$, and 0 on the rest. $N_\text{eff}/N = (1 - \delta)^2(1 - \delta)^{-2}\big/\big((1 - \delta)(1 - \delta)^{-2}\big) = 1 - \delta = 95\,\%$, and the reweighted sample is exactly distributed as $p$. Second case: $p/q = 0.554$ for every draw. The weights are constant, $N_\text{eff}/N = 100\,\%$, and the reweighted probability of the sunlit mode is 1 instead of 0.554. The effective sample size detects excess mass and is blind to missing mass. It must be accompanied by a check in the other direction: does $q$ give reasonable density to values that are known to be possible, such as the true values of simulated replicates? (This is Week 1.13's warning about proposals, seen from a trained model.)

## C2

Given $U$, the share of draws below the true value is $\delta + (1 - \delta)U$, with $U$ uniform. So $P(\text{rank} < 0.1) = P\big(U < (0.1 - \delta)/(1 - \delta)\big) = 0.09/0.99 = 0.0909$. The deficit is 0.0091. Three standard errors: $3 \times 0.3/\sqrt N = 0.0091$ gives $N \approx 9800$. With 1000 replicates the standard error is 0.0095 and the deficit is one standard error, which is what the lab found: no rejection.

## C3

$\mathbb E_p[\log p - \log q] = \mathrm{KL}(p\,\|\,q) = \mathbb H[q] - \mathbb H[p]$, because $\log q$ is quadratic and $q$ shares the first two moments of $p$, so that $-\mathbb E_p\log q = \mathbb H[q]$. The loss is 1.526 nats, 6.5 times that of the small, leaking flow and about 150 times that of the large one. By Week 1.14 no other normal does better under $\mathrm{KL}(p\,\|\,\cdot)$. The mean vector itself, $(1.244, 0.332)$, lies where the posterior density is practically zero. Report the two classes: weight, mean and covariance of each (here this is the complete posterior), and say that the class was not observed.
