# Solutions — Week 3.12

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The likelihood of one measurement involves the function at one state only. For every candidate $\mathbf x$ the question is how probable $\mathbf y$ is if the state were $\mathbf x$, and for that the distribution of the single value $\mathbf f(\mathbf x)$ is all that matters; the values at other states integrate to one. With two pixels at $\mathbf x_1$, $\mathbf x_2$ the likelihood involves the pair $\big(\mathbf f(\mathbf x_1), \mathbf f(\mathbf x_2)\big)$, whose errors are correlated through $S_\text{em}(\mathbf x_1, \mathbf x_2)$. Integrating separately replaces the joint distribution by the product of its marginals and treats one error as two independent ones. Each pixel's posterior remains right; any statement that combines them, a mean or a difference, does not.

**Section 7.** It excludes the first: if the residual is small on a grid that resolves its variation, it is small everywhere, and the integral in the bound is small. It excludes nothing else. The boundary error is not in the residual, a wrong coefficient is used in the check as in the training, stability is a property of the equation, and $\sigma_f$ remains an assumption. The check is a test of the optimisation, like the held-out simulations of Week 2.6 are a test of the inversion.

---

## P1

(a) $0.030 \times \sqrt{1.667^2 + 0.667^2} = 0.030 \times 1.795 = 0.0539$. Total $\sqrt{0.0636^2 + 0.0539^2} = 0.0834$.

(b) $2\Phi(1.96 \times 0.0636/0.0834) - 1 = 0.865$.

(c) Noise $0.00636$; emulator $0.0539$; total $0.0542$. As independent pixels: $0.0834/10 = 0.0083$, a factor 6.5 too small.

(d) $0.030 \times (1.667 - 0.667) = 0.030$. The estimate does not change in any case: two bands, two unknowns and a flat prior give $G = K^{-1}$ whatever $C$ is. Only the uncertainty changes.

## P2

(a) Assumptions: additive normal noise with covariance $S_\epsilon$; given the runs, $\mathbf f(\mathbf x) \sim \mathcal N(\mathbf m(\mathbf x), S_\text{em}(\mathbf x))$ for every $\mathbf x$; state, noise and function independent given the runs; one pixel. Given $\mathbf x$, $\mathbf y = \mathbf u + \boldsymbol\epsilon$ with $\mathbf u = \mathbf f(\mathbf x)$ normal: the sum has mean $\mathbf m(\mathbf x)$ and covariance $S_\epsilon + S_\text{em}(\mathbf x)$. Bayes' rule with the prior of $\mathbf x$ gives the claim. In $-2\log p$ the term $\log\lvert C(\mathbf x)\rvert$ appears and depends on $\mathbf x$.

(b) $\hat{\mathbf x} - \mathbf x = (GK - I)(\mathbf x - \mathbf x_a) + G\mathbf e_\text{em} + G\boldsymbol\epsilon$, so $P(G) = (GK - I)S_a(GK - I)^\top + GCG^\top$. Expand, with $M = KS_aK^\top + C$: $P(G) = S_a - GKS_a - S_aK^\top G^\top + GMG^\top$. With $G_\ast = S_aK^\top M^{-1}$, $GKS_a = GMG_\ast^\top$, and therefore $P(G) = (G - G_\ast)M(G - G_\ast)^\top + S_a - G_\ast MG_\ast^\top$. The first term is positive semi-definite and zero at $G_\ast$. The rest is $(I - G_\ast K)S_a = \hat S$.

(c) $P(G_\text{n}) = \big[(G_\text{n}K - I)S_a(G_\text{n}K - I)^\top + G_\text{n}S_\epsilon G_\text{n}^\top\big] + G_\text{n}S_\text{em}G_\text{n}^\top$. The bracket is the error covariance of a retrieval that is optimal for noise $S_\epsilon$ alone, hence $\hat S_\text{n}$.

(d) $\partial_k(\mathbf e^\top C^{-1}\mathbf e) = -2(\partial_k\mathbf m)^\top C^{-1}\mathbf e - \mathbf e^\top C^{-1}(\partial_kC)C^{-1}\mathbf e$. At the truth $\mathbb E[\mathbf e] = 0$ and $\mathbb E[\mathbf e\mathbf e^\top] = C$, so the mean is $-\operatorname{tr}(C^{-1}\partial_kC) = -t_k$, and $\partial_k\log\lvert C\rvert = t_k$ cancels it. At the minimiser of $J$, $\nabla(J - \log\lvert C\rvert) = -\mathbf t$. With the Hessian $2\hat S^{-1}$, one Newton step is $\tfrac12\hat S\mathbf t$. Since $\mathbf t^\top\hat S\mathbf t > 0$, the step goes, to first order, towards larger $\log\lvert C\rvert$.

## P3

(a) Inverse noise variances 1111 and 400: weights 0.735 and 0.265. Stated: $1511^{-1/2} = 0.0257$. Actual variances: $0.0009 + 0.0036 = 0.0045$ and $0.0025$; $\sqrt{0.735^2 \times 0.0045 + 0.265^2 \times 0.0025} = 0.0511$.

(b) Inverse variances 222 and 400: weights 0.357 and 0.643; standard deviation $622^{-1/2} = 0.0401$.

(c) It replaces the wrong statement 0.0257 by the right one, 0.0511, for the estimate at hand. It does not repair the estimate, which still trusts the channel that the emulator reproduces badly; the re-weighted one has 0.0401.

## P4

(a) $C = \sigma^2I$ and $\partial\sigma/\sigma = 0.5$, so $t = 20 \times 2 \times 0.5 = 20$. $\hat s^2 = 0.25/20 = 0.0125$, $\hat s = 0.112$. Displacement $\tfrac12 \times 0.0125 \times 20 = 0.125$, that is $1.12\,\hat s$. (The lab finds 0.13. Its refined prediction, 0.111, includes the curvature of $C^{-1}$.)

(b) $\partial\log v = 1$ and one component: $\lvert t\rvert \le 1$, displacement at most $\tfrac12\hat s \times 1 = 0.055\,\hat s$. A factor 20 smaller than in (a): twenty channels with independent errors count twenty times, one shared error counts once.

(c) When the emulator variance of several components changes by a sizeable fraction across one posterior width.

## P5

(a) $\hat u/u = e^{0.3z}$: relative error $e^{0.3} - 1 = 35\,\%$. $u(1) = e^{-2} = 0.135$; absolute error $0.0473$.

(b) $\rho = \hat u' + \kappa\hat u = 0.3\,\hat u = 0.3\,T(z)e^{0.3z}$. Then $\int_0^1 \frac{T(1)}{T(s)}\rho(s)\,ds = T(1)\int_0^1 0.3\,e^{0.3s}ds = T(1)(e^{0.3} - 1)$, which is (a), with $e(0) = 0$. The residual the network reported, with its own coefficient, is zero.

(c) A measurement of $u$ at $z = 1$ with a standard deviation of at most $0.0473/3 = 0.016$. No evaluation of the network's own residual would.

## P6

(a) $\sqrt{2(1 - c)} \times 0.05$: 0.0071 for $c = 0.99$ and 0.050 for $c = 0.5$. Noise: $0.0636\sqrt{2/1000} = 0.0028$. Even between close states the emulator dominates, and if the treatment moves the canopy state far enough to halve the correlation, the difference is as uncertain as a single value.

(b) $M = KS_aK^\top + C \succeq KS_aK^\top$, so $\boldsymbol\Delta^\top M^{-1}\boldsymbol\Delta \le (K^{-1}\boldsymbol\Delta)^\top S_a^{-1}(K^{-1}\boldsymbol\Delta) \to 0$. Every spectrum is reproduced by some state, and the prior does not object.

(c) Runs reduce $S_\text{em}$: they improve $F$ and let the residuals speak (15 % to 44 % flagged in the lab from 20 to 30 runs; 52 % is the limit with the simulator itself). That limit is set by the channels: with as many unknowns as channels there is nothing to gain from a better emulator as far as detection is concerned. First enough channels to have residuals, then enough runs to use them.

## C1

Week 1.6: $\delta F = F\varepsilon_c + \tfrac{A + B}{2}\varepsilon_d$. Common: $1.5 \times 0.001 = 0.0015$. Difference: $103.61 \times 0.001 = 0.104$, or 7 % of $F$. This is why the emulator has to be validated on $F$ and why its error correlation between bands has to be carried.

## C2

$-0.0092 \times 30 = -0.28$ at the default scene: 4.3 standard deviations of the noise, and negative, because the oxygen of the path lowers the in-band radiance. Simulation-based calibration draws its test cases from the prior and the simulator, which has no path. It had shown that the network inverts the simulator correctly (Week 2.6), and it would return the same histogram at any flight height. Two bands offer no residual either; a non-fluorescent reference seen from flight height does show it.

## C3

$\lceil 20 \times 0.9\rceil = 18$: the 18th smallest of the 19 absolute errors. The guarantee, at least 90 %, and exactly 18/20 without ties, holds on average over calibration sets for a new case exchangeable with the 19: a *simulator* run with a state drawn from the same prior. It covers the emulator's error, not the noise and not the simulator's own error; it does not hold for one given state (the coverage is marginal), and it does not hold jointly for the pixels of a plot, which share one error.
