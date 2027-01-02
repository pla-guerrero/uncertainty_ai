# Week 2.6 — Model discrepancy and simulation-based inference

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\theta$ parameters; $x$ output of the simulator, or summaries of it; $x_o$ the observation; $z$ latent variables drawn inside the simulator; $\eta(\theta)$ the simulator's noise-free output; $\delta$ discrepancy between reality and simulator, with prior covariance $\Sigma_\delta$; $e$ observation noise; $J$ the simulator's sensitivity matrix; $\rho = S_\text{in}/S_\text{out}$ the ratio of the two dark-corrected signals (Week 1.7); $\varepsilon$ ABC tolerance; $k$ number of summaries; $q_\phi(\theta \mid x)$ a neural conditional density with weights $\phi$; $L$ (without subscript) number of posterior samples; $R$ rank; $N$ number of replicates; $\tau$ prior standard deviation of a discrepancy; $t_r$, $t_F$ in-band transmittance of the path to the sensor for reflected light and for fluorescence (Week 1.8).

The numbers of sections 2, 6 and 7 use the teaching model of the oxygen band in `uqcourse.spectra`, the assumed camera of `uqcourse.simulator`, and an assumed filter tolerance of 20 pm. They show the structure of the problem and are not those of an instrument.

## 1. The problem

So far every likelihood was written down. A simulator replaces the formula by a program: it draws latent variables $z$ (photon counts, a calibration error, a canopy realisation) and returns $x$. Its likelihood $p(x \mid \theta) = \int p(x, z \mid \theta)\,dz$ exists and cannot be evaluated; only draws from it are available. Two questions follow, and they must be kept apart.

1. **Inference with draws only.** How is a posterior obtained (sections 3 and 4), and how is the inference checked (section 5)?
2. **The simulator is not the instrument.** Week 1.9 showed that a wrong model gives a narrow posterior around a wrong value. What can be done about the difference between simulator and reality, and which checks are able to see it (sections 2 and 6)?

The central point of the week is that the check of question 1 is blind to question 2.

## 2. Result 1: the discrepancy model and what it can identify

Kennedy and O'Hagan write an observation under conditions $\mathbf s_i$ as

$$y_i = \kappa\,\eta(\mathbf s_i, \theta) + \delta(\mathbf s_i) + e_i ,$$

with a scale $\kappa$ (their $\rho$), a Gaussian-process prior (Week 2.1) on the discrepancy function $\delta$, and a second Gaussian process as emulator of $\eta$ when the simulator is expensive. The parameters $\theta$ are "calibrated" against the data while $\delta$ absorbs what the simulator cannot reproduce. Whether $\theta$ can be learned is decided by a linear calculation.

**Assumptions.** **K1** Over the range that matters the simulator is linear: $\eta(\theta) = \eta_0 + J\theta \in \mathbb R^n$, with $J$ of full column rank, and $\kappa = 1$. **K2** $\delta \sim \mathcal N(0, \Sigma_\delta)$ and $e \sim \mathcal N(0, \sigma^2 I/m)$ are independent of each other and of $\theta$; $m$ is the number of repeats averaged at each condition. **K3** The prior of $\theta$ is flat.

**Claim.**
(a) The likelihood depends on $(\theta, \delta)$ only through $\eta(\theta) + \delta$: for any $\theta'$, the pair $\big(\theta', \delta + J(\theta - \theta')\big)$ fits every data set exactly as well as $(\theta, \delta)$.
(b) $\theta \mid y \sim \mathcal N(\hat\theta, V)$ with $V = \big(J^\top(\Sigma_\delta + \sigma^2 I/m)^{-1}J\big)^{-1}$.
(c) As $m \to \infty$: if $\Sigma_\delta$ is positive definite, $V \to (J^\top\Sigma_\delta^{-1}J)^{-1} > 0$. If $\Sigma_\delta = \tau^2\mathbf u\mathbf u^\top$ with $\mathbf u = J\mathbf c$ (a discrepancy shaped like a sensitivity), $V = (\sigma^2/m)(J^\top J)^{-1} + \tau^2\mathbf c\mathbf c^\top \to \tau^2\mathbf c\mathbf c^\top$. If $\mathbf u$ is not in the column space of $J$, $V \to 0$.

*Derivation.* (a) $y = \eta_0 + J\theta + \delta + e$ contains $\theta$ and $\delta$ only in the sum $J\theta + \delta$, and $J\theta' + \delta + J(\theta - \theta') = J\theta + \delta$. (b) Integrating $\delta$ out, $y \mid \theta \sim \mathcal N(\eta_0 + J\theta,\ \Sigma_\delta + \sigma^2 I/m)$, because independent normal terms add their covariances. This is the regression of Week 1.9 with noise covariance $\Sigma = \Sigma_\delta + \sigma^2 I/m$ and $V_0^{-1} = 0$. (c) For positive definite $\Sigma_\delta$ the matrix inverse is continuous at $\sigma^2/m = 0$. For $\mathbf u = J\mathbf c$ write $\delta = J\mathbf c\,t$ with $t \sim \mathcal N(0, \tau^2)$; then $y = \eta_0 + J(\theta + \mathbf c\,t) + e$, the data determine $\boldsymbol\psi = \theta + \mathbf c\,t$ with covariance $(\sigma^2/m)(J^\top J)^{-1}$, and carry no further information on $t$. Given $y$, $\theta = \boldsymbol\psi - \mathbf c\,t$ with $t$ still at its prior, so the two covariances add. For $\mathbf u \notin \operatorname{col}(J)$, project $y$ onto the orthogonal complement of $\mathbf u$: the projection contains no $\delta$, its sensitivity matrix still has full column rank, so it alone determines $\theta$ with a covariance proportional to $\sigma^2/m$, and using the rest of $y$ cannot do worse. $\qquad\blacksquare$

**What it means.** The prior of the discrepancy is not a technical detail: it is the only thing that separates "the parameter is different" from "the simulator is wrong".

| Prior of $\delta$ | Limit of $V$ with unlimited data | Who decides $\theta$ |
|---|---|---|
| none ($\Sigma_\delta = 0$) | $0$, around the pseudo-true value (Week 1.9) | the data, wrongly |
| a known shape outside $\operatorname{col}(J)$ | $0$ | the data |
| the shape of a sensitivity, $J\mathbf c$ | $\tau^2\mathbf c\mathbf c^\top$ | the prior of $\delta$ |
| flexible, positive definite | $(J^\top\Sigma_\delta^{-1}J)^{-1}$ | data and prior together |

In the case study a block gives two numbers, the ratio $\rho$ and the apparent reflectance $a = \pi L_\text{out}/E_\text{out}$, for two parameters, $F$ and $r$. $J$ is square and invertible, so *every* discrepancy lies in its column space, with $\mathbf c = J^{-1}\mathbf u$. For an error $\delta d$ of the simulator's band depth, $t = \delta d$ and the $F$-component of $\mathbf c$ is $-\partial F/\partial d$, the sensitivity of the retrieval $F = L_\text{out}(\rho - d)/(1 - d)$ at fixed $\rho$ and $L_\text{out}$. The floor is

$$u_\text{floor}(F) = \Big\lvert\frac{\partial F}{\partial d}\Big\rvert\,\tau_d = 254.6\,\tau_d .$$

> **Why?** Under the discrepancy model, a hundred times more pixels on the target leave the posterior of $F$ almost unchanged. Explain this from part (a) of the claim, without formulas.

## 3. Result 2: what rejection ABC samples from

**Algorithm.** Draw $\theta \sim p(\theta)$ and $x \sim p(x \mid \theta)$; keep $\theta$ if $\lVert x - x_o\rVert \le \varepsilon$.

**Assumptions.** **A1** The simulator draws exactly from $p(x \mid \theta)$. **A2** $x \in \mathbb R^k$ (the data or summaries of them), and the prior predictive density $p(x)$ is continuous and positive at $x_o$.

**Claim.** The kept values are exact draws from the posterior of an *enlarged* model, in which the observation is the simulator's output plus an independent error $\xi$ distributed uniformly on the ball of radius $\varepsilon$: $x_o = x + \xi$. The acceptance probability is $p(x_o)\,c_k\,\varepsilon^k\,(1 + o(1))$, with $c_k$ the volume of the unit ball.

*Derivation.* The joint density of a kept pair is proportional to $p(\theta)\,p(x \mid \theta)\,\mathbb 1\{\lVert x_o - x\rVert \le \varepsilon\}$. The indicator is, up to the constant $c_k\varepsilon^k$, the density of $\xi = x_o - x$ at the observed value, so this is prior times likelihood of the enlarged model, and integrating over $x$ gives its posterior of $\theta$. The acceptance probability is $\int p(x)\,\mathbb 1\{\lVert x - x_o\rVert \le \varepsilon\}\,dx$, and $p$ is nearly constant on a small ball. $\qquad\blacksquare$

**Consequences.**
- *Too wide, by a known amount.* A uniform ball has variance $\varepsilon^2/(k + 2)$ along each axis. For a simulator that is linear with additive noise and a flat prior, the tolerance adds to the noise in quadrature: $\mathbb V_\text{ABC}[\theta] = \mathbb V_\text{post}[\theta] + (\partial\theta/\partial x)^2\,\varepsilon^2/(k + 2)$ for one parameter read from one coordinate.
- *Cost.* Halving $\varepsilon$ multiplies the number of simulations per kept draw by $2^k$. ABC is practical for a handful of summaries. Summaries that are not sufficient lose information for good; summaries that are badly scaled waste the tolerance on directions that carry none.
- *A tolerance is a crude discrepancy term.* It tells the inference not to trust the simulator below the scale $\varepsilon$. It has the wrong shape for any physical error, but it is the same idea as section 2.

## 4. Result 3: neural estimators and amortisation

Fit a conditional density $q_\phi(\theta \mid x)$, for instance a normalising flow, to simulated pairs by minimising $\mathcal L(\phi) = -\mathbb E_{p(\theta)p(x \mid \theta)}\big[\log q_\phi(\theta \mid x)\big]$.

**Claim.** $\mathcal L(\phi) = \mathbb E_{p(x)}\big[\mathrm{KL}\big(p(\theta \mid x)\,\|\,q_\phi(\theta \mid x)\big)\big] + \text{const}$. If the family contains the posterior, the minimiser equals $p(\theta \mid x)$ for almost every $x$ that the prior predictive can produce.

*Derivation.* Write $p(\theta)\,p(x \mid \theta) = p(x)\,p(\theta \mid x)$ and add and subtract $\log p(\theta \mid x)$ inside the expectation: $\mathcal L = \mathbb E_{p(x)}\mathbb E_{p(\theta \mid x)}\big[\log p(\theta \mid x) - \log q_\phi(\theta \mid x)\big] - \mathbb E\log p(\theta \mid x)$. The first term is the average divergence, which is non-negative and zero only if the two densities agree (Week 1.11); the second does not depend on $\phi$. $\qquad\blacksquare$

Three things are packed into this result. The likelihood is never evaluated: the log score (Week 1.11) of a density for $\theta$ is enough. The inference is **amortised**: after training, a posterior for any $x$ costs one pass through the network, which is what makes section 5 affordable. And the guarantee is an average over $p(x)$: where the prior predictive puts little mass the network is trained on few pairs, and outside its range the output is an extrapolation with no meaning.

| Estimator | Learns | Afterwards | Amortised |
|---|---|---|---|
| Posterior (NPE) | $q_\phi(\theta \mid x)$ | sample directly | yes |
| Likelihood (NLE) | $q_\phi(x \mid \theta)$, same argument with the roles exchanged | MCMC (Week 1.13) with any prior | the likelihood is; the sampling is not |
| Ratio (NRE) | a classifier of pairs from $p(\theta, x)$ against pairs from $p(\theta)p(x)$ | MCMC | as NLE |

For NRE the Bayes-optimal classifier returns the probability $p(\theta, x)/\big(p(\theta, x) + p(\theta)p(x)\big)$ that a pair is a joint one; its log-odds are $\log p(x \mid \theta) - \log p(x)$, the log-likelihood up to a term that does not depend on $\theta$.

## 5. Result 4: uniformity of ranks (simulation-based calibration)

**Assumptions.** **S1** $\theta^\ast \sim p(\theta)$. **S2** $x^\ast \sim p(x \mid \theta^\ast)$. **S3** Given $x^\ast$, the algorithm returns $\theta_1, \dots, \theta_L$, independent draws from the exact posterior $p(\theta \mid x^\ast)$, independent of $\theta^\ast$ given $x^\ast$. **S4** $f$ is a scalar function of $\theta$ whose posterior distribution is continuous (no ties).

**Claim.** The rank $R = \#\{l : f(\theta_l) < f(\theta^\ast)\}$ is uniform on $\{0, 1, \dots, L\}$.

*Derivation.* Step 1. By S1 and S2 the pair $(\theta^\ast, x^\ast)$ has density $p(\theta)\,p(x \mid \theta) = p(x)\,p(\theta \mid x)$. Read the right-hand side as a recipe: $x^\ast$ is a draw from the prior predictive, and *given* $x^\ast$ the parameter $\theta^\ast$ is a draw from the posterior $p(\theta \mid x^\ast)$. The parameter that generated the data is a posterior sample.

Step 2. Given $x^\ast$, therefore, $\theta^\ast, \theta_1, \dots, \theta_L$ are $L + 1$ independent draws from one distribution (S3), and so are $f(\theta^\ast), f(\theta_1), \dots, f(\theta_L)$. Their joint distribution is unchanged by any permutation: they are exchangeable.

Step 3. By S4 the $L + 1$ values are distinct with probability one, so they have a unique order. Exchangeability makes each of the $(L + 1)!$ orders equally probable. $R = j$ means that $f(\theta^\ast)$ stands in position $j + 1$; the other $L$ values can be arranged in $L!$ ways, so $P(R = j \mid x^\ast) = L!/(L + 1)! = 1/(L + 1)$.

Step 4. This holds for every $x^\ast$, hence also after averaging over $x^\ast$. $\qquad\blacksquare$

*Second route, by the probability integral transform.* Given $x^\ast$, let $G$ be the posterior distribution function of $f$. Then $U = G(f(\theta^\ast))$ is uniform on $(0, 1)$ (Week 1.11), each $f(\theta_l)$ falls below $f(\theta^\ast)$ with probability $U$, and $R \mid U$ is binomial. With the Beta integral,

$$P(R = j) = \int_0^1\binom{L}{j}u^j(1 - u)^{L - j}\,du = \binom{L}{j}\frac{j!\,(L - j)!}{(L + 1)!} = \frac{1}{L + 1} .$$

**Reading it.** Simulation-based calibration (SBC) repeats S1 to S3 $N$ times with the algorithm under test in place of the exact posterior and looks at the histogram of $R$.

- If the posteriors are normal and the algorithm's have the right centre and a standard deviation $s$ times too large, its central interval of nominal level $c$ contains $\theta^\ast$ with probability $2\Phi(s\,z_c) - 1$, where $z_c = \Phi^{-1}((1 + c)/2)$: the histogram is humped for $s > 1$, U-shaped for $s < 1$, and sloped if the centre is biased. For $c = 0.5$: 56 % at $s = 1.15$ and 82 % at $s = 2$.
- The test has a resolution. With $N$ replicates the share of ranks in the central half has standard error $0.5/\sqrt N$: 1.6 points for $N = 1000$, 3.5 points for $N = 200$. A 15 % excess of width is a four-standard-error effect in the first case and less than two in the second.
- Uniform ranks are necessary, not sufficient. An algorithm that returns draws from the prior whatever the data passes exactly: $\theta^\ast, \theta_1, \dots, \theta_L$ are then $L + 1$ independent draws from the prior, exchangeable without any conditioning, and steps 3 and 4 go through. SBC certifies consistency with the joint distribution of the simulator, on average over the prior; it does not certify that any single posterior is right, nor that it is informative.
- S3 needs independent draws. Autocorrelated MCMC output must be thinned first.

> **Why?** The prior passes SBC. Which step of the derivation does it satisfy, and what would you compute in addition to tell it from the true posterior?

## 6. The gap between simulator and reality

Every quantity in section 5 is generated by the prior and the simulator. The flight never enters. If the instrument differs from the simulator, the rank histogram does not change by a single count. SBC validates the inversion of the simulator and nothing else.

What the wrong simulator does to the answer is the result of Week 1.9: the posterior concentrates where the simulator best reproduces the data, with the simulator's own width. Whether anything in the data reveals this depends on a count. With $n$ informative numbers and $p$ parameters there are $n - p$ directions in which data can disagree with every parameter value; only a discrepancy with a component in those directions leaves a trace (case 2 of the table in section 2). In the lab $n = p = 2$: every observation in the simulator's range is reproduced exactly by some $(F, r)$, there are no residuals, and a shifted filter is converted into fluorescence without a sign. Three remedies exist, in increasing order of value.

1. **Check the observation against the simulator's range** (a prior predictive check). It detects only discrepancies large enough to make the data impossible, such as a retrieval that would need $F < 0$.
2. **Put the doubt into the simulator**: draw the uncertain quantity inside each run as one more latent variable. This is section 2 in simulation form. The posterior becomes honest on average over the discrepancy prior, and as wide as that prior mapped through the sensitivity.
3. **Measure the discrepancy where the truth is known.** A non-fluorescent reference seen through the same filter and path has $F = 0$, so its ratio is $d\,t_r$ itself (Week 1.7). The discrepancy becomes a datum with a noise, and the floor of section 2 is replaced by that noise. A target with $F = 0$ anchors the additive part; a scale error of $F$, such as $t_F$, needs a target of known non-zero fluorescence (Week 2.14).

In the vocabulary of Week 1.1, the second remedy enters the budget as a Type B term and the third replaces it by a Type A term.

## 7. Worked identifiability example

Default scene, one block of 25 pixels, the camera of the lab (assumed: gain 0.5 DN per electron, read noise 4 DN, common calibration error 2 %).

1. *Nominal budget.* The ratio has noise $\sigma(\rho) = 0.000497$ and $\partial F/\partial\rho = L_\text{out}/(1 - d) = 257.1$, giving 0.128. The calibration error contributes $0.02\,F = 0.030$. Together $u(F) = 0.131$.
2. *A wrong simulator.* The true filter sits 20 pm to the red, where the teaching model gives $d = 0.40300$ ($+0.75\,\%$). The scene $F = 1.5$, $r = 0.400$ then produces $\rho = 0.40881$. The simulator, which has $d = 0.400$, reproduces the same two numbers exactly with $F = 2.265$, $r = 0.3980$. The posterior sits 0.765 from the truth with a standard deviation of 0.131: 5.8 standard deviations, and nothing to see.
3. *A discrepancy prior.* A tolerance of 20 pm is $\tau_d = 0.00294$ (0.74 % of $d$). Floor: $254.6 \times 0.00294 = 0.749$. Posterior standard deviation with one block $\sqrt{0.128^2 + 0.030^2 + 0.749^2} = 0.760$; with a hundred blocks $\sqrt{0.0128^2 + 0.030^2 + 0.749^2} = 0.750$, which is also the limit to three decimals. The statement is now true and of no use.
4. *An anchor.* A reference averaged over 250 pixel-frames gives $d\,t_r$ to 0.035 %, which is $254.6 \times 0.4 \times 0.00035 = 0.036$ in $F$. Posterior standard deviation $\sqrt{0.131^2 + 0.036^2} = 0.136$: a factor 5.6 below the prior-limited value.
5. *The requirement read backwards.* A floor of 0.15 (10 % of $F$) needs $\tau_d \le 0.147\,\%$ of $d$, the number of Week 1.7, here a filter centre known to 4 pm. No data sheet offers that; the reference does.

## 8. What breaks

| Assumption | If it fails |
|---|---|
| K1, linear simulator | the floor becomes a region; the argument of (a) holds wherever two parameter sets give the same output |
| K2, prior of $\delta$ right | the posterior is as wrong as the prior: a true shift of three prior standard deviations is not covered (lab, B4) |
| A2, few summaries | acceptance $\propto \varepsilon^k$; use regression adjustment, sequential ABC or a neural estimator |
| Family of $q_\phi$ rich enough, training converged | local errors of width and centre; SBC finds them only above its resolution |
| $x_o$ inside the prior predictive | the amortised posterior is an extrapolation; check before use |
| S3, independent draws | spurious U-shape from autocorrelation |
| Simulator equals instrument | section 6: nothing in sections 3 to 5 notices |

## 9. Common misconceptions

1. *"The posterior passed SBC, so the retrieval is validated."* SBC compares the algorithm with the simulator. It is a test of software.
2. *"A discrepancy term lets the data correct the simulator."* Only in directions the parameters cannot imitate. Elsewhere the posterior returns the discrepancy prior.
3. *"With a small enough tolerance ABC is exact, so the tolerance is a nuisance."* It is also the only allowance for a wrong simulator that ABC contains; at $\varepsilon \to 0$ a wrong simulator accepts nothing or the wrong thing.
4. *"Amortised means valid for any observation."* Valid on average over the prior predictive, and unreliable where it is thin.
5. *"Uniform ranks mean the posterior is good."* The prior has uniform ranks.
6. *"A wide posterior is a safe posterior."* The discrepancy posterior of section 7 is wide and still fails when the tolerance was optimistic.

## 10. Summary

| Result | Statement | Needs |
|---|---|---|
| Confounding | likelihood depends on $\eta(\theta) + \delta$ only | additive discrepancy |
| Floor | $V \to \tau^2\mathbf c\mathbf c^\top$ for $\delta \propto J\mathbf c$; $(J^\top\Sigma_\delta^{-1}J)^{-1}$ for flexible $\delta$ | K1–K3 |
| Case study | $u_\text{floor}(F) = \lvert\partial F/\partial d\rvert\,\tau_d$ | as many informative numbers as parameters |
| ABC | exact for $x_o = x + \xi$, $\xi$ uniform on the $\varepsilon$-ball; cost $\propto \varepsilon^{-k}$ | A1, A2 |
| NPE | minimising $-\mathbb E\log q_\phi(\theta \mid x)$ minimises the average KL to the posterior | rich family, enough simulations |
| SBC | rank of $\theta^\ast$ among $L$ posterior draws is uniform on $\{0, \dots, L\}$ | S1–S4 |
| Width error $s$ | central coverage $2\Phi(s\,z_c) - 1$; standard error $\sqrt{c(1 - c)/N}$ | normal posterior |
| Blindness | SBC is unchanged by any difference between simulator and instrument | — |

## 11. Cross-checks

- Discrepancy model: Kennedy & O'Hagan, JRSS B 63 (2001). Its identifiability, with worked examples: Brynjarsdóttir & O'Hagan, Inverse Problems 30 (2014).
- ABC as exact inference under an error model: Wilkinson, Statistical Applications in Genetics and Molecular Biology 12 (2013).
- Neural posterior, likelihood and ratio estimation, amortisation: Cranmer, Brehmer & Louppe, arXiv:1911.01429.
- Rank uniformity and its use: Talts, Betancourt, Simpson, Vehtari & Gelman, arXiv:1804.06788. Rank histograms of ensembles are treated again in Week 2.8.
- Pseudo-true values and the width of a wrong model's posterior: Week 1.9, section 7. What can still be promised when the model stays wrong: Week 2.7.
- Numbers of this week: `tests/test_solutions.py` in this folder.
