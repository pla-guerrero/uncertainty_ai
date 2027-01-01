# Problems — Week 1.9

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.9`. Suggested time 2.5 h.

Calibration line unless told otherwise: levels 60, 90, 120, 150; $\sigma = 30$ DN; true gain about 306 DN per unit.

---

## Section A — this week

### P1. Normal–normal (completion)

Prior for the band depth $d \sim \mathcal N(0.400, 0.004^2)$. A reference panel gives $y = 0.4035$ with standard uncertainty 0.0012.

(a) Complete: the posterior precision is $\underline{\quad} + \underline{\quad} = \underline{\quad}$, so the posterior standard deviation is $\underline{\quad}$.
(b) Complete: the posterior mean is $\big(\underline{\quad} \times 0.400 + \underline{\quad} \times 0.4035\big)/\underline{\quad} = \underline{\quad}$.
(c) What fraction of the posterior's information came from the prior?
(d) The model behind the prior was in fact wrong by 3 % of $d$. By how much is the posterior mean off, as a percentage of $d$, when the prior's weight is 0.021 (fifteen pixel-frames)? Compare with the tolerance of 0.147 %.

### P2. The posterior of a line (goal and hint)

(a) Derive $V_N$ and $\mathbf m_N$ for $\mathbf y = X\mathbf w + \boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, \sigma^2I)$, $\mathbf w \sim \mathcal N(\mathbf m_0, V_0)$.
(b) Take the flat-prior limit for the line $S = \alpha + \beta L$ and show that $\mathrm{sd}(\beta) = \sigma/\sqrt{S_{xx}}$ with $S_{xx} = \sum(L_i - \bar L)^2$, and that the correlation of $\alpha$ and $\beta$ is $-\bar L/\sqrt{\overline{L^2}}$. Evaluate both.
(c) What are the two parameters, and their correlation, if the line is written $S = \alpha' + \beta(L - \bar L)$?

*Hint.* Collect the quadratic and the linear terms in $\mathbf w$ of the log posterior and compare with those of a normal density. For (b), invert the $2 \times 2$ matrix $X^\top X$.

### P3. Predicting, forwards and backwards (bare)

Flat prior, four levels.

(a) Give the predictive standard deviation of a new signal at $L_\ast = 105$ and at $L_\ast = 0$.
(b) The line is used backwards: $L = (S_\ast - \alpha)/\beta$. Compute the uncertainty of $L$ from the calibration alone at $L = 105$ and at $L = 20$, in absolute terms and as a percentage of $L$.
(c) Your flights contain shaded canopy at a fifth of the lowest calibration level. What do (a) and (b) say about the calibration design?

### P4. Evidence (bare)

The sample mean $\bar y$ of $n$ observations has standard deviation $s = \sigma/\sqrt n$. Model $M_0$: $\theta = 0$. Model $M_1$: $\theta \sim \mathcal N(0, \tau^2)$.

(a) Show that the Bayes factor is $B_{10} = \sqrt{\dfrac{s^2}{s^2 + \tau^2}}\,\exp\Big[\dfrac{\bar y^2}{2}\Big(\dfrac{1}{s^2} - \dfrac{1}{s^2 + \tau^2}\Big)\Big]$.
(b) The data show a "two-sigma effect", $\bar y = 2s$. Evaluate $B_{10}$ for $\tau = 10s$ and for $\tau = \sqrt3\,s$. Compare with the two-sided p-value.
(c) What happens as $\tau \to \infty$? State the practical rule.
(d) For $y_i \sim \mathcal N(\theta, \sigma^2)$ with a flat prior on $\theta$, integrate $\theta$ out and show that the $\sigma^2$ maximising the marginal likelihood is $\sum(y_i - \bar y)^2/(n - 1)$.

### P5. Two coverages (bare)

Strong prior $\beta \sim \mathcal N(300, 0.5^2)$; the four levels alone determine $\beta$ to 0.447. The true gain is 301.

(a) Compute the prior's weight, the bias of the posterior mean, the posterior standard deviation and the sampling standard deviation of the posterior mean.
(b) Compute the coverage of the 95 % credible interval for this camera.
(c) Without calculation: what is the coverage averaged over cameras whose gains are drawn from the prior? Why?
(d) Which of the two numbers is relevant to you as the owner of one camera?

### P6. A wrong model (bare)

(a) The assumed noise is 30 DN, the true noise 60 DN. Derive the large-sample coverage of the 95 % credible interval for the gain.
(b) The true response is $S = \alpha + \beta L(1 - 0.02\,L/150)$ with $\beta = 306$. A straight line is fitted to many levels spread evenly between 60 and 150. Compute the slope the posterior concentrates on, and its difference from $\beta$.
(c) Name one diagnostic for each of the two failures that uses only the calibration data.

---

## Section C — cumulative (unlabelled)

### C1.

The reference radiances carry an independent 3 % error at each of 40 levels between 60 and 150. What does the posterior of the gain converge to as more such levels are added, and which assumption of this week is responsible?

### C2.

With a flat prior and known $\sigma$, the 95 % interval for the gain from four levels has half-width $1.96 \times 0.447$. If $\sigma$ is not known and is estimated from the four residuals, by what factor does the interval widen, on average?

### C3.

A pixel-wise map of the signal ratio $\rho$ was fitted with a smooth surface (Week 1.7). Describe that fit as a Bayesian linear regression: what are $X$, $\mathbf w$ and a sensible prior, and what does the predictive variance say about the edge of the frame?
