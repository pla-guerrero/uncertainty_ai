# Problems — Week 3.2

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.2`. Suggested time 0.5 h: the problems are short by design, because this week's hours are in the lab. Do P2 first; it is the derivation of the week.

Case study unless told otherwise: $\mathbf g = (152.79, 381.97)$, default scene $\mathbf x = (62.6155, 154.2887)$, $\boldsymbol\beta = (1.6667, -0.6667)$. In units of $F$: population variance 0.75, noise variance of one pixel $\sigma_F^2 = 0.5368$.

---

## Section A — this week

### P1. One noisy input (completion)

Treat the FLD value of a pixel as one noisy input for $F$.

(a) Complete: $\lambda = \underline{\quad}/(\underline{\quad} + \underline{\quad}) = \underline{\quad}$.
(b) Complete: a patch whose fluorescence is lower by 1.0 appears lower by $\underline{\quad}$ in the output of a straight line fitted to single pixels.
(c) Complete the three standard deviations: error of the FLD value, $\sigma_F = \underline{\quad}$; error of the fitted line's output, $\sqrt\lambda\,\sigma_F = \underline{\quad}$; spread of the fitted line's output under the pixel noise, $\lambda\,\sigma_F = \underline{\quad}$.
(d) Complete: intervals of $\pm 1.96\,\lambda\sigma_F$ around the fitted line's output cover $2\Phi(\underline{\quad}) - 1 = \underline{\quad}$.
(e) On means of $N$ pixels the fitted line has squared error $0.361^2 + 0.426^2/N$ and the FLD $0.5368/N$. Complete: they are equal at $N = \underline{\quad}$.

### P2. Attenuation (goal and hint)

$y = \alpha + \boldsymbol\beta^\top\boldsymbol\xi + \epsilon$; observed $\mathbf x = \boldsymbol\xi + \boldsymbol\delta$ with $\boldsymbol\delta$ of covariance $\Sigma_\delta$, uncorrelated with $\boldsymbol\xi$ and $\epsilon$.

(a) Derive the limit of the least-squares slopes of $y$ on $\mathbf x$.
(b) Specialise to one input. Then show that independent noise in $y$ causes no bias.
(c) Show that $(S_{xx} - \Sigma_\delta)^{-1}\mathbf s_{xy}$ converges to $\boldsymbol\beta$, and say what it needs.
(d) Berkson error: $\boldsymbol\xi = \mathbf x + \boldsymbol\delta$ with $\boldsymbol\delta$ uncorrelated with $\mathbf x$. Show that there is no attenuation.

*Hint.* Least squares converges to $\mathrm{Cov}(\mathbf x)^{-1}\mathrm{Cov}(\mathbf x, y)$. Compute both covariances from the model.

### P3. A Jacobian by hand (bare)

$f(\mathbf x) = 2\tanh(x_1 - x_2) + \tanh\big(\tfrac12x_1 + \tfrac12x_2\big)$: one hidden layer with a "difference" unit and a "sum" unit.

(a) Write $f$ as $\mathbf v^\top\tanh(W\mathbf x)$ and give its Jacobian as a product of matrices. Evaluate it at $\mathbf x = (1.0, 0.8)$.
(b) Both inputs have standard uncertainty 0.1 and correlation 0.95. Compute $u(f)$, and again with the correlation set to zero.
(c) Evaluate the Jacobian at $\mathbf x = (10, 8)$. What has happened, and what would first-order propagation report there?

### P4. The invariance a learned retrieval must learn (bare)

(a) For any $\mathbf J$ and $\mathbf x = r\,\mathbf g + F\,\mathbf 1$, split $\sum_iJ_ix_i$ into two terms and say what each measures.
(b) A network has $\mathbf J = (1.650, -0.660)$ at the default scene. Compute both terms, its response to a 2 % common calibration error, and $u(F)$ from a band-specific error of 0.15 % in each band.
(c) Another network has $\mathbf J = (1.650, -2/3)$: the in-band entry 1 % low, the other exact. Compute $\mathbf J\mathbf g$ and the change of its output for a reflectance step of 0.1. Which result of Week 1.7 is this?

### P5. Tweedie's formula (bare)

One input, $x = \xi + \delta$, $\delta \sim \mathcal N(0, \sigma^2)$ independent of $\xi$.

(a) Derive $\mathbb E[\xi \mid x] = x + \sigma^2\,\dfrac{d}{dx}\log p(x)$.
(b) For $\xi \sim \mathcal N(\mu, \tau^2)$, evaluate it and recover the attenuation factor.
(c) For $\xi \sim U(0, 3)$ and $\sigma = 0.7326$, the slope of $\mathbb E[\xi \mid x]$ at $x = 1.5$ is $1 - 2a\varphi(a)/(2\Phi(a) - 1)$ with $a = 1.5/\sigma$. Evaluate it. Why is it larger than the $\lambda$ of P1?

### P6. Labels, annotators, a missing input (bare)

(a) Binary labels are flipped with probability 0.2, whatever the class. Express the probability of the given label in terms of the true class probability $p$. Where is the decision boundary, and what is the largest confidence a well-fitted classifier can show?
(b) Class 1 is labelled 2 with probability 0.35, class 2 is labelled 1 with probability 0.05. Above which true probability of class 2 does a classifier trained on these labels predict class 2?
(c) Three classes in proportions $(0.30, 0.35, 0.35)$ keep their label with probabilities $(0.95, 0.65, 0.95)$. Give the fraction of wrong labels, and the accuracy that a classifier which always predicts the true class is measured to have against such labels.
(d) Three annotators, each right with probability 0.8, independently. How often is the majority right? What if their errors are shared?
(e) For the population of scenes, $\mathbb V[L_\text{in}] = 78.565$, $\mathbb V[L_\text{out}] = 487.092$, $\mathrm{Cov} = 195.287$. The in-band value of a pixel is missing. Compute the conditional standard deviation of $L_\text{in}$ given $L_\text{out}$ and the resulting $u(F)$. Interpret the number.

---

## Section C — cumulative (unlabelled)

### C1.

Before looking at a pixel you believe $F \sim \mathcal N(1.5, 0.75)$. The pixel's FLD value is $y$ with standard uncertainty 0.7326. Give the weight of $y$ in the posterior mean and the posterior standard deviation. Where have these two numbers appeared this week, and which estimator of Semester 1 results if the prior is estimated from the field itself?

### C2.

Three forecasters issue normal predictive distributions for the $F$ of single pixels from a Gaussian population: (i) the FLD value with variance $\sigma_F^2$; (ii) the shrunk value with variance $\lambda\sigma_F^2$; (iii) the shrunk value with variance $\lambda^2\sigma_F^2$. Compute the expected negative log score of each. Which are calibrated, and does calibration decide the ranking?

### C3.

A non-fluorescent reference is seen through the same two cameras, and the retrieval uses $S_\text{in} - \rho\,S_\text{out}$. Which entry of this week's input covariance loses its importance, what is its gain before and after, and what takes its place in the budget?
