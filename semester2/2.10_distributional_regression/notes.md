# Week 2.10 — Distributional regression

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $x$ the predictors of a case and $Y$ its target (in the case study, the fluorescence of a ground cell; the letter $F$ is kept for that quantity, so distribution functions are written $G$); $G(y \mid x) = P(Y \le y \mid x)$ the conditional distribution function and $g$ its density where it has one; $q_\tau(x) = \inf\{q : G(q \mid x) \ge \tau\}$ the conditional $\tau$ quantile; $\rho_\tau(u) = u\,(\tau - \mathbb 1\{u < 0\})$ the pinball loss of the residual $u = y - q$ (Week 1.12 wrote it $\ell_\tau(y, q)$); $R_x(q) = \mathbb E[\rho_\tau(Y - q) \mid x]$; $\mu(x)$, $\sigma(x)$ the two outputs of a Gaussian model, $s = \log\sigma$ and $z = (y - \mu)/\sigma$; $\pi_k$ mixture weights; $w_i(x)$ forest weights; $b$ a hidden effect that is constant within a block of cases, with variance $\sigma_b^2$ across blocks, and $\lambda = \sigma_b^2/\sigma_\varepsilon^2$; DI the dissimilarity index. $\phi$, $\Phi$ are the standard normal density and distribution function, $z_\tau = \Phi^{-1}(\tau)$.

## 1. The problem

A regression that returns one number per case answers "what is $Y$ on average for cases like this one". A user of a fluorescence map needs more: how far the value of this cell may be from the number reported, when the answer differs from cell to cell with brightness, shade and the number of frames. **Distributional regression** estimates the conditional distribution $G(y \mid x)$, or a few of its quantiles, by minimising a loss, exactly as the mean is estimated by least squares. Three constructions cover the methods in use: quantiles fitted directly (section 2), a parametric density fitted by its likelihood (sections 4 and 5), and a weighted empirical distribution (section 5). Weeks 2.8 and 2.9 supplied the checks of such a distribution. This week supplies the estimators, what each of them actually estimates, and the question that decides whether a reported coverage means anything: which cases the model was tested on (sections 6 and 7).

## 2. Result 1: the minimiser of the pinball loss is the conditional quantile

**Assumptions.** **Q1** $\mathbb E\lvert Y\rvert < \infty$, so that the expected loss is finite. **Q2** The prediction may be any function of $x$.

**Claim.** For every $x$ and every $a < b$,

$$R_x(b) - R_x(a) = \int_a^b \big(G(t \mid x) - \tau\big)\,dt . \tag{1}$$

Hence $R_x$ is convex, $q_\tau(x)$ minimises it, and the set of minimisers is the set of $\tau$ quantiles of $G(\cdot \mid x)$: the points $q$ with $P(Y < q \mid x) \le \tau \le G(q \mid x)$. The function $x \mapsto q_\tau(x)$ minimises $\mathbb E\,\rho_\tau\big(Y - f(X)\big)$ over all functions $f$.

*Derivation.* *Step 1: an identity for one outcome.* For fixed $y$ and $a < b$,

$$\rho_\tau(y - b) - \rho_\tau(y - a) = \int_a^b \big(\mathbb 1\{y \le t\} - \tau\big)\,dt .$$

Check the three positions of $y$. If $y \le a$, both residuals are negative or zero: the left side is $(1 - \tau)(b - y) - (1 - \tau)(a - y) = (1 - \tau)(b - a)$, and the integrand is $1 - \tau$ throughout. If $y > b$, both residuals are positive: the left side is $\tau(y - b) - \tau(y - a) = -\tau(b - a)$, and the integrand is $-\tau$ throughout. If $a < y \le b$: the left side is $(1 - \tau)(b - y) - \tau(y - a)$; the integrand is $-\tau$ on $[a, y)$ and $1 - \tau$ on $[y, b]$, which gives the same.

*Step 2: take the conditional expectation.* The integrand is bounded by 1 on a finite interval, so expectation and integral may be exchanged, and $\mathbb E[\mathbb 1\{Y \le t\} \mid x] = G(t \mid x)$. This is (1).

*Step 3: the minimiser.* $G(\cdot \mid x)$ is non-decreasing, so the integrand of (1) is non-decreasing in $t$: the slope of $R_x$ never decreases, which is convexity. Write $q_\tau$ for $q_\tau(x)$. By its definition $G(t \mid x) < \tau$ for $t < q_\tau$ and $G(t \mid x) \ge \tau$ for $t \ge q_\tau$. For $a < q_\tau$, (1) gives $R_x(a) - R_x(q_\tau) = \int_a^{q_\tau}(\tau - G)\,dt > 0$. For $b > q_\tau$, $R_x(b) - R_x(q_\tau) = \int_{q_\tau}^b(G - \tau)\,dt \ge 0$, with equality exactly when $G = \tau$ on $[q_\tau, b)$. So $q_\tau$ is a minimiser, nothing below it is, and a point above it is one only at the end of a flat stretch of $G$ at the height $\tau$.

*Step 4: from one $x$ to all.* $\mathbb E\,\rho_\tau(Y - f(X)) = \mathbb E\big[R_X(f(X))\big] \ge \mathbb E\big[R_X(q_\tau(X))\big]$: the expected loss is minimised by minimising it for each $x$ separately. This is Result 1 of Week 1.12 with $x$ in the place of the data. $\qquad\blacksquare$

**What it means.** Week 1.12 obtained the quantile as the Bayes estimate under pinball loss for one posterior, by differentiating where the distribution function is continuous. The argument above needs no derivative and no density, and it makes the loss a training criterion: minimise the average of $\rho_\tau(y_i - f(x_i))$ over a class of functions and the result estimates the conditional quantile, without any model of the distribution. Only differences of $R_x$ were used, and (1) holds without Q1; the quantile exists for distributions without a mean. Because (1) charges $\tau$ per unit of underestimate and $1 - \tau$ per unit of overestimate, the level follows from the ratio of the two costs.

## 3. Reading Result 1

**A sample.** With the empirical distribution function $G_n$ in (1), the slope of the mean loss is $G_n(q) - \tau$. The minimiser is the order statistic of rank $\lceil n\tau\rceil$, unique unless $n\tau$ is an integer. Five retrievals $0.8, 1.1, 1.3, 1.6, 2.7$: for $\tau = 0.7$ the slope jumps from $-0.1$ to $+0.1$ at 1.6, the unique minimiser, with mean loss 0.25; for $\tau = 0.8$ the slope is zero on $[1.6, 2.7]$ and every point there is a minimiser, with mean loss 0.24.

**Curvature and precision.** Where $G$ has a density, (1) gives $R_x(q) - R_x(q_\tau) \approx \tfrac12\,g(q_\tau)\,(q - q_\tau)^2$. The loss is flat where the density is small, so tail quantiles are weakly determined. The sample quantile has asymptotic standard deviation $\sqrt{\tau(1 - \tau)/n}\,/\,g(q_\tau)$. For a standard normal: $1.253/\sqrt n$ for the median and $2.113/\sqrt n$ for the 95 % quantile. A correct Gaussian model estimates the same quantile as $\hat\mu + 1.645\,\hat\sigma$ with standard deviation $\sqrt{1 + 1.645^2/2}/\sqrt n = 1.534/\sqrt n$. Freedom from the distributional assumption costs a factor 1.90 in data at the 95 % level (and $\pi/2 = 1.57$ at the median).

**A linear model.** $q_\tau(x) = \boldsymbol\phi(x)^\top\boldsymbol\beta_\tau$ is fitted by a linear programme (lab A3). *Claim.* If the model has an intercept, a minimiser leaves $N^-$ negative and $N^0$ zero residuals with $N^- \le n\tau \le N^- + N^0$. *Derivation.* Raising the intercept by a small $\epsilon$ changes the summed loss by $\epsilon\,[(1 - \tau)(N^- + N^0) - \tau N^+]$, lowering it by $\epsilon\,[\tau(N^+ + N^0) - (1 - \tau)N^-]$. At a minimum neither is negative; with $N^+ + N^0 + N^- = n$ these are the two inequalities. $\qquad\blacksquare$ At a vertex of the programme $N^0 = p$, the number of coefficients (for data in general position): **the share of training points below a fitted quantile line is $\tau$ to within $p/n$, whatever the data.**

**A restricted class, and crossing.** If the class does not contain $q_\tau(x)$, the minimiser is the best approximation in expected pinball loss. It need not be a quantile of anything at a given $x$. Each level is a separate fit, and two lines with different slopes cross somewhere. *Claim (rearrangement).* If $\tau_1 < \tau_2$ and $q_1 > q_2$, exchanging the two values lowers the summed loss by $(\tau_2 - \tau_1)(q_1 - q_2)$ for every outcome $y$. *Derivation.* $\rho_{\tau_2}(y - q) - \rho_{\tau_1}(y - q) = (\tau_2 - \tau_1)(y - q)$ for any $q$. The loss after the exchange minus the loss before is therefore $(\tau_2 - \tau_1)(y - q_1) - (\tau_2 - \tau_1)(y - q_2) = -(\tau_2 - \tau_1)(q_1 - q_2)$. $\qquad\blacksquare$ Sorting the fitted quantiles of each case never hurts.

**The scores of Week 1.11 are pinball losses.** The interval score of a central $1 - \alpha$ interval $[l, u]$ is $\tfrac2\alpha\big[\rho_{\alpha/2}(y - l) + \rho_{1-\alpha/2}(y - u)\big]$, and $\mathrm{CRPS}(G, y) = 2\int_0^1\rho_\tau\big(y - G^{-1}(\tau)\big)\,d\tau$ (problem P5). For a correct Gaussian forecast the expected pinball loss at level $\tau$ is $\sigma\,\phi(z_\tau)$. Hence the expected CRPS is $2\sigma\int_0^1\phi(z_\tau)\,d\tau = \sigma/\sqrt\pi = 0.564\,\sigma$, and the expected 90 % interval score is $\tfrac{2}{0.1}\times 2\,\sigma\,\phi(1.645) = 4.125\,\sigma$: a width of $3.290\,\sigma$ and a penalty of $0.836\,\sigma$ for the misses. Dividing an interval score at 90 % by 4.125 expresses it as the standard deviation of an ideal Gaussian forecaster.

> **Why?** A colleague fits the 5 % and 95 % quantile lines and reports that 90 % of the training cells lie between them, "which validates the intervals". Why is this no evidence at all, and what would be?

## 4. Result 2: the heteroscedastic Gaussian likelihood and what its variance absorbs

Model: $Y \mid x \sim \mathcal N\big(\mu(x), \sigma^2(x)\big)$. The negative log-likelihood of one observation, without the constant $\tfrac12\log 2\pi$, and its gradient in $(\mu, s)$:

$$\ell = s + \tfrac12 (y - \mu)^2 e^{-2s}, \qquad \frac{\partial\ell}{\partial\mu} = -\frac{y - \mu}{\sigma^2}, \qquad \frac{\partial\ell}{\partial s} = 1 - z^2 .$$

It is the logarithmic score of Week 1.11, which is proper: if the family contains the truth, minimising it recovers the truth. A *homoscedastic* model fixes $\sigma$ and reduces to least squares.

**Assumptions.** **H1** $Y$ has conditional mean $m(x)$ and finite conditional variance $v(x)$. Normality of $Y$ is not assumed. **H2** The mean output is some function $\mu(x)$, not necessarily $m(x)$; the variance output is unrestricted.

**Claim.** (a) For the given $\mu$, the expected loss is minimised by $\sigma^2(x) = v(x) + \big(\mu(x) - m(x)\big)^2$, and then $\mathbb E[z^2 \mid x] = 1$. (b) The expected loss at that minimum is $\tfrac12\log\big(v + (\mu - m)^2\big) + \tfrac12$, so it is minimised over $\mu$ by $\mu = m$. (c) The gradient with respect to $\mu$ is the residual weighted by $1/\sigma^2(x)$.

*Derivation.* $\mathbb E[(Y - \mu)^2 \mid x] = v + (\mu - m)^2$, as for the quadratic loss in Week 1.12. So $\mathbb E[\ell \mid x] = s + \tfrac12\big(v + (\mu - m)^2\big)e^{-2s}$. Its derivative in $s$, $1 - \big(v + (\mu - m)^2\big)e^{-2s}$, changes sign from negative to positive at $e^{2s} = v + (\mu - m)^2$: a minimum, at which $\mathbb E[z^2 \mid x] = 1$. Substituting gives (b). (c) is the gradient above. $\qquad\blacksquare$

**What it means.**

- The fitted variance is the spread of the data around *the model's own mean*: the noise plus the square of the mean's error. A biased mean is reported as noise. With a bias of one noise standard deviation the reported $\sigma$ is $\sqrt2$ times the noise and the loss is worse by $\tfrac12\log 2 = 0.347$ nats only.
- $\mathbb E[z^2] = 1$ holds for every mean function. A reduced chi-square of one, or a correct coverage, therefore does not validate the mean. One-sided misses do show the bias (lab A4), and so does any score that is compared with a better mean.
- Absorbed misfit is systematic. It is the same for all cases at the same $x$, so it does not average out, and $\sigma/\sqrt n$ is wrong for the mean of $n$ such cases, as for the fixed pattern of Week 1.5.
- **The known failure of training.** By (c), a case to which the model currently assigns a large variance pulls weakly on the mean. Where the mean starts poorly, the variance grows to absorb the misfit by (a), the pull weakens further, and gradient training can settle on "poor mean, large variance" in regions where a better mean was available. The loss permits it: per observation the Hessian in $(\mu, s)$ has determinant $-2(y - \mu)^2/\sigma^4 < 0$, so $\ell$ is not convex in these parameters. The size of the effect depends on the unit of $y$ (lab B2). Week 3.1, *Overconfidence and aleatoric modelling*, treats this failure and its remedies in depth; this week uses two simple ones, a least-squares warm-up and the natural gradient.
- With a flexible model the likelihood is unbounded: $\mu(x_i) = y_i$ and $\sigma(x_i) \to 0$ at one training point sends $\ell \to -\infty$. Bound $s$ from below or regularise.

## 5. Three more constructions

**Mixture density network.** $p(y \mid x) = \sum_{k=1}^K\pi_k(x)\,\mathcal N\big(y; \mu_k(x), \sigma_k^2(x)\big)$, with all $3K$ functions the outputs of one network, trained on $-\log p(y \mid x)$. It can represent skewed and two-peaked conditional distributions, which one Gaussian cannot. The gradient for a component mean is $-\gamma_k\,(y - \mu_k)/\sigma_k^2$ with the responsibility $\gamma_k = \pi_k\mathcal N_k/\sum_j\pi_j\mathcal N_j$: the weighting of Result 2(c) again, and the unbounded likelihood again, now for any single component. The predictive variance is $\sum_k\pi_k\sigma_k^2 + \sum_k\pi_k(\mu_k - \bar\mu)^2$ (law of total variance). The two terms are within and between components of one fitted density; neither is an epistemic uncertainty.

**Quantile regression forest.** A random forest predicts $\hat\mu(x) = \sum_i w_i(x)\,y_i$, where $w_i(x)$ is the share, averaged over trees, of the leaf containing $x$ that training point $i$ occupies. Meinshausen's forest keeps the weights and returns the weighted empirical distribution $\hat G(y \mid x) = \sum_i w_i(x)\,\mathbb 1\{y_i \le y\}$. No distributional form is assumed. Every predicted quantile is a training target, so nothing outside their range is ever predicted.

**Natural-gradient boosting.** Boosting adds, at each stage, a small tree fitted to the negative gradient of the loss. NGBoost does this for the parameters of a distribution. *Claim.* For the Gaussian in $(\mu, s)$ the Fisher information is $\mathrm{diag}(1/\sigma^2,\ 2)$, and the natural gradient, the gradient multiplied by its inverse, is $\big({-(y - \mu)},\ \tfrac12(1 - z^2)\big)$. *Derivation.* Under the model $z \sim \mathcal N(0, 1)$: $\mathbb E[(\partial\ell/\partial\mu)^2] = \mathbb E[z^2]/\sigma^2 = 1/\sigma^2$; $\mathbb E[(\partial\ell/\partial s)^2] = \mathbb V[z^2] = 2$; the cross term $-\mathbb E[z(1 - z^2)]/\sigma$ vanishes because odd moments do. $\qquad\blacksquare$ The factor $1/\sigma^2$ of Result 2(c) is gone: the mean moves by a fixed fraction of the residual in any unit. **The `ngboost` package is not installed in the course environment. The lab implements this update in a few lines on scikit-learn trees, without the package's line search, and its results describe that minimal version only.**

## 6. Result 3: what a test split measures

Cells of one field are not independent cases. Something that varies smoothly on the ground and is not among the predictors (here the fluorescence yield of the canopy) is nearly the same for a held-out cell and its training neighbours. A cartoon that can be solved:

**Assumptions.** **S1** $Y = f(x) + b + \varepsilon$, with $\varepsilon \sim \mathcal N(0, \sigma_\varepsilon^2)$ independent between cells, and $b$ constant within a block and $\mathcal N(0, \sigma_b^2)$ across blocks, independent of $x$. **S2** The model has learned $f$ and, through neighbours or smooth predictors, the level $b$ of every block that contributed training cells. **S3** Its intervals are $\pm z\,\sigma_\varepsilon$ with $z = z_{1-\alpha/2}$, the spread it saw around its own fit.

**Claim.** (a) For held-out cells of blocks that are in the training set, the coverage is $1 - \alpha$. (b) In a block that is not, the coverage is $c(b) = \Phi(z - b/\sigma_\varepsilon) - \Phi(-z - b/\sigma_\varepsilon)$, and its average over blocks is $2\,\Phi\big(z/\sqrt{1 + \lambda}\big) - 1$. (c) A coverage estimated from $K$ held-out blocks of $m$ cells has variance $\mathbb V_b[c(b)]/K + \mathbb E_b[c(1 - c)]/(Km)$. The first term does not shrink with $m$.

*Derivation.* (a) The error is $\varepsilon$. (b) The error is $b + \varepsilon$; given $b$, the interval covers when $-z\sigma_\varepsilon - b \le \varepsilon \le z\sigma_\varepsilon - b$. Over blocks, $b + \varepsilon \sim \mathcal N\big(0, \sigma_\varepsilon^2(1 + \lambda)\big)$. (c) Law of total variance for the mean of $Km$ indicators, conditioning on the block levels. $\qquad\blacksquare$

**What it means.**

- A random split tests (a): interpolation inside the sampled population. A blocked split tests (b): transfer to a unit that was not sampled. They are estimates of different quantities, and the one to report is fixed by the question. Nominal 90 %: $\lambda = 0.5$ gives 0.821, $\lambda = 1$ gives 0.755, $\lambda = 3$ gives 0.589. Within one block at $b = 2\sigma_\varepsilon$ the coverage is 0.361.
- The model's width does not change between (a) and (b): it is a function of $x$, and $x$ did not change. Distributional regression estimates the spread it has seen. It has no term for "this place may differ", which is the between-session variance of Week 1.10 under another name. The honest predictive for a new block has variance $\sigma_\varepsilon^2 + \sigma_b^2$, and $\sigma_b^2$ can only be estimated from several blocks.
- By (c) the number of test cases is of the order of the number of blocks. For $\lambda = 1$ the block coverages have a standard deviation of 0.172; with 16 blocks the standard error is 0.043, whatever the number of cells. The binomial standard error for 4096 independent cells would be 0.007.
- How large a block must be is set by the range over which the *residuals* are correlated (Roberts et al.). Blocks much smaller than that range leave neighbours on both sides of the split, and the blocked estimate equals the random one.

> **Why?** The same model, on the same data, scores 0.92 under a random split and 1.11 under a blocked one. A reviewer asks which of the two is "the error of the model". Answer.

## 7. The area of applicability

Meyer & Pebesma ask of every prediction location whether the model has seen predictors like it. Standardise the predictors, weight each by its importance in the model, and let $d_k$ be the distance from location $k$ to the nearest training point and $\bar d$ the mean distance between training points. The **dissimilarity index** is $\mathrm{DI}_k = d_k/\bar d$. The threshold is taken from the training data themselves: the DI of each training point with respect to training points in *other* cross-validation folds, and of these values an upper quantile or the largest that is not an outlier. The **area of applicability** is where the DI does not exceed the threshold.

The index is a distance in predictor space. It detects predictors unlike the training data (covariate shift: the sparse patch of the lab). It cannot detect a change of the relation between predictors and target with ordinary predictors (the block level $b$ of Result 3), because no function of $x$ changes. It is a necessary check and not a sufficient one. The threshold depends on the folds used, so the area is a property of a model, its training set and its validation design. The outlier rule and the weights are choices; the lab states the ones it makes.

## 8. Worked example

All numbers below are from the synthetic field of the lab ($64 \times 64$ cells, a teaching model; nothing was verified on real data). Central 90 % intervals, four-fold cross-validation, every cell predicted once. The rows of the two networks can change in the second decimal on another processor; the order of the methods did not.

| Method | Coverage, random | Coverage, blocked | Width, random | Interval score, random | Interval score, blocked |
|---|---|---|---|---|---|
| Linear quantile regression | 0.895 | 0.846 | 0.753 | 0.923 | 1.108 |
| Quantile forest | 0.909 | 0.776 | 0.674 | 0.835 | 1.478 |
| NG boosting (own minimal version) | 0.872 | 0.747 | 0.591 | 0.865 | 1.433 |
| Gaussian network | 0.882 | 0.728 | 0.608 | 0.844 | 1.523 |
| Mixture density network | 0.885 | 0.689 | 0.595 | 0.790 | 1.702 |
| Physical retrieval with each cell's true band depth, $\pm 1.645\,u$ | 0.900 | 0.900 | 1.163 | 1.453 | 1.453 |

1. *Random split.* Every learned method is far sharper than the physical retrieval: its score of 1.453 corresponds to an ideal Gaussian $\sigma$ of $1.453/4.125 = 0.352$, the camera noise; the mixture's 0.790 corresponds to 0.192. The gain is the field itself used as a prior (problem C2).
2. *Blocked split*, blocks of $16 \times 16$ cells. The widths change by less than 7 %, the coverages fall by 5 to 20 points, and the ranking reverses: the most flexible method is best under the random split and worst under the blocked one. Three of the five are now worse than the physical retrieval, which was trained on nothing.
3. *Reading with Result 3.* Coverages of 0.846 and 0.689 correspond to $\lambda = 0.33$ and $\lambda = 1.64$ in the cartoon: the flexible method had learned more of the local level, so it has more to lose. The block coverages scatter with a standard deviation of 0.18 to 0.25, which gives a standard error of about 0.05 where the binomial interval claims 0.01. The effective number of test cells is about 60, not 4096.
4. *Area of applicability.* Under the blocked split 5 % of the cells are outside it, among them 86 % of a patch of sparse canopy; coverage outside is 0.18 to 0.36. Inside, coverage is still only 0.71 to 0.87: the block with the highest hidden yield has the worst coverage of all methods (0.14 to 0.40), and 85 % of its cells are inside the area.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| Q2, the class contains the quantile function | Best pinball approximation; crossing; coverage right on average and wrong conditionally |
| Many points near the quantile | Tail quantiles are noisy: the loss has curvature $g(q_\tau)$ |
| The Gaussian mean is right (H2 with $\mu = m$) | Misfit is reported as noise; symmetric intervals around a biased centre |
| Plain gradient training of the Gaussian likelihood | High-variance regions are under-trained (Week 3.1) |
| Targets in the training range | A forest cannot exceed it; a network extrapolates without warning |
| Test cases independent of training cases | The split measures interpolation; the binomial interval for coverage is too narrow |
| New predictors resemble the training predictors | Outside the area of applicability; inside it, a changed relation is still invisible |
| The training target is the truth | Here it is, by simulation. A real reference has its own error (Week 2.14) |

## 10. Common misconceptions

1. *"Quantile regression makes no assumptions."* None about the shape of the distribution. It assumes that the class contains the quantile function and that test cases resemble training cases.
2. *"90 % of the training points are inside the band, so the band is right."* That is the first-order condition of the fit.
3. *"The network's $\sigma(x)$ is the measurement noise."* It is the spread around the network's own mean: noise plus squared misfit.
4. *"$z^2$ averages to one, so the model is validated."* True for any mean function.
5. *"Cross-validation gives the prediction error."* It gives the error for cases related to the training data as the held-out fold is. Choose the fold to match the use.
6. *"Inside the area of applicability the stated uncertainty holds."* Inside it, the predictors are familiar. The relation may not be.
7. *"The mixture's between-component variance is the epistemic part."* It is a property of the shape of one fitted density.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Pinball loss | $R_x(b) - R_x(a) = \int_a^b(G - \tau)\,dt$; minimisers are the $\tau$ quantiles | nothing (finite mean for a finite loss) |
| Training coverage | $N^- \le n\tau \le N^- + N^0$ | linear model with intercept |
| Rearrangement | sorting crossed quantiles lowers the summed loss | none |
| Scores | interval score and CRPS are sums of pinball losses; ideal Gaussian: $0.564\,\sigma$ and $4.125\,\sigma$ at 90 % | Gaussian for the two numbers |
| Gaussian likelihood | $\sigma^2 = v + (\mu - m)^2$; $\mathbb E z^2 = 1$; gradient of $\mu$ weighted by $1/\sigma^2$ | finite variance |
| Natural gradient | Fisher $\mathrm{diag}(1/\sigma^2, 2)$; update $({-(y - \mu)}, \tfrac12(1 - z^2))$ | Gaussian in $(\mu, \log\sigma)$ |
| Split | new block: coverage $2\Phi(z/\sqrt{1 + \lambda}) - 1$; test cases $\approx$ blocks | S1–S3 |
| Applicability | $\mathrm{DI} = d_k/\bar d$ against a threshold from cross-validated training data | detects covariate shift only |

- Pinball loss, regression quantiles, the linear programme and its subgradient conditions: Koenker, *Quantile Regression*, chapters 1–2; Koenker & Bassett, Econometrica 46 (1978). Asymptotics of sample quantiles: van der Vaart, *Asymptotic Statistics*, the chapter on quantiles and order statistics. Rearrangement: Chernozhukov, Fernández-Val & Galichon, Econometrica 78 (2010).
- Scores as pinball losses: Gneiting & Raftery, Journal of the American Statistical Association 102 (2007); Gneiting & Ranjan, Journal of Business & Economic Statistics 29 (2011).
- Mean–variance networks: Nix & Weigend (1994). Mixture density networks: Bishop, *Pattern Recognition and Machine Learning*, chapter 5. Quantile regression forests: Meinshausen, Journal of Machine Learning Research 7 (2006). Natural gradient: Amari, Neural Computation 10 (1998); NGBoost: Duan et al., ICML 2020.
- Blocked cross-validation: Roberts et al., Ecography 40 (2017). Area of applicability: Meyer & Pebesma, Methods in Ecology and Evolution 12 (2021).
- Result 3 is a teaching model written for this course, not a result from the reading list. Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
