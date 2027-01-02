# Solutions — Week 2.10

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The share of training points below a fitted quantile line is fixed by the fit. At a minimum of the summed pinball loss of a model with an intercept, the number of negative residuals satisfies $N^- \le n\tau \le N^- + p$: the share below the 5 % line is 0.05 and the share below the 95 % line is 0.95, each to within $p/n$. With seven coefficients and 3072 training cells $p/n$ is 0.0023, so the share between the two lines, points on a line included, lies between 0.900 and 0.905 for any data and any choice of columns, including columns of random numbers. The figure of 90 % confirms that the optimiser converged. Evidence would be: coverage on cells the fit did not see; of the right kind (section 6: neighbours of training cells, or a block, a flight, a field that was left out, according to the use); checked conditionally (by noise level, by field angle, above and below separately); and a proper score, which charges for width as well.

**Section 6.** Both, for two different uses, and neither without saying which. The model, the data and the score are the same; what differs is the relation between the held-out cells and the training cells. Under the random split the neighbours of every held-out cell were in the training set, and whatever is locally constant and hidden was learned from them: 0.92 is the score for filling gaps inside this flight. Under the blocked split a held-out cell is up to eight cells from the nearest training cell: 1.11 is closer to the score for ground that was not sampled. A paper that applies the model to other fields should report the second, say how the blocks were chosen and how many there were, and should expect the score for a new field or day to be worse still, because blocks of one field share its crop, its day and its calibration. "The error of the model" does not exist apart from a statement of where it will be used.

---

## P1

(a) $0.7 \times 1.1 = 0.77$; $0.3 \times (0.8 + 0.5 + 0.3) = 0.48$; mean loss $(0.77 + 0.48)/5 = 0.25$.

(b) $0.6 - 0.7 = -0.1$, so the mean loss at 1.3 is $0.25 + 0.1 \times 0.3 = 0.28$. Between 1.6 and 2.7 the slope is $0.8 - 0.7 = 0.1$, so the mean loss at 2.7 is $0.25 + 0.1 \times 1.1 = 0.36$. The slope changes sign at 1.6: the minimiser is 1.6, the order statistic of rank $\lceil 5 \times 0.7\rceil = 4$.

(c) The slope is $0.8 - 0.8 = 0$: every point of $[1.6, 2.7]$ is a minimiser, with mean loss $(0.8 \times 1.1 + 0.2 \times 1.6)/5 = 0.24$. $n\tau = 4$ is an integer, and the sample has a whole interval of 0.8 quantiles.

(d) The level is the cost of an underestimate over the sum of the two costs: $4/5 = 0.8$, and $9/10 = 0.9$. The loss is the user's; the level follows from it.

## P2

(a) For one outcome: if $y \le a$, $\rho_\tau(y - b) - \rho_\tau(y - a) = (1 - \tau)(b - y) - (1 - \tau)(a - y) = (1 - \tau)(b - a)$, and $\mathbb 1\{y \le t\} = 1$ on $[a, b]$. If $y > b$, the difference is $\tau(y - b) - \tau(y - a) = -\tau(b - a)$, and the indicator is 0 on $[a, b]$. If $a < y \le b$, the difference is $(1 - \tau)(b - y) - \tau(y - a)$, and the integral is $-\tau(y - a) + (1 - \tau)(b - y)$. In all three cases the difference equals $\int_a^b(\mathbb 1\{y \le t\} - \tau)\,dt$. The integrand is bounded, so the expectation can be taken inside: $R(b) - R(a) = \int_a^b(G(t) - \tau)\,dt$.

By the definition of $q_\tau$ and the right-continuity of $G$: $G(t) < \tau$ for $t < q_\tau$ and $G(t) \ge \tau$ for $t \ge q_\tau$. Hence $R(a) - R(q_\tau) = \int_a^{q_\tau}(\tau - G)\,dt > 0$ for $a < q_\tau$, and $R(b) - R(q_\tau) = \int_{q_\tau}^b(G - \tau)\,dt \ge 0$ for $b > q_\tau$, with equality only if $G = \tau$ on $[q_\tau, b)$. The minimisers are $q_\tau$ and, if $G$ is flat at the height $\tau$ to the right of it, the whole closed flat stretch: exactly the points $q$ with $P(Y < q) \le \tau \le G(q)$.

(b) $\mathbb E\,\rho_\tau(Y - f(X)) = \mathbb E\big[\mathbb E[\rho_\tau(Y - f(X)) \mid X]\big] = \mathbb E[R_X(f(X))]$. By (a), applied to the conditional distribution for each $x$, $R_x(f(x)) \ge R_x(q_\tau(x))$. The inequality survives the outer expectation.

(c) $G_n$ takes the value $k/n$ on $[y_{(k)}, y_{(k+1)})$. The smallest $q$ with $G_n(q) \ge \tau$ is $y_{(k)}$ with $k = \lceil n\tau\rceil$. It is the only minimiser unless $G_n$ equals $\tau$ somewhere, which requires $n\tau$ to be an integer; then every point of $[y_{(n\tau)}, y_{(n\tau + 1)}]$ is a minimiser.

(d) $P(h(Y) \le h(q)) = P(Y \le q)$ because $h$ is strictly increasing, so the distribution function of $h(Y)$ first reaches $\tau$ at $h(q_\tau)$. With $\ln Y \sim \mathcal N(0, 0.6^2)$: median $e^0 = 1$; 0.9 quantile $e^{0.6 \times 1.2816} = 2.157$; mean $e^{0.6^2/2} = e^{0.18} = 1.197$. A quantile fitted on the logarithmic scale is transformed back by exponentiating. A mean is not: $e^{\mathbb E\ln Y} = 1$ is the median of $Y$, 16 % below its mean. Quantile models can be fitted in whatever scale makes them simple.

## P3

(a) $\partial\ell/\partial\mu = -(y - \mu)e^{-2s} = -(y - \mu)/\sigma^2$. $\partial\ell/\partial s = 1 - (y - \mu)^2e^{-2s} = 1 - z^2$.

(b) $\mathbb E[(Y - \mu)^2 \mid x] = v + (\mu - m)^2 = c$. The expected loss $s + \tfrac12 c\,e^{-2s}$ has derivative $1 - c\,e^{-2s}$, negative for $e^{2s} < c$ and positive beyond: the minimum is at $\sigma^2 = v + (\mu - m)^2$. There $\mathbb E[z^2 \mid x] = c/\sigma^2 = 1$ and the expected loss is $\tfrac12\log\big(v + (\mu - m)^2\big) + \tfrac12$.

(c) $\sigma = \sqrt{0.25^2 + 0.25^2} = 0.354$. The outcome is $\mu + 0.25 + 0.25\,Z$ and the interval is $\mu \pm 1.645 \times 0.354 = \mu \pm 0.582$. A miss above needs $Z > (0.582 - 0.25)/0.25 = 1.326$: probability 0.092. A miss below needs $Z < (-0.582 - 0.25)/0.25 = -3.326$: probability 0.0004. Coverage 0.907. The interval has the right coverage and is centred in the wrong place; practically all of its misses are on one side.

(d) Claimed: $0.354/10 = 0.035$. Actual: the bias of 0.25 is common to the hundred cells, and the noise averages to $0.25/10 = 0.025$. Root-mean-square error $\sqrt{0.25^2 + 0.025^2} = 0.251$, seven times the claim (7.1). The model's $\sigma$ was adequate per cell and is not a noise standard deviation.

## P4

(a) Under the model $z \sim \mathcal N(0, 1)$. $\mathbb E[(\partial\ell/\partial\mu)^2] = \mathbb E[z^2]/\sigma^2 = 1/\sigma^2$. $\mathbb E[(\partial\ell/\partial s)^2] = \mathbb E[(1 - z^2)^2] = \mathbb V[z^2] = 2$. $\mathbb E[(\partial\ell/\partial\mu)(\partial\ell/\partial s)] = -\mathbb E[z - z^3]/\sigma = 0$. The Fisher information is $\mathrm{diag}(1/\sigma^2, 2)$ and the natural gradient is its inverse times the gradient: $\big({-(y - \mu)},\ \tfrac12(1 - z^2)\big)$.

(b) Ordinary: $\mu \leftarrow \mu + \eta\,(y - \mu)/\sigma^2$, so the residual is multiplied by $1 - \eta/\sigma^2$. Natural: $\mu \leftarrow \mu + \eta\,(y - \mu)$, factor $1 - \eta$. The ordinary iteration overshoots when $\eta/\sigma^2 > 1$ and diverges when $\eta/\sigma^2 > 2$, that is for $\sigma^2 < \eta/2$.

(c) Ordinary, variance 19.4: factor $1 - 0.1/19.4 = 0.9948$ per step, and $0.9948^{80} = 0.66$ of the residual remains. Ordinary, variance 0.194: factor $1 - 0.515 = 0.485$, which converges quickly at first; but the fitted variance shrinks as the mean improves, and below $\sigma^2 = 0.05$ the iteration diverges. Natural: $0.9^{80} = 2.2 \times 10^{-4}$ in either unit. A change of unit by a factor $c$ multiplies $\sigma^2$ by $c^2$ and the ordinary step by $1/c^2$; the natural step is a fraction of the residual and has no unit.

(d) After 80 stages the mean has covered a third of the way, so it has a large error $\mu - m$. The variance parameter has a gradient $1 - z^2$ of order one in any unit and converges: by P3(b) it converges to the noise plus the squared error of that mean, which is what makes $z^2$ average to one and the interval cover. The optimiser has produced the "poor mean, large variance" solution, and the coverage does not reveal it.

## P5

(a) For $l \le y \le u$: $\rho_{\alpha/2}(y - l) = \tfrac\alpha2(y - l)$ and $\rho_{1-\alpha/2}(y - u) = \tfrac\alpha2(u - y)$; the sum times $2/\alpha$ is $u - l$. For $y < l$: $\rho_{\alpha/2}(y - l) = (1 - \tfrac\alpha2)(l - y)$ and $\rho_{1-\alpha/2}(y - u) = \tfrac\alpha2(u - y)$; times $2/\alpha$: $(\tfrac2\alpha - 1)(l - y) + (u - y) = (u - l) + \tfrac2\alpha(l - y)$. The case $y > u$ is the mirror image.

(b) Substitute $\tau = G(t)$, $d\tau = g(t)\,dt$, $G^{-1}(\tau) = t$, and write $H(t) = \mathbb 1\{y \le t\}$: $2\int_0^1\rho_\tau\,d\tau = 2\int(y - t)\big(G(t) - H(t)\big)\,g(t)\,dt = \int(y - t)\,\frac{d}{dt}\big(G - H\big)^2\,dt$, the derivative taken separately on $t < y$ and $t > y$. Integrate by parts on each side. The boundary terms vanish: at $t = y$ because of the factor $y - t$, and at $\pm\infty$ because $(y - t)\,G(t)^2 \to 0$ and $(y - t)\big(1 - G(t)\big)^2 \to 0$ for a distribution with finite mean. What remains is $\int(G - H)^2\,dt$.

(c) With $z = z_\tau$ and $Y = \mu + \sigma Z$: $\mathbb E\,\rho_\tau(Y - q_\tau) = \sigma\,\mathbb E\big[(Z - z)(\tau - \mathbb 1\{Z < z\})\big] = \sigma\big[-\tau z + \mathbb E[(z - Z)\mathbb 1\{Z < z\}]\big] = \sigma\big[-\tau z + z\Phi(z) + \phi(z)\big] = \sigma\,\phi(z)$, since $\Phi(z) = \tau$. Expected CRPS: $2\sigma\int_0^1\phi(z_\tau)\,d\tau = 2\sigma\int\phi(z)^2\,dz = \sigma/\sqrt\pi = 0.564\,\sigma$. Expected 90 % interval score: $\tfrac{2}{0.1}\big[\sigma\phi(-1.645) + \sigma\phi(1.645)\big] = 40 \times 0.1031\,\sigma = 4.125\,\sigma$.

(d) By symmetry the mean over the ten levels is $2 \times (0.1031 + 0.2332 + 0.3178 + 0.3704 + 0.3958)/10 = 0.2841$, and twice that is $0.5681\,\sigma$ against $0.5642\,\sigma$: 0.7 % too large. The integrand $\phi(z_\tau)$ has second derivative $-1/\phi(z_\tau) < 0$ in $\tau$: it is concave, and the midpoint rule over-estimates the integral of a concave function.

(e) $1.453/4.125 = 0.352$. (It is the physical retrieval of the lab, and 0.352 is its noise.)

## P6

(a) The prediction error in the new block is $b + \varepsilon$. Given $b$, the interval covers when $-1.645\,\sigma_\varepsilon - b \le \varepsilon \le 1.645\,\sigma_\varepsilon - b$: $c(b) = \Phi(1.645 - b/\sigma_\varepsilon) - \Phi(-1.645 - b/\sigma_\varepsilon)$. Over blocks $b + \varepsilon \sim \mathcal N\big(0, \sigma_\varepsilon^2(1 + \lambda)\big)$, so the average coverage is $2\Phi\big(1.645/\sqrt{1 + \lambda}\big) - 1$.

(b) $\lambda = 1$: $2\Phi(1.163) - 1 = 0.755$. $b = 2\sigma_\varepsilon$: $\Phi(-0.355) - \Phi(-3.645) = 0.361$.

(c) $1 + \lambda = \big(1.645/\Phi^{-1}((1 + c)/2)\big)^2$. For 0.846: $\Phi^{-1}(0.923) = 1.426$, $\lambda = 0.33$. For 0.689: $\Phi^{-1}(0.8445) = 1.013$, $\lambda = 1.64$. The flexible method has the smaller $\sigma_\varepsilon$, because under the random split it explained more of the local level; the same hidden variation between blocks is then a larger multiple of its stated spread. Sharpness gained from local structure is paid back in full when the structure is absent.

(d) Standard error $0.18/\sqrt{16} = 0.045$. $n_\text{eff} = 0.846 \times 0.154/0.045^2 = 64$. Binomial standard error for 4096 cells: $\sqrt{0.846 \times 0.154/4096} = 0.0056$, eight times smaller. The sixteen blocks are the test cases.

(e) Larger than the range over which the errors of held-out cells are correlated with those of training cells, and otherwise as small as possible, since large blocks leave few of them and remove whole ranges of the predictors from the training set. The quantity is the autocorrelation of the residuals of the random split as a function of distance: the block size must exceed the distance at which it has decayed.

---

## C1

Band: signal $1.5 \times 10^5 \times 62.6155 \times 0.003 = 28\,177$ DN; variance $0.5 \times 28\,177 + 16 = 14\,104$ DN²; standard deviation 118.8 DN, or $118.8/450 = 0.264$ in radiance. Continuum: $27\,772$ DN; variance $13\,902$ DN²; 117.9 DN, or $117.9/180 = 0.655$. Propagation through $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$: $u(F) = \sqrt{0.264^2 + 0.4^2 \times 0.655^2}/0.6 = 0.620$. Frames for 0.3: $(0.620/0.3)^2 = 4.3$, so five. The two cameras contribute equally, which is what the two exposure times were chosen for.

## C2

Precisions add: $1/0.446^2 + 1/0.338^2 = 5.03 + 8.75 = 13.78$; posterior standard deviation 0.269. Weight of the measurement $8.75/13.78 = 0.635$. Widths of the 90 % intervals: $3.29 \times 0.269 = 0.886$ with the prior, $3.29 \times 0.338 = 1.112$ without. The narrower interval is legitimate if the cell is exchangeable with the cells that defined the prior: drawn from the same field, with the same mean. That is what a learned model assumes when it is sharper than the camera noise allows, and it fails for a block, a field or a day whose mean differs: then the prior mean is wrong by an amount the interval contains no allowance for.

## C3

$\partial F/\partial d = (F - L_\text{out})/(1 - d) = -254.6$, and the depth used is too large by $0.0103 \times 0.40 = 0.00412$: the error of $F$ is $-254.6 \times 0.00412 = -1.05$, or 70 % of $F$. The depth error is $1.03/0.147 = 7.0$ times the tolerance. The regression term in the squared field angle is an empirical band depth per pixel, the remedy of Week 1.7. The difference is in what is needed: the depth map of Week 1.7 comes from a non-fluorescent reference seen through the same cameras and needs no fluorescence truth; the regression learns the same correction from training targets, so it needs reference values of $F$, and it is valid for the range of angles, brightness and depths present in them.
