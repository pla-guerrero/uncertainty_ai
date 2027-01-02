# Solutions — Week 3.5

Mark your committed attempt against `rubric.md` first. Analytic numbers are reproduced by `tests/test_solutions.py`, lab numbers by `tests/test_lab.py`.

---

## W. The *Why?* prompts

**Section 3.** The estimate of $v_\text{init}$ has converged: with fifty members $s^2$ is a precise estimate of how much repeated training varies. Precision of an estimate says nothing about whether it is an estimate of the right thing. The error of the mean has converged too, to $b^2 + v_\text{data}$, and that is what makes it fall so little: with the rounded numbers of section 10 from $\sqrt{0.00364} = 0.0603$ at five members to $\sqrt{0.00351} = 0.0592$ at fifty. Both numbers settle, at different values, because the members share their training data and their inductive bias.

**Section 6.** The spread of a prediction is the covariance of the weights seen through the derivative of the output: $\mathbf j^\top C\mathbf j$. For inputs unlike the training data $\mathbf j$ has large components along directions of small $h$. A posterior has large variance there, $\sigma^2/(Nh)$, and the product is large. The cloud of SGD has about the same variance $\eta s_r^2/2B$ in every direction that the minibatch gradients excite, and less where they excite nothing. Its contribution from the directions of small $h$ is therefore the same per unit of $\mathbf j$ as from the others, and the spread grows only with the length of $\mathbf j$. Tuning $\eta$ on validation data multiplies the cloud by one factor. It sets the size where the validation data are and leaves the shape.

---

## P1

(a) $\bar f = 1.50$. Average squared error $0.0156$; ambiguity $0.0056$; squared error of the mean $0.0156 - 0.0056 = 0.0100$.

(b) $\mathcal A/2\sigma^2 = 0.0056/0.02 = 0.28$ nats.

(c) $s^2 = 0.0168/2 = 0.0084$; standard deviation $\sqrt{0.01 + 0.0084} = 0.136$.

(d) The second member, which is exactly right. No contradiction: (a) compares the mean with the average member. One cannot know beforehand which member will be right at which pixel.

## P2

(a) $\sum_mw_m(f_m - y)^2 = \sum_mw_m\big[(f_m - \bar f)^2 + 2(f_m - \bar f)(\bar f - y) + (\bar f - y)^2\big]$. The factor $(\bar f - y)$ does not depend on $m$, and $\sum_mw_m(f_m - \bar f) = \bar f - \bar f = 0$. The last term sums to $(\bar f - y)^2$. Rearrange. Non-negative weights are needed only to conclude that the ambiguity is not negative.

(b) $\mathbb E(\bar f - g)^2 = (\mathbb E\bar f - g)^2 + \mathbb V[\bar f]$, because the cross term $2(\mathbb E\bar f - g)\,\mathbb E[\bar f - \mathbb E\bar f]$ vanishes. $\mathbb E\bar f - g = \bar b$. $\mathbb V[\bar f] = M^{-2}\big[\sum_m\mathbb V[f_m] + \sum_{m \ne l}\mathrm{Cov}(f_m, f_l)\big] = M^{-2}\big[M\bar v + M(M - 1)\bar c\big]$.

(c) All members have the same distribution, so $\bar b = b$ and $\bar v = \mathbb V[f_m] = v_\text{data} + v_\text{init}$ (law of total variance). For $m \ne l$, $\mathrm{Cov}(f_m, f_l \mid \mathcal D) = 0$ and both conditional means are the same function of $\mathcal D$, so $\bar c = \mathbb V_{\mathcal D}[\mathbb E(f_m \mid \mathcal D)] = v_\text{data}$. Then $(v_\text{data} + v_\text{init})/M + (1 - 1/M)v_\text{data} = v_\text{data} + v_\text{init}/M$. Given $\mathcal D$ the members are an independent sample from one distribution, so $\mathbb E[s^2 \mid \mathcal D] = \mathbb V[f_m \mid \mathcal D]$; average over $\mathcal D$.

(d) $\sqrt{0.00425} = 0.065$; $\sqrt{0.00349 + 0.00015} = 0.060$; $\sqrt{0.00349} = 0.059$. The reported spread is $\sqrt{0.00076} = 0.028$, less than half the error of the five-member mean.

## P3

(a) $\mathbb E[YP_m] = \mathbb E\big[P_m\,\mathbb E[Y \mid P_m]\big] = \mathbb E[P_m^2]$ and $\mathbb E\bar P = \mathbb EY$. So $\mathbb E[Y\bar P] = \mathbb E\big[\overline{P_m^2}\big] = \mathbb E\mathcal A + \mathbb E[\bar P^2]$ by the ambiguity decomposition with $y = 0$. Subtract $(\mathbb E\bar P)^2$: $\mathrm{Cov}(Y, \bar P) = \mathbb E\mathcal A + \mathbb V[\bar P]$. Divide by $\mathbb V[\bar P]$.

(b) $\mathbb V[\bar P] = v/M$, $\mathbb E\mathcal A = v - v/M$, slope $1 + (M - 1) = M$. The pool of $M$ independent calibrated forecasters understates its deviations from the base rate by a factor of $M$, in the sense of the linear fit.

(c) $0.0270$ and $0.0270$; slope 2. The lab measures 2.00.

(d) The result assumes $\mathbb E[Y \mid P_m] = P_m$. Over-confident members have a slope below 1: their forecasts are too far from the base rate. Averaging pulls forecasts towards the centre and raises the slope, which brings it nearer to 1 and can overshoot. The sign of the effect on calibration depends on where the members start.

## P4

(a) $x_{t+1} = (1 - \eta h)x_t - \eta\zeta_t$ with independent terms: $V_{t+1} = (1 - \eta h)^2V_t + \eta^2c$. This converges if $\lvert1 - \eta h\rvert < 1$, that is $0 < \eta h < 2$, to $V = \eta^2c/\big(1 - (1 - \eta h)^2\big) = \eta c/\big(h(2 - \eta h)\big)$.

(b) $V = \eta\sigma^2/\big(B(2 - \eta h)\big)$. Equal to $\sigma^2/(Nh)$ when $\eta Nh = B(2 - \eta h)$: $h = 2B/\big(\eta(N + B)\big) = 50/8.75 = 5.7$. One curvature only.

(c) The ratio of the variances is $\eta Nh/\big(B(2 - \eta h)\big)$: $0.857$ at $h = 5$ and $0.0075$ at $h = 0.05$. Standard deviations: $0.93$ and $0.087$.

(d) No. For small $\eta h$ the ratio is proportional to $\eta h$: a step that is right for $h = 0.05$ would be $2B/(h(N + B)) = 5.7$, for which $\eta h = 29$ at $h = 5$, and the iteration diverges. A preconditioner that gives each direction its own step could.

## P5

(a) $\tfrac12v\begin{pmatrix}1 & 0\\0 & 1\end{pmatrix} + \tfrac12v\begin{pmatrix}1 & -1\\-1 & 1\end{pmatrix} = v\begin{pmatrix}1 & -\tfrac12\\-\tfrac12 & 1\end{pmatrix}$.

(b) Snapshots: $v + v - 2v = 0$. SWAG: $2v - v = v$. The iterates never changed $f$; the SWAG samples do.

(c) Snapshots: $4v$. SWAG: $2v + v = 3v$.

(d) The factorised posterior removes all correlation and gives $2v$ in both cases. SWAG is half-way: $v$ between 0 and $2v$, and $3v$ between $4v$ and $2v$. As in Week 3.3, combinations held fixed by cancellation get too much variance and free ones too little, here relative to the cloud of iterates, which is itself not the posterior.

## P6

(a) $V_N = 1/(1 + 150 \times 0.5/0.01) = 1/7501 = 1.33 \times 10^{-4}$; standard deviation $0.0115$.

(b) The second weight has no effect at the training inputs, so the data leave it at its prior, variance 1, uncorrelated with the output weight. It adds $0.4^2 = 0.16$: $\sqrt{0.000133 + 0.16} = 0.40$. The stated uncertainty differs by a factor of 35.

(c) The prior of the linearised network is a sum of two independent Gaussian processes, with kernel $c_1$ from the last layer and $c_2$ from the others. For a predictor $\mathbf u^\top\mathbf y$ the mean squared error under the prior is $\mathbb E(f_{1\ast} - \mathbf u^\top\mathbf y_1)^2 + \mathbb E(f_{2\ast} - \mathbf u^\top\mathbf f_2)^2$, with $\mathbf y_1 = \mathbf f_1 + \boldsymbol\varepsilon$. The second term is not negative, so for every $\mathbf u$ the sum is at least the first term, and its minimum is at least the minimum of the first term. The minima are the two posterior variances.

(d) The computation cannot decide. The weight in (b) contributes its prior, and whether $1/a = 1$ is a sensible variance for it is an assumption. One would need data, or physics, from the region where the direction matters: a flight in the other season. In the lab the GLM width was 2.6 times the error in distribution and the last-layer width was right; under the strong shift the last-layer width was near the error and the GLM width was 3.8 times the error.

---

## C1

All targets are scaled by 1.02, so every member learns a function that is 2 % too high: an error of $0.03$ at $F = 1.5$, the same in all members. It is part of $b$. The spread does not change. Averaging does not reduce it, and more members or more pixels from the same reference do not either. State it as its own line of the budget (a common-mode effect, Week 1.6), and add in quadrature what is independent of it: $\sqrt{0.03^2 + u^2}$, where $u$ is the error of the function from other causes. Using the spread for $u$ gives $\sqrt{0.03^2 + 0.028^2} = 0.041$, and this is still too small, because the spread omits $v_\text{data}$ and the remaining bias.

## C2

$(1 - 0.79)/M \le 0.1 \times 0.79$ gives $M \ge 2.66$: three members. In Week 1.5 averaging frames removes read noise and leaves the fixed pattern; once the read noise of the average is below the pattern, more frames do not help. Different initialisations are the frames, the training set is the pattern.

## C3

In distribution $\sqrt{0.01 + 0.0666^2} = 0.120$: coverage $2\Phi(1.96/1.20) - 1 = 0.90$; factor $1.20$. After the shift $\sqrt{0.01 + 0.426^2} = 0.438$: coverage $2\Phi(1.96 \times 0.1/0.438) - 1 = 0.35$, and with the factor $0.41$. The lab finds 0.91, 1.17, 0.32 and 0.37: the errors there are not normal with one variance, and the factor was fitted on a validation sample. The lesson does not depend on it: a factor learned in distribution moves the coverage by a few per cent where sixty are missing.
