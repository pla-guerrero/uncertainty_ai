# Solutions — Week 3.2

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Refuse it (1) when the inputs at prediction time are not as noisy as the training inputs: means of pixels, a binned product, another camera. The shrinkage was tuned to one noise level; on means of three or more pixels the exact retrieval is already better, and the learned model's error never falls below 0.361. (2) When differences are the result: a stress contrast, a trend, a comparison of two fields. The model compresses every contrast in $F$ by its local slope (0.58 for the straight line) and pulls every field towards the mean of the training population, so a field that differs from that population is reported as more ordinary than it is; and it lets reflectance leak into $F$. Prefer it when single pixels from the same population and at the same noise level are to be predicted one by one and the mean squared error is the criterion: 0.559 against 0.733, provided the uncertainty attached to it is the posterior one and not the propagated input noise.

**Section 4.** Verified: that the network is close to linear over the input spread at that point, so that the tangent plane computes the spread of *this network's* output correctly. That is a statement about the computation, as "more Monte Carlo draws mean a better computation, not a better measurement" was in Week 1.1. Not verified: that the network's Jacobian is the retrieval's there (it is not: the sensitivities have decayed), that the output is near the truth, or that another network trained on the same data would say the same (assumption N3). Both methods take the function as given. Out of range the function is the weakest link, and neither method looks at it.

---

## P1

(a) $\lambda = 0.75/(0.75 + 0.5368) = 0.583$.

(b) By 0.58.

(c) $\sigma_F = 0.733$; $\sqrt\lambda\,\sigma_F = 0.763 \times 0.733 = 0.559$; $\lambda\,\sigma_F = 0.427$.

(d) The error of the output has standard deviation $\sqrt\lambda\sigma_F$, the interval has half-width $1.96\,\lambda\sigma_F$, so the standardised half-width is $1.96\sqrt\lambda = 1.496$ and the coverage $2\Phi(1.496) - 1 = 86.5\,\%$.

(e) $0.1306 + 0.1816/N = 0.5368/N$ gives $N = 0.3552/0.1306 = 2.7$. From three pixels on, the retrieval is the better of the two.

## P2

(a) Least squares with intercept gives $S_{xx}^{-1}\mathbf s_{xy} \to \mathrm{Cov}(\mathbf x)^{-1}\mathrm{Cov}(\mathbf x, y)$. $\mathrm{Cov}(\mathbf x) = \Sigma_\xi + \Sigma_\delta$, the cross terms vanishing because $\boldsymbol\delta$ is uncorrelated with $\boldsymbol\xi$. $\mathrm{Cov}(\mathbf x, y) = \mathrm{Cov}(\boldsymbol\xi, \boldsymbol\beta^\top\boldsymbol\xi) + \mathrm{Cov}(\boldsymbol\xi, \epsilon) + \mathrm{Cov}(\boldsymbol\delta, \boldsymbol\beta^\top\boldsymbol\xi) + \mathrm{Cov}(\boldsymbol\delta, \epsilon) = \Sigma_\xi\boldsymbol\beta$. Hence $\hat{\boldsymbol\beta} \to (\Sigma_\xi + \Sigma_\delta)^{-1}\Sigma_\xi\boldsymbol\beta = \Lambda\boldsymbol\beta$.

(b) One input: $\hat\beta \to \beta\,\sigma_\xi^2/(\sigma_\xi^2 + \sigma_\delta^2)$. The variance of $\epsilon$ appears in neither covariance: it enters $\mathbb V[y]$ only, which least squares of $y$ on $\mathbf x$ does not use for the slope. Noise in $y$ widens the scatter of $\hat{\boldsymbol\beta}$ at finite $n$ and leaves its limit alone.

(c) $S_{xx} - \Sigma_\delta \to \Sigma_\xi$ and $\mathbf s_{xy} \to \Sigma_\xi\boldsymbol\beta$, so the product converges to $\boldsymbol\beta$ if $\Sigma_\xi$ is invertible. It needs $\Sigma_\delta$ from outside the regression data: a budget. At finite $n$ the matrix $S_{xx} - \Sigma_\delta$ can be badly conditioned or indefinite when the noise is comparable with the signal in some direction, and the corrected estimate is then much noisier than the attenuated one: bias has been exchanged for variance.

(d) Now $y = \alpha + \boldsymbol\beta^\top(\mathbf x + \boldsymbol\delta) + \epsilon$, so $\mathrm{Cov}(\mathbf x, y) = \mathrm{Cov}(\mathbf x)\boldsymbol\beta$ and the limit is $\boldsymbol\beta$. The error $\boldsymbol\beta^\top\boldsymbol\delta$ has joined the noise of $y$. Classical error is what a measuring instrument produces; Berkson error is what a set-point or an assigned group value produces.

## P3

(a) $W = \begin{pmatrix}1 & -1\\ \tfrac12 & \tfrac12\end{pmatrix}$, $\mathbf v = (2, 1)$, $\mathbf J = \mathbf v^\top D\,W$ with $D = \mathrm{diag}\big(1 - \tanh^2(W\mathbf x)\big)$. At $(1.0, 0.8)$: $W\mathbf x = (0.2, 0.9)$, $D = \mathrm{diag}(0.9610, 0.4869)$, $\mathbf J = 2 \times 0.9610\,(1, -1) + 0.4869\,(0.5, 0.5) = (2.166, -1.679)$.

(b) $u^2 = 0.01\,(4.690 + 2.818 - 2 \times 0.95 \times 2.166 \times 1.679) = 0.01 \times 0.601$, so $u = 0.0775$. Without the correlation: $\sqrt{0.01 \times 7.507} = 0.274$, 3.5 times too large. The Jacobian has opposite signs, as the FLD's has.

(c) $W\mathbf x = (2, 9)$: $D = \mathrm{diag}(0.0707, 6 \times 10^{-8})$ and $\mathbf J = (0.141, -0.141)$. Both units are saturated; the sum unit has dropped out of the product altogether. First-order propagation reports $u = 0.0045$ with the correlation: a very small uncertainty, which describes how little this function moves out there and says nothing about whether the function means anything out there.

## P4

(a) $\mathbf J\mathbf x = r\,(\mathbf J\mathbf g) + F\,(\mathbf J\mathbf 1)$. $\mathbf J\mathbf g$ is the response to a unit change of reflectance at fixed $F$ and should be zero; $\mathbf J\mathbf 1$ is the response to a unit change of $F$ at fixed reflectance and should be one. For the exact retrieval the sum is $F$ (Euler's identity).

(b) $1.650/0.660 = 2.5 = 1/d$, so $\mathbf J = 0.99\,\boldsymbol\beta$: $\mathbf J\mathbf g = 0$, $\mathbf J\mathbf 1 = 0.990$, $\mathbf J\mathbf x = 1.485$. A 2 % common error gives $0.02 \times 1.485 = 0.0297$ (exact: 0.030). Band-specific: $0.0015\sqrt{103.32^2 + 101.83^2} = 0.0015 \times 145.06 = 0.218$ (exact: 0.220). This network passes the budget through correctly to 1 %.

(c) $\mathbf J\mathbf g = 1.650 \times 152.79 - \tfrac23 \times 381.97 = 252.10 - 254.65 = -2.55$. A reflectance step of 0.1 changes the output by $-0.255$, 17 % of $F$, with no change of fluorescence. The ratio $-J_\text{out}/J_\text{in} = 0.404$ is the band depth the network has effectively learned, 1 % too large; Week 1.7 found that a 1 % error of $d$ is an error of 1.02 in $F$ at $r = 0.40$, and a quarter of that for a quarter of the reflectance. A learned retrieval has to get the ratio of its two sensitivities right to the same 0.15 % that the band depth needs.

## P5

(a) $p(x) = \int p(\xi)\,\varphi_\sigma(x - \xi)\,d\xi$ and $\tfrac{d}{dx}\varphi_\sigma(x - \xi) = \varphi_\sigma(x - \xi)\,(\xi - x)/\sigma^2$. So $p'(x) = \sigma^{-2}\int(\xi - x)\,p(\xi)\,\varphi_\sigma(x - \xi)\,d\xi = \sigma^{-2}\,p(x)\,\big(\mathbb E[\xi \mid x] - x\big)$. Divide by $p(x)$.

(b) $p(x) = \mathcal N(\mu, \tau^2 + \sigma^2)$, so $\tfrac{d}{dx}\log p = -(x - \mu)/(\tau^2 + \sigma^2)$ and $\mathbb E[\xi \mid x] = x - \tfrac{\sigma^2}{\tau^2 + \sigma^2}(x - \mu) = \mu + \lambda\,(x - \mu)$ with $\lambda = \tau^2/(\tau^2 + \sigma^2)$.

(c) $a = 2.047$: $1 - 2 \times 2.047 \times 0.0491/0.9594 = 0.791$. The straight line's 0.583 is the best single slope for the whole population, a compromise between the middle and the bounds. At the centre of a uniform population the prior is flat over $\pm 2\sigma$; a flat prior warrants no shrinkage, and the slope would be 1 were it not for the bounds, which cut the posterior's tails and cost 21 %. Near a bound the slope falls to 0.36. The shrinkage a flexible model applies is local.

## P6

(a) $\tilde p = 0.8\,p + 0.2\,(1 - p) = 0.2 + 0.6\,p$. $\tilde p = \tfrac12$ at $p = \tfrac12$: the boundary is unchanged. $\tilde p \le 0.8$: a classifier that fits the labels well is never more than 80 % confident, and that is correct for the labels it was given.

(b) $\tilde p_2 > \tilde p_1$ when $0.35\,p_1 + 0.95\,p_2 > 0.65\,p_1 + 0.05\,p_2$, that is $0.9\,p_2 > 0.3\,p_1$, or $p_2 > 0.25$. The boundary has moved into class 1.

(c) Wrong labels: $0.30 \times 0.05 + 0.35 \times 0.35 + 0.35 \times 0.05 = 0.155$. A classifier that always predicts the true class agrees with the given label when the label is right: measured accuracy 0.845.

(d) $0.8^3 + 3 \times 0.8^2 \times 0.2 = 0.896$. If the three make the same errors, the majority is right in 0.8 of the cases: a shared error is a common-mode error, and a vote removes it no more than averaging pixels removes a calibration error.

(e) $78.565 - 195.287^2/487.092 = 0.270$, standard deviation 0.519; $u(F) = 1.667 \times 0.519 = 0.865$. The population standard deviation of $F$ is 0.866: the result carries the information of the prior and nothing more, which is right, because one radiance fixes the reflectance and leaves $F$ open.

---

## C1

Weight of $y$: $0.75/(0.75 + 0.5368) = 0.583$. Posterior standard deviation: $(1/0.75 + 1/0.5368)^{-1/2} = 0.559$. They are the attenuation factor $\lambda$ and the error $\sqrt\lambda\,\sigma_F$ of the model fitted to noisy pixels: least squares on noisy inputs computes the posterior mean of a normal–normal model whose prior is the training population. With the prior's mean and variance estimated from the field itself it is the partial pooling of Week 1.10 (James–Stein).

## C2

$\mathbb E[-\log p] = \tfrac12\log(2\pi s^2) + v/(2s^2)$. (i) $s^2 = v = 0.5368$: 1.108. (ii) $s^2 = v = 0.3129$: 0.838. (iii) $s^2 = 0.1824$, $v = 0.3129$: $0.068 + 0.858 = 0.926$. Forecasters (i) and (ii) are calibrated; (iii) is overconfident by $\sqrt\lambda$. Calibration does not decide the ranking: the overconfident forecast (iii) still beats the calibrated forecast (i), because it is centred on a better point estimate. Among forecasts with the same centre, the calibrated one wins, as propriety demands. Calibration is necessary for the best score and far from sufficient.

## C3

The band-specific calibration term: the only calibration entry that enters the differential mode. Without a reference its gain is $(A + B)/2 = 103.6$, so $0.212\,\%$ of differential error gives 0.220 in $F$. With the reference the ratio of the two coefficients survives only in $1 - d_\text{eff}$, with gain $F\,d/(1 - d) = 1.0$: the same error gives 0.002. Its place is taken by the uncertainty of the reference ratio $\rho$, which must be known to 0.147 % per pixel at the time and height of the measurement, and by whatever differs between reference and target. In this week's terms: the inputs of the model change from two calibrated radiances to signals and a ratio, and the input covariance has to be rebuilt for those inputs. The budget belongs to the inputs one actually feeds in.
