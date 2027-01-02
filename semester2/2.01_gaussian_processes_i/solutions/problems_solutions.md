# Solutions — Week 2.1

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Convenient: the variance at any point is a function of the input locations, the kernel and the noise only, so it can be evaluated before a single measurement is made. Designs can be compared on paper: where to place the runs of an emulator, how often to revisit a panel (worked example, step 4: every 13.9 min for 0.147 % under the assumed kernel). A warning: the variance cannot react to what was measured. If the readings contradict the kernel (a jump, a function rougher than assumed, a trend the zero mean does not allow), the posterior variance is exactly what it would have been for perfectly typical readings. Data enter the variance only through fitted hyperparameters, and then globally, not where the surprise occurred. The variance is a statement about prior and design; whether the data agree with the prior has to be checked separately (section 7).

**Section 5.** With a free overall scale the fitted model has $\mathbf y^\top K_y^{-1}\mathbf y = N$ by construction: the whitened training data have unit mean square whether the kernel family is right or wrong, just as residuals have the right variance once the variance has been estimated from them. A reduced chi-square of one is therefore not evidence of anything. Informative checks use predictions of data that did not determine them: held-out points, scored by coverage, PIT, log score or CRPS (Week 1.11); and the *structure* of leave-one-out or whitened residuals (trends against the inputs, clusters of the same sign), which the scale condition does not fix. Even leave-one-out is only partly independent of the fit (problem P5c).

---

## P1

(a) $k(x_\ast, x_1) = e^{-1/2} = 0.6065$; $K_y = 1 + 0.25 = 1.25$. Mean $= (0.6065/1.25) \times 1.2 = 0.4852 \times 1.2 = 0.582$. Variance $= 1 - 0.6065^2/1.25 = 1 - 0.2943 = 0.7057$; standard deviation 0.840.

(b) The off-diagonal element is $e^{-2} = 0.1353$. $K_y(1, 1)^\top = (1.25 + 0.1353)(1, 1)^\top$, so both weights are $0.6065/1.3853 = 0.4378$. Mean $= 0.4378 \times (1.2 + 0.4) = 0.7005$. Variance $= 1 - 2 \times 0.6065 \times 0.4378 = 0.4689$; standard deviation 0.685.

(c) $\sqrt{0.4689 + 0.25} = 0.848$.

(d) The weights sum to 0.876, not to one. The remaining 0.124 multiplies the prior mean, which is zero: each observation is noisy and a unit of length away, so the prior still carries weight. A predictor whose weights sum to one would need the mean to be unknown (ordinary kriging, P4c).

## P2

(a) With $\mathbf z = \mathbf a - CB^{-1}\mathbf b$: $\mathrm{Cov}(\mathbf z, \mathbf b) = C - CB^{-1}B = 0$. $(\mathbf z, \mathbf b)$ is a linear map of a normal vector, hence jointly normal, and uncorrelated jointly normal vectors are independent. Given $\mathbf b$, $\mathbf a = \mathbf z + CB^{-1}\mathbf b$ is $\mathbf z$ plus a constant. $\mathbb E[\mathbf z] = \boldsymbol\mu_a - CB^{-1}\boldsymbol\mu_b$ and $\mathrm{Cov}(\mathbf z) = A - 2CB^{-1}C^\top + CB^{-1}BB^{-1}C^\top = A - CB^{-1}C^\top$. Hence $\mathbf a \mid \mathbf b \sim \mathcal N\big(\boldsymbol\mu_a + CB^{-1}(\mathbf b - \boldsymbol\mu_b),\ A - CB^{-1}C^\top\big)$.

(b) $(\mathbf f_\ast, \mathbf y)$ is jointly normal with zero mean; $\mathrm{Cov}(\mathbf y) = K + \sigma^2I$ because $\mathbf f$ and $\boldsymbol\varepsilon$ are independent; $\mathrm{Cov}(\mathbf f_\ast, \mathbf y) = K_\ast$ because $\boldsymbol\varepsilon$ is independent of $f$; $\mathrm{Cov}(\mathbf f_\ast) = K_{\ast\ast}$. The lemma with $A = K_{\ast\ast}$, $C = K_\ast$, $B = K_y$ gives mean $K_\ast K_y^{-1}\mathbf y$ and covariance $K_{\ast\ast} - K_\ast K_y^{-1}K_\ast^\top$. A new observation is $y_\ast = f_\ast + \varepsilon_\ast$ with independent $\varepsilon_\ast$: same mean, variance plus $\sigma^2$.

(c) $V_N^{-1}V_0\Phi^\top = (V_0^{-1} + \Phi^\top\Phi/\sigma^2)V_0\Phi^\top = \Phi^\top(\sigma^2I + \Phi V_0\Phi^\top)/\sigma^2 = \Phi^\top K_y/\sigma^2$. Multiply by $V_N$ from the left and $K_y^{-1}$ from the right: $V_0\Phi^\top K_y^{-1} = V_N\Phi^\top/\sigma^2$. Then $\boldsymbol\phi_\ast^\top\mathbf m_N = \boldsymbol\phi_\ast^\top V_N\Phi^\top\mathbf y/\sigma^2 = \boldsymbol\phi_\ast^\top V_0\Phi^\top K_y^{-1}\mathbf y = \mathbf k_\ast^\top K_y^{-1}\mathbf y$, since $\mathbf k_\ast^\top = \boldsymbol\phi_\ast^\top V_0\Phi^\top$.

## P3

(a) $\log p = -\tfrac12\mathbf y^\top K_y^{-1}\mathbf y - \tfrac12\log\lvert K_y\rvert - \tfrac N2\log 2\pi$. With $\partial K_y^{-1} = -K_y^{-1}(\partial K_y)K_y^{-1}$ the first term contributes $\tfrac12\boldsymbol\alpha^\top(\partial_jK_y)\boldsymbol\alpha = \tfrac12\mathrm{tr}(\boldsymbol\alpha\boldsymbol\alpha^\top\partial_jK_y)$; with $\partial\log\lvert K_y\rvert = \mathrm{tr}(K_y^{-1}\partial K_y)$ the second contributes $-\tfrac12\mathrm{tr}(K_y^{-1}\partial_jK_y)$.

(b) $\partial K_y/\partial\sigma^2 = I$, so stationarity is $\boldsymbol\alpha^\top\boldsymbol\alpha = \mathrm{tr}K_y^{-1}$. The residual is $\mathbf y - \mathbf m = (K_y - K)K_y^{-1}\mathbf y = \sigma^2\boldsymbol\alpha$, so $\lVert\mathbf y - \mathbf m\rVert^2 = \sigma^4\boldsymbol\alpha^\top\boldsymbol\alpha$. And $N - \gamma = \mathrm{tr}\big((K_y - K)K_y^{-1}\big) = \sigma^2\mathrm{tr}K_y^{-1}$. The ratio is $\sigma^2$.

(c) $\ell \to 0$: $K_y = 1.04\,I$. Fit $-\tfrac12 \times 3.08/1.04 = -1.481$; complexity $-\tfrac32\log 1.04 = -0.059$; constant $-2.757$; total $-4.296$.
$\ell \to \infty$: eigenvalues 0.04 (twice) and 3.04. $\bar y = 1$, $\sum(y_i - \bar y)^2 = 0.08$. Fit $-\tfrac12(0.08/0.04 + 3/3.04) = -1.493$; complexity $-\tfrac12(2\log 0.04 + \log 3.04) = +2.663$; total $-1.587$.
The data prefer the long length-scale by 2.709 in log, a factor of 15. The fit terms are nearly equal, and the short length-scale even fits slightly better; the complexity term decides. "Three independent values of variance 1.04" spreads its probability over a large volume; "a common level plus noise of 0.2" predicts that the three values lie close together, and they do.

(d) Short length-scale, small noise: the scatter of the points is real structure of the function. Long length-scale, large noise: the function is smooth and the scatter is noise. The data alone cannot distinguish them when both peaks are of similar height. Report both, with their marginal likelihoods; decide with knowledge the likelihood does not have (the noise level from the camera model of Week 1.5 excludes one of them), or average the predictions with weights proportional to the evidence of each mode. Reporting only the one the optimiser happened to find is not defensible.

## P4

(a) The conditional covariance is $k_{13} - k_{12}k_{23}/k_{22} = s^2e^{-(t_3 - t_1)/\ell} - s^2e^{-(t_2 - t_1)/\ell}\,e^{-(t_3 - t_2)/\ell} = 0$. Jointly normal and uncorrelated given $f(t_2)$: independent.

(b) $\mathbf k_\ast = s^2a\,(1, 1)$, $K = s^2\begin{pmatrix}1 & a^2\\ a^2 & 1\end{pmatrix}$, $K^{-1}(1, 1)^\top = (1, 1)^\top/\big(s^2(1 + a^2)\big)$. Mean $= \dfrac{a}{1 + a^2}(y_a + y_b)$; variance $= s^2 - \dfrac{2s^2a^2}{1 + a^2} = s^2\,\dfrac{1 - a^2}{1 + a^2}$. Numbers: $a = e^{-1/3} = 0.7165$, $a^2 = 0.5134$; mean $0.4735 \times 0.10 = 0.047$; variance $0.09 \times 0.4866/1.5134 = 0.02894$, standard deviation 0.170 %. (With the reading noise of 0.05 the notes found 0.046 and 0.173.)

(c) They sum to $2a/(1 + a^2) = 0.947$. Ordinary kriging: by symmetry $\mathbf w = (\tfrac12, \tfrac12)$, prediction $(y_a + y_b)/2 = 0.050$. From the first row, $s^2(1 + a^2)/2 + \lambda = s^2a$, so $\lambda = -s^2(1 - a)^2/2 = -0.0036$. Variance $= s^2 - s^2a - \lambda = s^2(1 - a)(3 - a)/2 = 0.02913$, standard deviation 0.171 %: at the mid-point, not knowing the mean costs almost nothing. Far away $\mathbf k_\ast = 0$, $\mathbf w = -\lambda K^{-1}\mathbf 1$ and the constraint gives $\lambda = -1/(\mathbf 1^\top K^{-1}\mathbf 1) = -s^2(1 + a^2)/2$: variance $= s^2 + s^2(1 + a^2)/2 = 0.09 + 0.0681 = 0.1581$, standard deviation 0.398 % against 0.30 for simple kriging. The extra term is the variance of the estimated mean.

(d) $a_k = e^{-20/30} = 0.513$; $Q_k = s^2(1 - a_k^2) = 0.09 \times 0.7364 = 0.0663$ (standard deviation 0.257 %).

## P5

(a) Order observation $i$ first: $K_y = \begin{pmatrix}\kappa & \mathbf c^\top\\ \mathbf c & B\end{pmatrix}$. The prediction of $y_i$ from the others is, by the conditioning lemma, $\mu_{-i} = \mathbf c^\top B^{-1}\mathbf y_{-i}$ with variance $\sigma_{-i}^2 = \kappa - \mathbf c^\top B^{-1}\mathbf c$. The block inverse has first row $P_{ii}\,\big(1,\ -\mathbf c^\top B^{-1}\big)$ with $P_{ii} = 1/(\kappa - \mathbf c^\top B^{-1}\mathbf c)$. So $\sigma_{-i}^2 = 1/P_{ii}$, and $\alpha_i = [K_y^{-1}\mathbf y]_i = P_{ii}\,(y_i - \mathbf c^\top B^{-1}\mathbf y_{-i}) = P_{ii}(y_i - \mu_{-i})$.

(b) $\lvert K_y\rvert = 1.25^2 - 0.1353^2 = 1.5442$; $[K_y^{-1}]_{11} = 1.25/1.5442 = 0.8095$; $\alpha_1 = (1.25 \times 1.2 - 0.1353 \times 0.4)/1.5442 = 0.9363$. Formula: $y_1 - \mu_{-1} = 0.9363/0.8095 = 1.157$, $\sigma_{-1}^2 = 1/0.8095 = 1.235$. Directly: $\mu_{-1} = (0.1353/1.25) \times 0.4 = 0.0433$, so $1.2 - 0.0433 = 1.157$; $\sigma_{-1}^2 = 1.25 - 0.1353^2/1.25 = 1.235$. The standardised error is $1.157/\sqrt{1.235} = 1.04$.

(c) The chain-rule sum predicts each point from the points before it: the first from none, the last from all others. It is exactly the marginal likelihood, so it is what the hyperparameters were tuned to maximise. The leave-one-out sum predicts every point from all others; it is a different function of $\theta$ and not a likelihood, but it is computed from the same data through the same $K_y^{-1}$, with hyperparameters chosen to make those data typical. Two reasons why it can look fine while the intervals between the data are too narrow: the hyperparameters are shared between fit and check; and a left-out point tests the model at a training location, at the scale of the design's spacing, so it carries no information on structure finer than that spacing, which is precisely what decides the error between the points. In the lab, at 10 and 20 runs, the leave-one-out standardised errors have a standard deviation near one while the held-out ones have 3.0 and 2.4.

## P6

(a) $k_1 + k_2$: valid (the sum of two independent processes). $k_1k_2$: valid (the element-wise product of two positive semi-definite matrices is positive semi-definite, by the Schur product theorem). $k_1 - k_2$: not valid: at $x = x'$ it is zero, and for $x \neq x'$ it is $c = s^2(e^{-r^2/2} - e^{-r}) \neq 0$ in general, so the $2 \times 2$ matrix $\begin{pmatrix}0 & c\\ c & 0\end{pmatrix}$ has the eigenvalue $-\lvert c\rvert$. $\cos(x - x') = \cos x\cos x' + \sin x\sin x'$: valid, with features $(\cos x, \sin x)$ and $V_0 = I$; its matrices have rank two.

(b) $k(x, x') = \dfrac{s^2}{\ell\sqrt{\pi/2}}\displaystyle\int e^{-[(x - c)^2 + (x' - c)^2]/\ell^2}\,dc$. Complete the square: $(x - c)^2 + (x' - c)^2 = 2\big(c - \tfrac{x + x'}{2}\big)^2 + \tfrac12(x - x')^2$. The integral over $c$ is $\int e^{-2u^2/\ell^2}du = \ell\sqrt{\pi/2}$, which cancels the prefactor and leaves $s^2e^{-(x - x')^2/2\ell^2}$.

(c) $\mathbb E\big[(f(x + h) - f(x))^2\big]/h^2 = 2s^2(1 - e^{-h^2/2\ell^2})/h^2 \to s^2/\ell^2$ as $h \to 0$; equivalently $-k''(0)$. Standard deviation $3.5/1.6 = 2.19\,\%$ per degree. For the exponential kernel the same ratio is $2s^2(1 - e^{-h/\ell})/h^2 \approx 2s^2/(\ell h)$, which diverges: the process has no derivative.

(d) $\gamma = \dfrac{40}{40.03} + \dfrac{8}{8.03} + \dfrac{1.5}{1.53} + \dfrac{0.2}{0.23} + \dfrac{0.02}{0.05} = 0.999 + 0.996 + 0.980 + 0.870 + 0.400 = 4.25$. With noise variance 3: $0.930 + 0.727 + 0.333 + 0.063 + 0.007 = 2.06$. The model has not changed; the data now determine only the two directions whose prior variance is well above the noise. The effective number of parameters is a property of kernel, design and noise together, which is why a GP does not overfit when the noise grows: it stops using directions it cannot resolve.

---

## C1

$u(F) = \lvert\partial F/\partial d\rvert\,d\,u_\text{rel}(d) = 254.6 \times 0.40 \times u_\text{rel}$. Typical pixel of the GP map: $101.8 \times 0.00015 = 0.015$, or 1.0 % of $F$. Corners: $0.045$, or 3.0 %. Raw map: $0.153$, or 10 % of $F$. At the pixel scale the GP map is ten times better.

At the plot scale the raw map's errors are independent and fall by $\sqrt{100}$: 1.0 % of $F$ (as a fixed pattern in time, the same in every frame). The GP map's fall only to $0.77 \times 1.0\,\% = 0.8\,\%$. The two maps are nearly equally good for the plot mean. The GP obtained its small per-pixel uncertainty by averaging over neighbouring pixels; the plot mean averages over the same neighbours, and information cannot be used twice. Its errors are therefore correlated between neighbours, and $u/\sqrt N$ does not apply to them (Week 1.1: the variance of a mean needs the covariances). What the GP adds at the plot scale is not a smaller number but a known covariance, so that the plot's uncertainty can be computed at all; and a per-pixel map that can be used without averaging.

## C2

The standard deviation of the observed coverage under independence is $\sqrt{0.95 \times 0.05/400} = 0.011$. $195/400 = 0.4875$ is 42 standard deviations low: not consistent. All 400: the probability is $0.95^{400} = 1.2 \times 10^{-9}$: not consistent either; the intervals are too wide. To choose, use a proper score of the whole predictive distribution on the held-out runs (log score, CRPS) or the interval score, which charges width and misses together (Week 1.11); and check the largest error against the requirement, since that is what the emulator is for. The binomial calculation assumes independent trials. The errors of an emulator at nearby test inputs are strongly correlated, so 400 points are worth fewer independent checks and the tolerance on the coverage is wider than 0.011. That cannot rescue 49 %.

## C3

It is empirical Bayes (Week 1.10): the prior's parameters are estimated from the data by maximum marginal likelihood and then treated as known. The band omits the uncertainty of the hyperparameters, and with 12 points spanning two length-scales that is not small (lab A3: 90 % coverage instead of 95 %). Bernstein–von Mises (Week 1.9) is about finite-dimensional, regular models that contain the truth. Here the unknown is a function. There is no general theorem that a credible band for a function has frequentist coverage; it depends on whether the prior's smoothness matches the function's. For the hyperparameters, 500 points on the same interval are *infill*, not more length-scales: in the lab the scatter of the fitted length-scale hardly narrows from 12 to 48 points on the same interval, and narrows clearly when the interval is four times as long. The band for interpolation does improve with 500 points, for a different reason (the function is pinned down between close neighbours), and its calibration remains a question for validation, not for asymptotics.
