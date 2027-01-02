# Solutions — Week 2.14

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Under A1–A3 and for any values of the two error variances, the slope of product on reference tends to $\kappa\beta \le \beta$ and the inverted reverse slope to $\beta(1 + \sigma_\epsilon^2/\beta^2\sigma_\xi^2) \ge \beta$. So the true slope lies between 0.80 and 1.14, up to sampling uncertainty, and nothing narrower can be said without a statement about the errors: if the reference were perfect the truth would be 0.80, if the product were noise-free 1.14. The interval contains 1, so the data do not contradict an unbiased product. They would if both numbers lay on the same side of 1 by more than their sampling uncertainty, for example 0.70 and 0.90: then no allocation of the scatter between the two systems can produce a slope of 1. The bracket is wide exactly when the scatter is large compared with the spread of the true values, which is the honest description of a validation over a narrow range.

**Section 5.** The independent system. The three covariances are the only information about how much each series contains of the common signal. An error shared by systems 2 and 3 is, as far as second moments go, a signal that these two contain and system 1 does not: it raises $C_{23}$ and nothing else. The estimate of the signal variance in system 1 is $C_{12}C_{13}/C_{23}$, with $C_{23}$ in the denominator, so system 1 appears to contain less signal and more error, while systems 2 and 3 appear to contain more signal and less error. It cannot do otherwise because the six moments produced by the model with a shared error are reproduced exactly by a model without one and with different error variances; the data cannot distinguish the two. Independence is an input of the method, and it has to be argued from how the systems were built and calibrated.

---

## P1

(a) $\zeta = 0.32/\sqrt{0.0225 + 0.0100} = 0.32/0.1803 = 1.78$.

(b) $E_n = 0.32/\sqrt{0.30^2 + 0.20^2} = 0.32/0.3606 = 0.89$, which is ζ divided by 2. Pass ($|E_n| \le 1$).

(c) $P(|Z| > 2) = 4.55\,\%$. Expected failures among 30: 1.4. Probability of none: $0.9545^{30} = 0.247$. A campaign in which every comparison passes is the less likely outcome of a correct budget.

(d) $\zeta = 0.32/\sqrt{0.0325 + 0.0289} = 0.32/0.2478 = 1.29$.

(e) $u(x, y) = 0.08^2 = 0.0064$, so $\zeta = 0.32/\sqrt{0.0325 - 0.0128} = 0.32/0.1404 = 2.28$. Less compatible. A shared error cancels in the difference, so the difference is expected to be smaller than for independent values, and the same 0.32 is a larger multiple of what is expected. Ignoring a positive covariance makes a comparison easier to pass.

## P2

(a) Assumptions: T1 linear calibration with a common $T$; T2 $\mathrm{Cov}(\varepsilon_j, \varepsilon_k) = 0$ for $j \ne k$; T3 $\mathrm{Cov}(\varepsilon_j, T) = 0$; T4 the same parameters at all collocations. Then $\mathrm{Cov}(x_j, x_k) = \beta_j\beta_k\sigma_T^2 + \beta_j\mathrm{Cov}(T, \varepsilon_k) + \beta_k\mathrm{Cov}(\varepsilon_j, T) + \mathrm{Cov}(\varepsilon_j, \varepsilon_k)$. T3 removes the second and third terms, T2 reduces the fourth to $\delta_{jk}\sigma_j^2$. T4 is what allows $C$ to be estimated by a sample covariance.

(b) $C_{12}C_{13}/C_{23} = \beta_1^2\sigma_T^2$, hence $\sigma_1^2 = C_{11} - C_{12}C_{13}/C_{23}$; by permutation $\sigma_2^2 = C_{22} - C_{12}C_{23}/C_{13}$ and $\sigma_3^2 = C_{33} - C_{13}C_{23}/C_{12}$. $C_{23}/C_{13} = \beta_2/\beta_1$ and $C_{23}/C_{12} = \beta_3/\beta_1$.

(c) Three systems: six moments, seven unknowns ($\beta_{1,2,3}$, $\sigma_T^2$, $\sigma_{1,2,3}^2$). The model is unchanged by $T \to T/s$, $\beta_j \to s\beta_j$, so the scale of the truth is not identified and one $\beta$ is fixed by convention; the error variances are identified. Two systems: three moments, five unknowns, four after the convention. One piece of outside knowledge is missing, for example the ratio λ of the error variances, which is what Deming regression asks for.

(d) $\sigma_1^2 = 0.2725 - 0.225 \times 0.300/0.270 = 0.2725 - 0.2500 = 0.0225$: $\sigma_1 = 0.15$. $\sigma_2^2 = 0.2125 - 0.225 \times 0.270/0.300 = 0.2125 - 0.2025 = 0.0100$: $\sigma_2 = 0.10$. $\sigma_3^2 = 0.4225 - 0.300 \times 0.270/0.225 = 0.4225 - 0.3600 = 0.0625$: $\sigma_3 = 0.25$. Scale factors $0.270/0.300 = 0.9$ and $0.270/0.225 = 1.2$. $\sigma_T = \sqrt{0.25} = 0.5$.

(e) Divide by the scale factor: 0.15, $0.10/0.9 = 0.111$, $0.25/1.2 = 0.208$. System 2 is the most precise. The comparison is only meaningful after this rescaling: an error variance in a system's own units says nothing about which system is better.

## P3

(a) Only $C_{23}$ changes, to $\beta_2\beta_3\sigma_T^2 + c$.

$\hat\sigma_2^2 = C_{22} - C_{12}C_{23}/C_{13} = \beta_2^2\sigma_T^2 + \sigma_2^2 - \beta_1\beta_2\sigma_T^2(\beta_2\beta_3\sigma_T^2 + c)/(\beta_1\beta_3\sigma_T^2) = \sigma_2^2 - c\,\beta_2/\beta_3$; likewise $\hat\sigma_3^2 = \sigma_3^2 - c\,\beta_3/\beta_2$.

$\hat\sigma_1^2 = C_{11} - C_{12}C_{13}/C_{23} = \sigma_1^2 + \beta_1^2\sigma_T^2\Big(1 - \dfrac{\beta_2\beta_3\sigma_T^2}{\beta_2\beta_3\sigma_T^2 + c}\Big) = \sigma_1^2 + \beta_1^2\sigma_T^2\,\dfrac{c}{\beta_2\beta_3\sigma_T^2 + c}$.

(b) $c = 0.5 \times 0.10 \times 0.25 = 0.0125$ and $\beta_2\beta_3\sigma_T^2 = 0.27$. $\hat\sigma_1^2 = 0.0225 + 0.25 \times 0.0125/0.2825 = 0.0336$: 0.183 instead of 0.15. $\hat\sigma_2^2 = 0.0100 - 0.0125 \times 0.75 = 0.000625$: 0.025 instead of 0.10. $\hat\sigma_3^2 = 0.0625 - 0.0125 \times 1.333 = 0.0458$: 0.214 instead of 0.25.

(c) $\hat\sigma_2^2 < 0$ when $c > \sigma_2^2\beta_3/\beta_2 = 0.0133$, an error correlation of $0.0133/0.025 = 0.53$. A negative variance estimate from a long series is evidence of a shared error, not of a perfect system.

(d) The product and the spectrometer will both be reported as more precise than they are, each by the shared covariance times a ratio of scale factors, and the independent system as less precise. The shared calibration error itself is not reported anywhere: it has become part of "the truth". The result is the opposite of what a validation should deliver, and nothing in the output warns of it.

## P4

(a) $\hat b = s_{xy}/s_{xx} \to \mathrm{Cov}(x, y)/\mathbb V[x] = \beta\sigma_\xi^2/(\sigma_\xi^2 + \sigma_\delta^2) = \kappa\beta$, because $\mathrm{Cov}(\xi + \delta, \alpha + \beta\xi + \epsilon) = \beta\sigma_\xi^2$ and $\mathbb V[\xi + \delta] = \sigma_\xi^2 + \sigma_\delta^2$ when $\xi$, $\delta$, $\epsilon$ are uncorrelated. $\hat a = \bar y - \hat b\bar x \to \alpha + \beta\mu_\xi - \kappa\beta\mu_\xi = \alpha + (1 - \kappa)\beta\mu_\xi$.

(b) $\kappa = 0.16/0.20 = 0.8$: slope 0.80, intercept $0.2 \times 1.5 = 0.30$. The line predicts 2.30 where the reference reads 2.5 and 0.70 where it reads 0.5. Both are correct as predictions of the product from the reference *reading*: among plots where the reference reads 2.5, the true value is on average $1.5 + 0.8 \times (2.5 - 1.5) = 2.3$, because a high reading is partly a positive reference error (regression to the mean), and an unbiased product reports that true value. The line describes the pair (product, reading); the question asked of a validation concerns the pair (product, truth).

(c) $s_{xy}/s_{yy} \to \beta\sigma_\xi^2/(\beta^2\sigma_\xi^2 + \sigma_\epsilon^2)$; its reciprocal is $\beta(1 + \sigma_\epsilon^2/\beta^2\sigma_\xi^2) = 1 + 0.0225/0.16 = 1.14$. Together: $0.80 \le \beta \le 1.14$ whatever the error variances are.

(d) Residual variance $= \mathbb V[y] - \mathrm{Cov}(x, y)^2/\mathbb V[x] = \beta^2\sigma_\xi^2 + \sigma_\epsilon^2 - \kappa\beta^2\sigma_\xi^2 = \sigma_\epsilon^2 + \kappa\beta^2\sigma_\delta^2$ (using $(1 - \kappa)\sigma_\xi^2 = \kappa\sigma_\delta^2$) $= 0.0225 + 0.032 = 0.0545$. Standard error $\sqrt{0.0545/(0.20\,n)} = 0.522/\sqrt n$. The interval excludes 1 on average when $1.96 \times 0.522/\sqrt n < 0.20$: $n > 26.2$, so from 27 plots on. With the 40 plots of problem zero the "significant" slope below 1 is the expected result for a perfect product.

## P5

(a) With $\mathbf w = (-b, 1)$: $\mathbf w^\top\mathbf d = -b(x - \xi) + y - a - b\xi = y - a - bx = e$, independent of $\xi$, and every $\mathbf d$ with $\mathbf w^\top\mathbf d = e$ is reached by some $\xi$. Minimise $\mathbf d^\top\Sigma^{-1}\mathbf d - 2\mu(\mathbf w^\top\mathbf d - e)$: $\Sigma^{-1}\mathbf d = \mu\mathbf w$, $\mathbf d = \mu\Sigma\mathbf w$; the constraint gives $\mu = e/(\mathbf w^\top\Sigma\mathbf w)$, and the minimum is $\mu^2\,\mathbf w^\top\Sigma\mathbf w = e^2/(\mathbf w^\top\Sigma\mathbf w)$ with $\mathbf w^\top\Sigma\mathbf w = b^2\sigma_x^2 - 2br\sigma_x\sigma_y + \sigma_y^2$.

(b) $r = 0$: $\sqrt{0.0009 + 0.0036} = 0.067$. $r = 0.5$: $\sqrt{0.0045 - 0.0018} = 0.052$. Weighted least squares uses $1/0.0009$ where the weight should be $1/0.0045$: a factor of 5.

(c) With $a = \bar y - b\bar x$: $S = n\,(s_{yy} - 2bs_{xy} + b^2s_{xx})/(\sigma_y^2 + b^2\sigma_x^2)$. The derivative vanishes when $(bs_{xx} - s_{xy})(\sigma_y^2 + b^2\sigma_x^2) = b\sigma_x^2(s_{yy} - 2bs_{xy} + b^2s_{xx})$. Expanding, the cubic terms cancel: $\sigma_x^2s_{xy}b^2 + (\sigma_y^2s_{xx} - \sigma_x^2s_{yy})\,b - \sigma_y^2s_{xy} = 0$, or with $\lambda = \sigma_y^2/\sigma_x^2$: $s_{xy}b^2 + (\lambda s_{xx} - s_{yy})\,b - \lambda s_{xy} = 0$. Positive root for $s_{xy} > 0$: $b = \big[s_{yy} - \lambda s_{xx} + \sqrt{(s_{yy} - \lambda s_{xx})^2 + 4\lambda s_{xy}^2}\,\big]/(2s_{xy})$.

(d) In the limit $s_{yy} - \lambda s_{xx} = \beta^2\sigma_\xi^2 + \sigma_\epsilon^2 - \lambda\sigma_\xi^2 - \lambda\sigma_\delta^2 = (\beta^2 - \lambda)\sigma_\xi^2$, since $\lambda\sigma_\delta^2 = \sigma_\epsilon^2$. The root is $\sqrt{(\beta^2 - \lambda)^2\sigma_\xi^4 + 4\lambda\beta^2\sigma_\xi^4} = (\beta^2 + \lambda)\sigma_\xi^2$, so $b \to 2\beta^2\sigma_\xi^2/(2\beta\sigma_\xi^2) = \beta$. The error variances cancel only because λ was their true ratio.

(e) $u(b) = \sqrt{0.0078^2 + (0.970 \times 0.03)^2} = 0.030$. $\zeta = -0.030/0.030 = -1.0$ with the common term, $-0.030/0.0078 = -3.8$ without. The fit's own uncertainty is a quarter of the total; the statement "the slope differs from 1" is an artefact of leaving out the reference's scale.

## P6

(a) $\bar D = \tfrac1K\sum_k b_k + \tfrac1{Km}\sum_{k,i}n_{ki}$, two independent means: $\mathbb V[\bar D] = \sigma_b^2/K + \sigma_w^2/(Km)$. With $\sigma^2 = \sigma_b^2 + \sigma_w^2$ and $\rho_I = \sigma_b^2/\sigma^2$: $\mathbb V[\bar D] = \dfrac{\sigma^2}{Km}\big[m\rho_I + 1 - \rho_I\big] = \dfrac{\sigma^2}{Km}\big[1 + (m - 1)\rho_I\big]$.

(b) $\rho_I = 0.0064/0.5393 = 0.0119$. Design effect $1 + 399 \times 0.0119 = 5.7$. $n_\text{eff} = 12\,000/5.7 = 2092$. Standard deviation of the grand mean $\sqrt{0.0064/30 + 0.5329/12\,000} = 0.0161$; a pixel count gives $\sqrt{0.5393/12\,000} = 0.0067$. The naive test rejects when $|Z| > 1.96 \times 0.0067/0.0161 = 0.82$: in 41 % of campaigns.

(c) $\sqrt{0.05^2/3 + 0.0161^2} = 0.033$. With three overpass means and two degrees of freedom, $t = 4.30$ and the half-width is $4.30 \times 0.033 = 0.14$: nearly 10 % of a fluorescence of 1.5, from an experiment with 12 000 pixels.

(d) $\mathbf w_A - \mathbf w_B$ has $n_A$ entries $1/n_A - 1/n_B$ and $n_B - n_A$ entries $-1/n_B$. Sum of squares: $n_A(1/n_A - 1/n_B)^2 + (n_B - n_A)/n_B^2 = 1/n_A - 2/n_B + n_A/n_B^2 + 1/n_B - n_A/n_B^2 = 1/n_A - 1/n_B$. Times $\sigma_s^2$: $0.09 \times (1/9 - 1/225) = 0.0096$, $u_\text{rep} = 0.098$.

---

## C1

$\hat F = \big[L_\text{in}(1 + \varepsilon_\text{in}) - d\,L_\text{out}(1 + \varepsilon_\text{out})\big]/(1 - d)$ with $L_\text{in} = dR + F_\text{LED}$, $L_\text{out} = R + F_\text{LED}$, $R = rE_\text{out}/\pi$. The error-free part is $F_\text{LED}$. The rest is $\big[dR(\varepsilon_\text{in} - \varepsilon_\text{out}) + F_\text{LED}(\varepsilon_\text{in} - d\,\varepsilon_\text{out})\big]/(1 - d)$. So the intercept is $G\,\varepsilon_d$ with $G = rE_\text{in}/(\pi(1 - d)) = 101.86$, and the slope is $1 + (\varepsilon_\text{in} - d\varepsilon_\text{out})/(1 - d) = 1 + \varepsilon_c + \dfrac{1 + d}{2(1 - d)}\varepsilon_d$. This is the decomposition of Week 1.6 read off a line: the differential mode, amplified a hundredfold, is the intercept; the common mode is the slope.

Numbers: intercept $101.86 \times 0.001 = 0.102$ (6.8 % of $F = 1.5$); slope $1 + 0.02 + 1.167 \times 0.001 = 1.0212$. The slope's departure of 2.1 % is below the LED's 3 %: not detectable ($\zeta = 0.71$). The intercept does not involve the LED's scale at all, and 0.102 is three times the noise of a 400-pixel cell mean (0.032 in the lab's simulation): detectable, provided the band depth of the overpass is right, since an error of the depth produces the same signature. The dark or switched-off target is the sharper test, and it tests the mode that matters.

## C2

$1 - 0.9545^{30} = 0.75$: three campaigns in four show at least one "failure" with a correct budget. For a 5 % chance of any false alarm, test each at $0.05/30$ two-sided (Bonferroni, Week 1.4): $|\zeta| > 3.14$. The conventional action limit of 3 is close to this for a campaign of this size.

## C3

The differences have standard deviation $\sigma$ and are divided by $f\sigma$: ζ has standard deviation $1/f$. The expected negative log-score of the statement $\mathcal N(0, f^2\sigma^2)$ is $\ln(f\sigma) + \sigma^2/(2f^2\sigma^2)$ plus a constant; subtracting the value at $f = 1$ gives a loss of $\ln f + 1/(2f^2) - 1/2$. For $f = 2$: $0.693 + 0.125 - 0.5 = 0.32$ nats. For $f = 1/2$: $-0.693 + 2 - 0.5 = 0.81$ nats. Understating by a factor of two costs two and a half times as much as overstating by the same factor: the logarithmic score (Week 1.11) punishes overconfidence harder. The histogram of $\Phi(\zeta)$ is the probability integral transform: humped in the middle for $f = 2$ (ζ too narrow), U-shaped for $f = 1/2$, where 32 % of the scores lie beyond $\pm 2$ instead of 4.6 %.
