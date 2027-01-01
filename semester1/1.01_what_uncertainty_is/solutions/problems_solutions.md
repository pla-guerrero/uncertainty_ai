# Solutions — Week 1.1

Mark your committed attempt against `rubric.md` first. Read only the steps you missed. Every number here is reproduced by `tests/test_solutions.py` in this week's folder.

---

## W. The *Why?* prompts in the notes

**Section 2.3.** Given $\theta$ the draws are independent, but $\theta$ is unknown. Observing $X_1$ updates $\mu$ to a posterior over $\theta$, and that changes the predictive distribution of $X_2$: $p(x_2 \mid x_1) = \int p(x_2 \mid \theta)\, d\mu(\theta \mid x_1)$. Dependence between exchangeable variables is learning about the common parameter.

**Section 5.** A1 was used in replacing $f(x + \delta)$ by its tangent plane. A2 was used when $\mathbb{E}[\delta_i \delta_j]$ was taken to exist and called $\Sigma_{ij}$. A known bias means $\mathbb{E}[\delta] = b \ne 0$: then $\mathbb{E}[Y] \approx f(x) + \mathbf{c}^\top b$, and the estimate should be corrected by $-\mathbf{c}^\top b$. The bias is not added to $u_c$; the uncertainty of the correction is.

**Section 7.** The bias is an expectation of a polynomial of degree two in $\delta$, so it needs only second moments, which $\Sigma$ supplies for any distribution. The variance of that polynomial involves moments up to the fourth; these are not fixed by $\Sigma$ and normality supplies them ($\mathbb{E}[\delta^3] = 0$, $\mathbb{E}[\delta^4] = 3u^4$). And consistency in powers of $u$ forces the cubic term in: its covariance with the linear term is of order $u^4$, the same as the variance of the quadratic term.

**Section 8.** No. With $r = 1$ the radiance contributions add linearly with their signs: $|0.5218 - 0.5143 \times 1.2| = |0.5218 - 0.6172| = 0.0954$, which is 6.4 % of $F$ and thirteen times the 0.0075 of the matched case. Full correlation is not enough; the *relative* errors must be equal, that is, the error must be one common multiplicative factor. See P4(d).

---

## P1

(a) The cross term is $2 c_1 c_2\, r\, u_1 u_2 = 2 x_1 x_2\, r\, u_1 u_2$.

(b) Dividing by $y^2 = x_1^2 x_2^2$:

$$\left(\frac{u_c}{y}\right)^2 = \left(\frac{u_1}{x_1}\right)^2 + \left(\frac{u_2}{x_2}\right)^2 + 2r\, \frac{u_1}{x_1} \frac{u_2}{x_2} .$$

(c) With equal relative uncertainties $w$: $(u_c/y)^2 = 2w^2(1 + r)$, so $u_c/y = 0$, $\sqrt2\, w$, $2w$ for $r = -1, 0, +1$.

For $r = -1$ a relative increase of $x_1$ is always accompanied by the same relative decrease of $x_2$, so the product does not move to first order. It is not known exactly: the second-order term $\delta_1 \delta_2 = -w^2 x_1 x_2 z^2$ remains, giving a relative bias of $-w^2$ and a relative standard deviation of $\sqrt2\, w^2$.

## P2

(a) Write $x_1 = \bar g \bar a (1 + \epsilon_g)(1 + \epsilon_a) \approx \bar g \bar a (1 + \epsilon_g + \epsilon_a)$ and likewise $x_2 \approx \bar g \bar b (1 + \epsilon_g + \epsilon_b)$, with independent $\epsilon$ of variances $u_g^2, u_a^2, u_b^2$.

Relative variances: $u_g^2 + u_a^2 = 4 \times 10^{-4} + 10^{-6} = 4.01 \times 10^{-4}$, so each radiance has relative uncertainty $2.0025\,\%$.

Relative covariance: $\mathrm{Cov}(\epsilon_g + \epsilon_a, \epsilon_g + \epsilon_b) = u_g^2 = 4 \times 10^{-4}$.

$$r(x_1, x_2) = \frac{u_g^2}{\sqrt{(u_g^2 + u_a^2)(u_g^2 + u_b^2)}} = \frac{4 \times 10^{-4}}{4.01 \times 10^{-4}} = 0.9975 .$$

(b) With $p = (1, -1)$ in the relative form:

$$\left(\frac{u_c}{y}\right)^2 = (u_g^2 + u_a^2) + (u_g^2 + u_b^2) - 2u_g^2 = u_a^2 + u_b^2 = 2 \times 10^{-6},$$

so $u_c(y)/y = 0.141\,\%$. Directly: $y = a/b$ exactly, and $g$ never appears.

(c) Assuming independence: $\sqrt{2 \times 4.01 \times 10^{-4}} = 2.83\,\%$. That is too large by a factor of $2.83/0.141 = 20$.

## P3

(a) $f(x) = 1/x$, $c = f' = -1/x^2$, $H = f'' = 2/x^3$.

Bias: $\tfrac12 H u^2 = u^2/x^3$. Relative to $y = 1/x$ it is $(u/x)^2$.

Variance: first order $c^2 u^2 = u^2/x^4$. The correction of order $u^4$ is $(\tfrac12 H^2 + c\,T)u^4$ with $T = f''' = -6/x^4$:

$$\tfrac12 H^2 = \frac{2}{x^6}, \qquad c\,T = \frac{6}{x^6}, \qquad u_c^2(y) \approx \frac{u^2}{x^4}\left[1 + 8\left(\frac{u}{x}\right)^2\right] .$$

If you found $1 + 2(u/x)^2$, you took the variance of the second-order Taylor polynomial and dropped the covariance between the linear and cubic terms, which is three times larger here. A simulation with $u/x = 0.05$ gives a variance ratio of 1.020, as the factor 8 predicts, not 1.005.

(b) Bias over first-order uncertainty: $\dfrac{u^2/x^3}{u/x^2} = \dfrac{u}{x}$. It reaches 10 % at $u/x = 0.1$.

(c) A normal density is strictly positive at zero, and $\int |1/x|\, p(x)\, dx$ diverges logarithmically at $x = 0$, so the expectation does not exist. The expansion is asymptotic: it describes the distribution of $1/X$ conditional on $X$ staying away from zero, an event whose probability is $1 - O(e^{-x^2/2u^2})$. For $u/x = 0.1$ the excluded probability is of order $10^{-23}$. In practice the physical quantity is positive and its distribution is not exactly normal; the moments of the truncated distribution exist and agree with the formulas to the stated order.

## P4

(a) With $N = E_\text{out} L_\text{in} - E_\text{in} L_\text{out}$ and $D = E_\text{out} - E_\text{in}$, $F = N/D$.

$$\frac{\partial F}{\partial L_\text{in}} = \frac{E_\text{out}}{D}, \qquad \frac{\partial F}{\partial L_\text{out}} = -\frac{E_\text{in}}{D},$$

$$\frac{\partial F}{\partial E_\text{in}} = \frac{-L_\text{out} D + N}{D^2} = \frac{E_\text{out}(L_\text{in} - L_\text{out})}{D^2}, \qquad \frac{\partial F}{\partial E_\text{out}} = \frac{L_\text{in} D - N}{D^2} = \frac{E_\text{in}(L_\text{out} - L_\text{in})}{D^2} .$$

(b) Directly:

$$c_{L_\text{in}} L_\text{in} + c_{L_\text{out}} L_\text{out} = \frac{E_\text{out} L_\text{in} - E_\text{in} L_\text{out}}{D} = F,$$

$$c_{E_\text{in}} E_\text{in} + c_{E_\text{out}} E_\text{out} = \frac{E_\text{in} E_\text{out} (L_\text{in} - L_\text{out}) + E_\text{out} E_\text{in} (L_\text{out} - L_\text{in})}{D^2} = 0 .$$

By structure: $F(\lambda L_\text{in}, \lambda L_\text{out}, E_\text{in}, E_\text{out}) = \lambda F$ and $F(L_\text{in}, L_\text{out}, \lambda E_\text{in}, \lambda E_\text{out}) = F$. Differentiating each with respect to $\lambda$ at $\lambda = 1$ gives the two identities (Euler's theorem for homogeneous functions of degree one and zero).

(c) With $r = 1$ within each pair, the contributions add linearly:

$$u_c^2(F) = \big(c_{L_\text{in}} w_L L_\text{in} + c_{L_\text{out}} w_L L_\text{out}\big)^2 + \big(c_{E_\text{in}} w_E E_\text{in} + c_{E_\text{out}} w_E E_\text{out}\big)^2 = (w_L F)^2 + 0 .$$

So $u_c(F) = w_L F$: the relative uncertainty of $F$ equals that of the radiance scale, and a common irradiance error has no effect at all.

(d) $u_c(F) = \big| c_{L_\text{in}} w L_\text{in} + c_{L_\text{out}} w (1 + \eta) L_\text{out} \big| = w\, \big| F + \eta\, c_{L_\text{out}} L_\text{out} \big|$.

Numbers: $c_{L_\text{out}} L_\text{out} = -0.66667 \times 154.289 = -102.86$, so $u_c(F) = 0.005 \times |1.5 - 0.2 \times 102.86| = 0.005 \times 19.07 = 0.0954$, which is 6.4 % of $F$.

(e) What protects the retrieval is not a small calibration uncertainty but a calibration error that is the same relative factor in both bands. A 20 % mismatch between the two relative uncertainties costs a factor of thirteen. A two-camera calibration should therefore be designed so that the dominant error term is common to both bands (one reference, one reading, same geometry), and the budget must track the band-specific remainder separately, because that remainder is amplified by about $|c_{L_\text{out}} L_\text{out}|/F \approx 69$.

## P5

(a) Net signal $S = \overline{\mathrm{DN}} - \mathrm{dark} = 44\,900$ DN, and $c = L_\text{ref}/S$.

| Component | Standard uncertainty | Evaluation | Relative contribution to $c$ | Same for the second camera? |
|---|---|---|---|---|
| Noise of the mean DN | $180/\sqrt{20} = 40.2$ DN | Type A | $40.2/44\,900 = 0.0896\,\%$ | no |
| Digitisation | $0.5/\sqrt3 = 0.289$ DN per frame, $0.289/\sqrt{20} = 0.065$ DN on the mean | Type B | $0.00014\,\%$ | no |
| Dark level | 1 DN | as given | $1/44\,900 = 0.0022\,\%$ | no (each camera has its own) |
| Spectrometer radiance | $4\,\%/2 = 2\,\%$ | Type B (certificate) | $2\,\%$ | yes, if both use the same reading |

The digitisation is already contained in the observed scatter of 180 DN; listing it separately double counts. It is shown to make the point that it is negligible either way.

(b) Relative form with independent components:

$$\frac{u_c(c)}{c} = \sqrt{0.02^2 + 0.000896^2 + 0.000022^2} = 2.002\,\% .$$

(c) It cannot be done with frames. With infinitely many frames the first term vanishes and 2.000 % remains. The budget is dominated by a component that repetition does not touch.

(d) By the corollary of section 6, with the spectrometer as the common factor and $u_\text{own}^2 = 0.000896^2 + 0.000022^2$:

$$r(c_1, c_2) = \frac{0.02^2}{0.02^2 + u_\text{own}^2} = \frac{4.000 \times 10^{-4}}{4.008 \times 10^{-4}} = 0.998 .$$

This assumes the spectrometer error is the same relative factor in both bands. If its error has a band-dependent part, that part belongs with $u_\text{own}$ and lowers $r$. Given P4(e), measuring that part is the most valuable thing the calibration can do.

## P6

(a) $P(\text{red}, \text{black}) = \tfrac12 \cdot \tfrac13 = \tfrac16$. After a black first draw the urn holds one red and two black, so $P(\text{black}, \text{red}) = \tfrac12 \cdot \tfrac13 = \tfrac16$.

(b) $P(\text{red}_2 \mid \text{red}_1) = \tfrac23$, while $P(\text{red}_2) = \tfrac12 \cdot \tfrac23 + \tfrac12 \cdot \tfrac13 = \tfrac12$. They differ, so the draws are dependent.

(c) Before draw $k$ the urn holds $k + 1$ balls, so the denominators are $2, 3, \dots, n + 1$ for every sequence: their product is $(n + 1)!$. The $j$-th red drawn finds $j$ red balls in the urn, so the reds contribute numerators $1, 2, \dots, s$, product $s!$. Likewise the blacks contribute $(n - s)!$. The probability is $s!\,(n - s)!/(n + 1)!$, which depends on the sequence only through $s$: the sequence is exchangeable.

(d) Comparing with de Finetti's representation, $\int_0^1 \theta^s (1 - \theta)^{n - s}\, d\mu(\theta) = s!\,(n - s)!/(n + 1)!$ holds for all $n$ and $s$ when $\mu$ is the uniform distribution on $[0, 1]$. The urn behaves exactly like a coin whose bias was drawn uniformly once and never revealed.

## P7

(a) $\mathbb{E}[Y \mid \theta] = \theta$ and $\mathbb{V}[Y \mid \theta] = \theta(1 - \theta)$, so

$$\mathbb{V}[Y] = \underbrace{\mathbb{E}[\theta(1 - \theta)]}_{\text{aleatoric}} + \underbrace{\mathbb{V}[\theta]}_{\text{epistemic}} .$$

For the uniform prior, $\mathbb{E}[\theta] = \tfrac12$, $\mathbb{E}[\theta^2] = \tfrac13$: aleatoric $= \tfrac12 - \tfrac13 = \tfrac16$, epistemic $= \tfrac13 - \tfrac14 = \tfrac1{12}$. The sum is $\tfrac14 = \tfrac12(1 - \tfrac12)$.

(b) The posterior variance of $\theta$ is of order $1/n$, so the epistemic term tends to zero. The posterior mean tends to $\theta_0$, so the aleatoric term tends to $\theta_0(1 - \theta_0)$. Only the second can be reduced by data.

(c) The predictive probability of heads is $\tfrac12$ for both a coin known to be fair and a coin of unknown bias with a symmetric prior. The predictive distributions of a single flip are identical, so a single probability cannot reveal the split. The difference shows only in the decomposition (for the known-fair coin the epistemic term is zero and the aleatoric term is $\tfrac14$; for the uniform prior they are $\tfrac1{12}$ and $\tfrac16$) and in how the prediction changes after data. A point probability does not carry its own epistemic status.

## P8

(a) Rectangular: $P(|X| \le t) = t/a = 0.95$ gives $t = 0.95a$. With $u = a/\sqrt3$, $k = 0.95\sqrt3 = 1.645$.

(b) Triangular: $P(|X| \le t) = 1 - (1 - t/a)^2 = 0.95$ gives $t = a(1 - \sqrt{0.05}) = 0.7764a$. With $u = a/\sqrt6$, $k = 0.7764\sqrt6 = 1.902$.

(c) For both, $k = 2$ exceeds the factor needed, so "$\pm 2u$ at 95 %" is conservative: it covers 100 % for the rectangular distribution (since $2u = 1.155a > a$) and $1 - (1 - 2/\sqrt6)^2 = 96.6\,\%$ for the triangular. The claim becomes optimistic for distributions with heavier tails than the normal, where $k > 1.96$ is needed. The factor that converts $u$ into a 95 % interval is a property of the distribution's shape, which the law of propagation does not provide.
