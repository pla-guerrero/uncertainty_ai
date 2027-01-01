# Solutions — Week 1.10

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Two things. First, a structure: if the three levels are one session among several, the between-session spread is estimated from all sessions together and each session borrows from the rest. Second, a prior on the spread: even with one session, a half-normal prior with a scale taken from similar instruments or from the physics (how much can a filter's transmission ratio plausibly move?) turns "within a factor of twelve" into a usable statement, and makes visible how much of the answer is prior. What the week does not offer is information that is not there: three levels alone cannot verify a requirement of 0.145 %.

**Section 5.** The mixture's predictive density is a weighted sum of two densities with different means. Where the two models agree, it is as sharp as either. Where they disagree, it spreads its probability over both predictions and is therefore broad, or bimodal. It does not average the two means into a better mean, and it cannot represent an observation affected by both effects at once. It hedges between two partial explanations; the full model explains. Stacking weights near an even split are a diagnosis: the candidates are complementary, and the missing model contains both.

---

## P1

(a) $(1 - B_j)\,y_j + B_j\,\mu$, with $B_j = s_j^2/(s_j^2 + \tau^2)$ and variance $(1 - B_j)s_j^2$.

(b) $B = 0.01/0.0325 = 0.31$. Mean $0.69 \times 0.30 + 0.31 \times 0.05 = 0.223$. Standard deviation $\sqrt{0.69 \times 0.01} = 0.083$.

(c) $B = 0.09/0.1125 = 0.80$. Mean $0.20 \times 0.30 + 0.80 \times 0.05 = 0.10$. Standard deviation $\sqrt{0.20 \times 0.09} = 0.134$.

(d) The noisier session moved from 0.30 to 0.10, the precise one only to 0.22. That is reasonable: a reading of 0.30 from a session with noise 0.30 is weak evidence that the session differs from the others, while the population says deviations of that size are rare ($\tau = 0.15$).

## P2

(a) With $\phi$ the standard normal density, $\frac{d}{dx}\phi(x - \theta) = -(x - \theta)\phi(x - \theta)$. Then $\mathbb E[(X - \theta)g(X)] = -\int g(x)\,\frac{d}{dx}\phi(x - \theta)\,dx = \big[-g\phi\big]_{-\infty}^{\infty} + \int g'(x)\phi(x - \theta)\,dx = \mathbb E[g'(X)]$, the boundary term vanishing because $\phi$ decays faster than $g$ grows.

(b) $\lVert\hat{\boldsymbol\theta} - \boldsymbol\theta\rVert^2 = \lVert X - \boldsymbol\theta\rVert^2 - 2(p - 2)\sum_i(X_i - \theta_i)\dfrac{X_i}{\lVert X\rVert^2} + \dfrac{(p - 2)^2}{\lVert X\rVert^2}$. The first term has expectation $p$. For the second, the lemma in coordinate $i$ with $g_i = X_i/\lVert X\rVert^2$ gives $\mathbb E\big[1/\lVert X\rVert^2 - 2X_i^2/\lVert X\rVert^4\big]$; summing over $i$: $(p - 2)\,\mathbb E[1/\lVert X\rVert^2]$. Total: $p - 2(p - 2)^2\mathbb E[1/\lVert X\rVert^2] + (p - 2)^2\mathbb E[1/\lVert X\rVert^2] = p - (p - 2)^2\,\mathbb E[1/\lVert X\rVert^2]$.

(c) $\lVert X\rVert^2 \sim \chi^2_p$ with $\mathbb E[1/\chi^2_p] = 1/(p - 2)$: risk $p - (p - 2) = 2$.

## P3

(a) $(1 - B)X$ with $B = 1/(1 + \tau^2)$; the posterior variance per coordinate is $(1 - B) = \tau^2/(1 + \tau^2)$, so the total risk is $p\,\tau^2/(1 + \tau^2)$.

(b) Marginally $\lVert X\rVert^2 = (1 + \tau^2)\chi^2_p$, so $\mathbb E\big[(p - 2)/\lVert X\rVert^2\big] = \dfrac{p - 2}{1 + \tau^2}\cdot\dfrac{1}{p - 2} = B$.

(c) $X$: 10. Bayes rule: $10 \times 1/2 = 5$. James–Stein: $p - (p - 2)^2\,\mathbb E[1/\lVert X\rVert^2] = p - (p - 2)B = 10 - 4 = 6$. Estimating $B$ from the data costs $2B = 1$ unit of risk, out of a gain of 5. With $p = 100$ the cost would be the same 1 out of a gain of 50: the hyperparameter is learned from all coordinates, and its price does not grow with their number.

## P4

(a) $\hat\tau = 0$ when $S^2 < s^2$. $(J - 1)S^2/(s^2 + \tau^2) \sim \chi^2_7$, so the probability is $P(\chi^2_7 < 7 \times 0.04/0.0625) = P(\chi^2_7 < 4.48) = 0.28$.

(b) Known $\tau$: $\sqrt{\tau^2 + (s^2 + \tau^2)/J} = \sqrt{0.0225 + 0.0078} = 0.174\,\%$. Plug-in with $\hat\tau = 0$: $\sqrt{0 + 0.04/8} = 0.071\,\%$.

(c) $103.6 \times 0.00174 = 0.18$, or 12 % of $F$; against $103.6 \times 0.00071 = 0.073$, or 4.9 %. In more than a quarter of such calibration campaigns the plug-in budget would understate this term by a factor of 2.5.

## P5

(a) The chain rule of probability. $p(y_1) = \mathcal N(1.0;\ 0,\ 101)$: $\log = -3.231$. After $y_1$: $v = 100/101 = 0.990$, mean 0.990; $p(y_2 \mid y_1) = \mathcal N(1.4;\ 0.990,\ 1.990)$: $\log = -1.305$. Sum: $-4.537$.

(b) $\log p(y_1 \mid y_2) = \log\mathcal N(1.0;\ 1.386,\ 1.990) = -1.300$. Leave-one-out sum: $-1.305 - 1.300 = -2.606$.

(c) As $\tau^2 \to \infty$ the evidence tends to $-\infty$ (already $-5.5$ for the first term at $\tau^2 = 10^4$ and $-10.1$ at $10^8$), because $p(y_1)$ is the prediction of the first observation from the prior alone. The leave-one-out sum tends to a finite limit, $2\log\mathcal N(\cdot;\ \cdot,\ 2)$ evaluated at the two differences of $\pm 0.4$: no term in it predicts from the prior alone.

## P6

(a) Model 1: $(2\ln 0.40 + 2\ln 0.05)/4 = -1.956$. Model 2: $(2\ln 0.05 + 2\ln 0.30)/4 = -2.100$.

(b) Log evidences $-7.824$ and $-8.399$; difference 0.575; $w_1 = 1/(1 + e^{-0.575}) = 0.64$. With forty observations the difference is 5.75 and $w_1 = 0.997$.

(c) Maximise $2\ln(0.05 + 0.35w) + 2\ln(0.30 - 0.25w)$: $0.35(0.30 - 0.25w) = 0.25(0.05 + 0.35w)$ gives $w = 0.0925/0.175 = 0.529$. Mean log score of the mixture: $-1.616$, against $-1.956$ for the better single model.

(d) Stacking maximises an average over observations, which replication leaves unchanged; evidence weights exponentiate a sum over observations, which replication multiplies.

---

## C1

$B = 0.67^2/(0.67^2 + 0.98^2) = 0.32$. Remaining error $\sqrt{1 - 0.32} \times 0.67 = 0.55\,\%$. Per-pixel error of $F$ with both cameras: $103.6 \times \sqrt2 \times 0.0055 = 0.81$. With the raw flat field: 0.67 %, giving 0.98. With none: 0.98 %, giving 1.44. Shrinkage is the best of the three and still leaves half the signal as per-pixel error: a flat field from three short exposures is not good enough for single pixels, whatever is done with it.

## C2

The largest of eight noisy readings is selected partly for its noise: conditional on being the largest, its error is positive on average (the winner's curse), so the reported value overstates that session's deviation. The hierarchical estimate shrinks each reading towards the population mean by $B_j$, which removes the selection bias on average: among sessions with a given reading, the posterior mean is where their true values are centred. The extreme session remains the most deviant, but by less.

## C3

The camera is a group, the data sheet's $\mathcal N(300, 0.5^2)$ is the population, and 0.44 is the shrinkage factor $B$. Shrinkage lowers the error averaged over the population of cameras and gives intervals that cover 95 % over that population; for a particular camera far from the population mean it biases the estimate towards the mean and the interval under-covers. That is the James–Stein catch, with coverage in place of squared error: the guarantee is for the ensemble.
