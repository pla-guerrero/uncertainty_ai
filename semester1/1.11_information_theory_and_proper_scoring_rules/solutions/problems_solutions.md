# Solutions — Week 1.11

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 5.** It is the score doing what it says. A forecast that calls an outcome a one-in-a-billion event and sees it happen has made a claim that the data contradict very strongly, and the log score reports the strength of that contradiction. Whether this is wanted depends on the use. If rare, confident failures are the costly ones (an interval used to rule something out), the severity is appropriate. If the data contain outliers that are no fault of the forecast (a corrupted validation pixel), one of them can decide a comparison, and a bounded score such as the CRPS, or a robust aggregation, is the better tool. The defect, if any, is in using one score without asking what it punishes.

**Section 7.** The budget's separation rests on stated physical causes with known structure: noise is independent from frame to frame and can be measured by repetition; a common calibration error is the same in every frame and cannot. Each term can be tested by an experiment designed for it. The ensemble's separation rests on the members' spread being a faithful posterior over models, which is an assumption about the training procedure with no experiment attached; when it fails, the two labels exchange content silently. The first is a classification of effects; the second is an accounting identity applied to a distribution of unknown quality.

---

## P1

(a) $S(p, q) - S(q, q) = \sum_y q(y)\log\dfrac{q(y)}{p(y)} = \mathrm{KL}(q\,\|\,p) \ge 0$.

(b) $\sum q\log(p/q) \le \log\sum q\cdot(p/q) = \log\sum p = \log 1 = 0$, by Jensen's inequality.

(c) $s = 0.5$: $\tfrac12\log(2\pi \times 0.25) + 2 = 2.226$. $s = 1$: $1.419$. $s = 2$: $\tfrac12\log(8\pi) + 0.125 = 1.737$. Excesses: 0.807 and 0.318.

(d) $\log 0.5 + 1/(2 \times 0.25) - 0.5 = 0.807$ and $\log 2 + 1/8 - 0.5 = 0.318$. The excess expected score is the divergence from the truth to the forecast.

## P2

(a) Stationarity of $\sum_i q_if(p_i) - \lambda\sum_i p_i$ at $p = q$: $q_if'(q_i) = \lambda$ for all $i$.

(b) Take any $a, b > 0$ with $a + b < 1$ and a distribution with $q_1 = a$, $q_2 = b$ and the rest of the mass elsewhere. Then $a\,f'(a) = \lambda = b\,f'(b)$. Since $a$ and $b$ are arbitrary, $x\,f'(x) = -c$ for all $x \in (0, 1)$, so $f(x) = -c\log x + k$. For the stationary point to be a minimum, $c > 0$.

(c) The step "any two values $a$ and $b$ occur together" needs a third outcome to absorb the remaining mass. With $K = 2$, $p_2 = 1 - p_1$, so $f(p_i)$ can encode the whole forecast and locality restricts nothing: the Brier score, $f(x) = (1 - x)^2$, is of this form and is proper without being logarithmic. Indeed $q\,f'(q) = -2q(1 - q)$ is the same for $q$ and $1 - q$, which is all that two outcomes require.

## P3

(a) $\mathbb E\lvert X - y\rvert = \int_{-\infty}^y F(t)\,dt + \int_y^\infty(1 - F(t))\,dt$ and $\tfrac12\mathbb E\lvert X - X'\rvert = \int F(1 - F)\,dt$. For $t < y$ the integrand of the difference is $F - F(1 - F) = F^2$; for $t \ge y$ it is $(1 - F) - F(1 - F) = (1 - F)^2$. Both equal $\big(F(t) - \mathbb 1\{y \le t\}\big)^2$.

(b) For a point forecast at $x_0$, $X = X' = x_0$ and the CRPS is $\lvert x_0 - y\rvert$: the absolute error.

(c) Average the kernel form over $Y$: $\mathbb E\lvert X - Y\rvert - \tfrac12\mathbb E\lvert X - X'\rvert$ with $X - Y \sim \mathcal N(0, 1 + s^2)$ and $X - X' \sim \mathcal N(0, 2s^2)$. Using $\mathbb E\lvert\mathcal N(0, v)\rvert = \sqrt{2v/\pi}$: $\sqrt{2(1 + s^2)/\pi} - \tfrac12\sqrt{4s^2/\pi} = \sqrt{2(1 + s^2)/\pi} - s/\sqrt\pi$. Values: 0.610, 0.564, 0.656.

(d) The CRPS ranks the overconfident forecast ($s = 0.5$, excess 0.046) ahead of the underconfident one ($s = 2$, excess 0.092); the log score ranks them the other way (0.807 against 0.318). Proper scores agree only on the best forecast. Which is "better" between two imperfect products depends on the score, so the score has to be chosen for the application before looking, and a comparison should report more than one.

## P4

(a) $\mathbb E S = q(1 - p)^2 + (1 - q)p^2$, with derivative $-2q(1 - p) + 2(1 - q)p = 2(p - q)$ and second derivative $2 > 0$: the unique minimum is at $p = q$, value $q(1 - q) = 0.21$.

(b) $0.7 \times 0 + 0.3 \times 1 = 0.30$.

(c) Expected linear score: $-(q\,p + (1 - q)(1 - p))$. Honest: $-(0.49 + 0.09) = -0.58$. For $p = 1$: $-0.70$, which is better. The expectation is linear in $p$ with slope $-(2q - 1)$, so it is minimised at $p = 1$ whenever $q > 1/2$: always report certainty for the more likely class.

(d) An improper one. Its optimum is the same rule (certainty for the more likely class), and any forecast on the right side of one half scores the same: it cannot distinguish 0.51 from 0.99. It measures a decision, not a probability.

## P5

(a) C: marginally $Y \sim \mathcal N(0, 1.25)$, which is C's forecast, so $F_C(Y)$ is uniform. I: given $x$, $Y \sim \mathcal N(x, 0.25)$, which is I's forecast, so the PIT is uniform for every $x$ and hence overall.

(b) An honest normal forecast has expected log score $\tfrac12\log(2\pi e\,s^2)$: I: $\tfrac12\log(2\pi e \times 0.25) = 0.726$; C: $\tfrac12\log(2\pi e \times 1.25) = 1.531$. Difference $\tfrac12\log 5 = 0.805$.

(c) $\rho^2 = \mathbb V[X]/\mathbb V[Y] = 0.8$, so $I(X; Y) = -\tfrac12\log 0.2 = 0.805$. The gap in expected log score is exactly the information about $Y$ that $X$ carries: $H(Y) - H(Y \mid X)$.

(d) $s/\sqrt\pi$: 0.282 for I and $\sqrt{1.25}/\sqrt\pi = 0.631$ for C.

## P6

(a) $\tfrac1M\sum_m\mathrm{KL}(p_m\,\|\,\bar p) = \tfrac1M\sum_m\sum_y p_m(y)\log p_m(y) - \sum_y\Big(\tfrac1M\sum_m p_m(y)\Big)\log\bar p(y) = -\tfrac1M\sum_m H(p_m) + H(\bar p)$.

(b) $\bar p = (0.55, 0.45)$: total 0.688. Members: 0.611 and 0.673, mean 0.642. Epistemic 0.046.

(c) Total $= $ aleatoric $= 0.056$, epistemic 0. The log score of the forecast is $-\log 0.01 = 4.6$. The ensemble reported near-certainty, with no uncertainty of either kind, and was wrong: the score shows it, the decomposition cannot. Uncertainty estimates describe the model's state; only a score against outcomes says whether that state deserves trust.

---

## C1

$\log p(y_{1:n}) = \sum_i\log p(y_i \mid y_{1:i-1})$: minus the log evidence is the cumulative logarithmic score of the model's sequential one-step-ahead forecasts. The log score is proper, so the evidence is a proper score of those forecasts, including the first ones, made from the prior. Leave-one-out is the log score of forecasts made from $n - 1$ observations. Both are honest scores of different forecasts: the evidence judges the model together with its prior as a forecasting system started from nothing; leave-one-out judges it at the sample size in hand.

## C2

The standardised error $(\bar y - \mu)/(s/\sqrt n)$ follows Student's $t$ with $n - 1$ degrees of freedom. Six frames: $P(\lvert t_5\rvert < 1.96) = 0.893$. Three frames: $P(\lvert t_2\rvert < 1.96) = 0.811$. The correct multipliers are 2.57 and 4.30.

## C3

$I = -\tfrac12\log(1 - 0.9944^2) = -\tfrac12\log 0.0112 = 2.25$ nats. For $\rho = 1$ it is infinite. Like the correlation coefficient, it compresses everything that matters for $F$ into how close $\rho$ is to 1, on a scale (logarithmic this time) that has no direct relation to the retrieval: the relevant quantity is the differential uncertainty $u_d = u\sqrt{2(1 - \rho)}$, multiplied by a gain of 104. A dependence measure answers "how related are the two?"; the budget asks "how large is their difference?".
