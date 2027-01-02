# Solutions — Week 3.7

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** The conditional risk of the predictor is $\sigma^2(x) + (f(x) - m(x))^2$. The aleatoric variance is the first term. If the mean is badly wrong where the labels happen to be precise, those inputs are trusted first, and the front of the curve is filled with the largest errors. In lab A2 the fifth of the inputs with the smallest noise has a risk of 0.27, against 0.15 for a random choice. A correct aleatoric variance is the right ranking only for a predictor equal to the conditional mean, and a network that is wrong somewhere is not.

**Section 6.** The AUROC on a benchmark of unusual inputs measures how well a score separates two input distributions. A method that reacts to every change of every input, relevant or not, scores best; one that ignores an irrelevant input, as it should, is marked down. And nothing in the AUROC refers to $Y$, so the method chosen can be useless for the error within the familiar region and is necessarily blind to a pure concept shift. Choose by what the score is for: abstention is judged by risk–coverage and cost on data from held-out regions with labels, the alarm by its false-alarm rate and delay for the changes one fears.

---

## P1

(a) $1 - 0.70 = 0.30$. Since $0.30 > 0.25$ the rule **abstains**. Never for $c \ge 1 - 1/3 = 0.667$.

(b) 0.01; 0.015; 0.02; 0.03; 0.05. Mean $0.125/5 = 0.025$.

(c) Three plots. Cost $(0.01 + 0.02 + 0.03 + 0.04 + 0.04)/5 = 0.028$.

(d) The ranking is the same: the curve changes by nothing. The stated values are 0.0025, 0.005, 0.0075, 0.015, 0.0325, all below 0.04: **five** plots are answered, at a mean cost of 0.05. The rule believes that it pays 0.0125.

## P2

(a) Let the rule choose $a(x) \in \{1, \dots, K, \varnothing\}$. Given $x$, answer $k$ costs $1 - \eta_k(x)$ and $\varnothing$ costs $c$. The expected cost is $\int p(x)\,\kappa(a(x), x)\,dx$, where $\kappa(a, x)$ is the cost just stated. The integrand at $x$ involves the action at $x$ only and $p(x) \ge 0$, so choosing the cheapest action at each $x$ minimises the integral. The cheapest answer is $\arg\max_k\eta_k(x)$, at cost $1 - \max_k\eta_k(x)$; answer if this is at most $c$, otherwise abstain. A randomised choice costs an average of these numbers and is not cheaper.

(b) Answering costs $\mathbb E[(Y - f)^2 \mid x] = \sigma^2(x) + (m(x) - f(x))^2 = r(x)$, because the cross term $2(m - f)\,\mathbb E[Y - m \mid x]$ vanishes. By the same pointwise argument answer where $r(x) \le c$. If $f$ is free, $r(x)$ is smallest at $f = m$, and the condition is $\sigma^2(x) \le c$.

(c) With $Z = 1 - \max_k\eta_k(X)$ of density $h$, an answered case with $Z = z$ is wrong with probability $z$: $\mathcal E(t) = \int_0^t z\,h(z)\,dz$ and $\mathcal R(t) = \int_t^1 h(z)\,dz$. Hence $\mathcal E' = t\,h(t)$, $\mathcal R' = -h(t)$ and $d\mathcal E/d\mathcal R = -t$ where $h(t) > 0$. The cost $\mathcal E + c\,\mathcal R$ has derivative $(t - c)\,h(t)$: it does not rise for $t < c$ and does not fall for $t > c$, so $t = c$ is a minimiser.

## P3

(a) The cost is $\mathbb E[\min(Z, c)] = \mathbb E\int_0^c\mathbf 1\{Z > t\}\,dt = \int_0^c P(Z > t)\,dt = \int_0^c\mathcal R(t)\,dt$.

(b) $\eta(x) = 1/(1 + \mathrm e^{-2x})$. The smaller probability equals 0.1 at $2\lvert x\rvert = \ln 9$: $x_t = 1.099$. By symmetry condition on $y = +1$. Error: $P(x < -x_t) = \Phi(-2.099) = 0.0179$. Rejected: $\Phi(x_t - 1) - \Phi(-x_t - 1) = 0.521$. Cost 0.0701. With doubled logits $x_t = 0.549$: error 0.0607, rejected 0.265, cost 0.0872, which is 24 % more. Without the option: 0.159.

(c) The identity uses that a case with stated $Z = z$ is wrong with probability $z$. Under covariate shift this remains true if the stated posterior is right at *each* input, not only on average over the training inputs; the reject shares are those of the new region and the computed error share is right. Under label and concept shift the posterior changes and the number is wrong, for a pure concept shift without any change in $\mathcal R(t)$.

## P4

(a) At any $x$, $(g^\ast - g)(r - t) \le 0$: for $r \le t$ the first factor is $1 - g \ge 0$ and the second at most 0; for $r > t$ it is $-g \le 0$ and the second positive. Expectation: $\varphi^\ast R^\ast - \varphi R \le t(\varphi^\ast - \varphi)$, so $\varphi R \ge \varphi^\ast R^\ast + t(\varphi - \varphi^\ast)$. Since $R^\ast \le t$ and $\varphi \ge \varphi^\ast$, $\varphi R \ge \varphi R^\ast$.

(b) $\int_a^b\sigma^2\,dx = \big[(0.1 + 0.4x)^3/1.2\big]_a^b$. Between 0.2 and 0.5: $(0.027 - 0.005832)/1.2 = 0.01764$. Between 0 and 0.2: $(0.005832 - 0.001)/1.2 = 0.00403$, plus $0.2 \times 0.25 = 0.05$ for the squared bias.
- Threshold on $r$: answered for $0.2 \le x \le 0.5$. Cost $0.01764 + 0.7 \times 0.09 = 0.0806$.
- Threshold on $\sigma^2$: answered for $x \le 0.5$. Cost $0.00403 + 0.05 + 0.01764 + 0.5 \times 0.09 = 0.1167$.
- Always answering: $(0.125 - 0.001)/1.2 + 0.05 = 0.1533$.

## P5

(a) Old odds $0.7/0.3 = 2.33$ at prior odds 1. New prior odds $0.1/0.9 = 0.111$: new odds 0.259, probability 0.206. It is a label shift. The decision changes from stressed to healthy, for an image that looks the same.

(b) $\lambda\sigma^2 = 4 \times 0.0225 = 0.09$.

(c) The test sees data from $P$, and new inputs drawn from $\tilde P_X$. In a pure concept shift $\tilde P_X = P_X$. The joint distribution of all it sees is the same with and without the shift, hence so is its probability of rejecting: power equals level.

(d) $\Phi(1/\sqrt2) = 0.760$; $\delta = 2\Phi(0.5) - 1 = 0.383$; bound $0.5 + 0.383 - 0.073 = 0.810$.

## P6

(a) $1 - 0.95^{10} = 0.401$. The lab finds 0.37 for its ten looks.

(b) There are $N!$ orders of $N$ distinct scores. The relative rank of case $t$ among the first $t$ takes $t$ values, so there are $1 \cdot 2 \cdots N = N!$ vectors of relative ranks. Each order gives one vector, and from the vector the order is rebuilt by inserting the cases one after another: the map is one to one. Exchangeability makes all orders equally likely, so all vectors have probability $1/N! = \prod_t 1/t$. That is the product of uniform distributions.

(c) $\mathbb E[\ln\kappa + (\kappa - 1)\ln p] = \ln\kappa + 1 - \kappa$. For 0.9: $-0.00536$ per arrival, $-1.6$ in 300. For 0.5: $-0.193$ and $-58$. Bold bets are ruined before a late shift begins. Keep a timid bet in the mixture, or restart the monitor at intervals and pay for each restart with a share of $\alpha$.

(d) Needed: $\ln 20 + \ln 9 + 1.6 = 6.8$. Gain per arrival: $\ln 0.9 + 0.1\,\mathbb E[\ln(1300/U)] = -0.105 + 0.1 \times 8.17 = 0.71$. About $6.8/0.71 = 9.6$, ten arrivals.

---

## C1

18 of 480 is 3.75 %. The upper limit is the 0.95 quantile of $\mathrm{Beta}(19, 462)$: 5.5 %. For the best of 20 thresholds use $\alpha/20$: 6.9 %. Both hold for cases drawn like the validation cases. For a new flight the number is an assumption about the flight (Weeks 1.2 and 1.4).

## C2

The stated variance is $0.26^2 = 0.068 < 0.09$: the rule reports the pixel. The bias is $0.4 \times 1200 \times 0.4 \times 0.003/(\pi \times 0.6) = 0.306$, so the conditional risk is $0.068 + 0.093 = 0.161 > 0.09$: it should be withheld or, better, corrected. The relation between radiances and fluorescence has changed: a concept shift (Week 2.12). Nothing in the images of the canopy proves it. A non-fluorescent reference panel in the same flight does (Week 1.7).

## C3

$3\hat\sigma^2/\sigma^2 \sim \chi^2_3$. Kept if $\hat\sigma^2 \le c$, that is $\chi^2_3 \le 3/1.2 = 2.5$: probability 0.525. Half of the map is reported, and every pixel in it has the true variance $1.2\,c$, above the price. The kept pixels have small *estimates* because of the selection. Averaging or modelling the variance (a noise model, Week 1.5; pooling, Week 1.10) is what makes an abstention rule work, not a stricter threshold.
