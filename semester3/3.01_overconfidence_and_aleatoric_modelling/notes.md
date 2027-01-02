# Week 3.1 — Overconfidence and aleatoric modelling

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $z_k$ logits and $p_k = e^{z_k}/\sum_j e^{z_j}$ the softmax output; $T$ a temperature; $\mu_\theta(x)$ and $\sigma_\theta^2(x)$ the two outputs of a mean–variance network with weights $\theta$, and $s = \log\sigma^2$; $\sigma_t$ the true noise standard deviation of a label; $b = \mu - \mathbb E[y \mid x]$ the misfit of the mean and $u = b/\sigma_t$; $\beta \in [0, 1]$ the exponent of β-NLL; $\lfloor\cdot\rfloor$ a quantity treated as constant when differentiating (stop-gradient); $\iota$ an injected fluorescence radiance. Scores are negatively oriented, as in Week 1.11.

## 1. The problem

Semesters 1 and 2 built predictive distributions from models whose structure was written down: a budget, a posterior, a Gaussian process. A neural network is a flexible function fitted by minimising a loss, and two of its outputs are routinely read as uncertainty: the softmax vector of a classifier and the variance output of a regression network. Neither is wrong by construction; both are maximum-likelihood estimates, and the log score is proper. This week establishes what each output estimates in practice, why training pushes one towards overconfidence and the other towards calling its own misfit noise, and how to test either on frames that carry no truth. The regression target throughout is the fluorescence retrieved from superpixels of the Week 1.5 camera, whose label noise is known exactly.

## 2. Result 1: softmax confidence is set by the optimiser

**Assumptions.** **S1** The network classifies every training point correctly: $z_{i,y_i} > z_{i,k}$ for all $k \ne y_i$. **S2** The last layer is linear, so all logits can be multiplied by $a > 0$ by scaling its weights.

**Claim.** The cross-entropy of the scaled logits, $\ell(a) = \sum_i\big[-a\,z_{i,y_i} + \log\sum_k e^{a z_{ik}}\big]$, is strictly decreasing in $a$ and tends to 0. It has no finite minimiser; along the descent every training confidence tends to 1 and the predicted classes do not change.

*Derivation.* For one point, $\dfrac{d\ell_i}{da} = -z_{i,y_i} + \sum_k p_{ik}(a)\,z_{ik} = -\sum_{k \ne y_i} p_{ik}(a)\,\big(z_{i,y_i} - z_{ik}\big) < 0$, since every $p_{ik} > 0$ and every bracket is positive by S1. As $a \to \infty$, $p_{i,y_i} \to 1$ and $\ell_i \to 0$. The arg max of $a\,\mathbf z_i$ is that of $\mathbf z_i$. $\qquad\blacksquare$

**What it means.** Once a network fits its training set, maximum likelihood keeps enlarging the logits. The confidence $\max_k p_k$ then records how far the optimiser has gone, and the test accuracy is untouched by the scale. With noisy labels and enough capacity the network reaches S1 by memorising, which lowers accuracy while raising confidence. Two classes with a logit margin of 2 give confidence 0.881; tripling the logits gives 0.9975 for the same decision. In the lab a classifier of stressed against healthy pixels ends at a test accuracy of 0.64 with a mean confidence of 0.92 (expected calibration error 0.27).

- **Temperature scaling** (Week 2.8) is the inverse operation: one $a = 1/T$ fitted by the log score on held-out data. It repairs a common scale (lab: $T \approx 20$, error 0.27 to 0.03) and leaves the ranking, hence the accuracy, unchanged.
- **The empirical record is mixed.** Guo et al. found the deep residual networks of 2017 markedly overconfident, more so with depth and width. Minderer et al. find that the trend does not continue to more recent architectures, and that architecture matters more than size. Overconfidence is a property of a training recipe, not a law.
- **Far from the data** no recipe helps. For a ReLU network the logits along a ray $x = t\,v$ are affine in $t$ beyond some $t_0$: each unit changes sign finitely often, layer by layer. If the largest slope is unique, $z_{k^\ast} - z_k$ grows linearly and $\max_k p_k \to 1$ (Hein et al.). In the lab, inputs twenty times further out than the data receive a mean confidence of 0.9995.

## 3. The mean–variance network

For regression the network has two outputs per input and the model is $y \mid x \sim \mathcal N\big(\mu_\theta(x), \sigma_\theta^2(x)\big)$ (Nix & Weigend; Kendall & Gal call the variance term "learned loss attenuation"). The second output is $s = \log\sigma^2$, which keeps the variance positive. Per observation, without the constant $\tfrac12\log 2\pi$,

$$\ell(\mu, s; y) = \tfrac12 s + \tfrac12 (y - \mu)^2 e^{-s} .$$

This is the log score of Week 1.11 and of the heteroscedastic likelihood of Week 2.10. In the population, with a model flexible enough, its minimiser is the true conditional mean and variance. The difficulty is the path, not the destination.

**Case study.** One superpixel is the mean of $n = 64$ pixels. With $c$ the radiance per DN, $S$ the mean signal above dark and the photon-transfer variance $KS + \sigma_r^2$ per pixel (Week 1.5),

$$\sigma_F^2 = \frac{u^2(L_\text{in}) + d^2u^2(L_\text{out})}{(1 - d)^2}, \qquad u^2(L) = \frac{c^2\,(KS + \sigma_r^2)}{n} .$$

Along the lab's transect this is 0.036 in a dark strip ($r = 0.08$) and 0.089 in the canopy ($r = 0.50$). The network's variance can be compared with it point by point.

## 4. Result 2: the gradients, and why high-variance points are under-trained

**Assumptions.** **N1** Labels are $y = m(x) + \varepsilon$ with $\mathbb E\varepsilon = 0$, $\mathbb V\varepsilon = \sigma_t^2(x)$. **E** (equilibrated variance) At the point considered the variance output has reached the value that makes the expected $\partial\ell/\partial s$ vanish for the current mean.

**Claim.** (a) $\dfrac{\partial\ell}{\partial\mu} = \dfrac{\mu - y}{\sigma^2}$, $\quad\dfrac{\partial\ell}{\partial s} = \dfrac12\Big(1 - \dfrac{(y - \mu)^2}{\sigma^2}\Big)$.

(b) Under N1, with misfit $b = \mu - m(x)$: $\ \mathbb E\,\dfrac{\partial\ell}{\partial\mu} = \dfrac{b}{\sigma^2}$, $\ \mathbb E\,\dfrac{\partial\ell}{\partial s} = \dfrac12\Big(1 - \dfrac{\sigma_t^2 + b^2}{\sigma^2}\Big)$, and E holds if and only if $\sigma^2 = \sigma_t^2 + b^2$.

(c) Under N1 and E the expected pull on the mean is $g_0(b) = \dfrac{b}{\sigma_t^2 + b^2}$. It is largest at $|b| = \sigma_t$, where it equals $1/(2\sigma_t)$, and decays as $1/b$ beyond.

(d) For β-NLL, $\ell_\beta = \lfloor\sigma^{2\beta}\rfloor\,\ell$, the gradients are those of (a) multiplied by $\sigma^{2\beta}$, and under N1 and E the pull is $g_\beta(b) = b\,(\sigma_t^2 + b^2)^{\beta - 1}$: $b$ itself for $\beta = 1$, and $b/\sqrt{\sigma_t^2 + b^2}$ for $\beta = \tfrac12$.

*Derivation.* (a) Differentiate $\ell$: $\partial_\mu\big[\tfrac12(y - \mu)^2e^{-s}\big] = -(y - \mu)e^{-s}$, and $\partial_s\ell = \tfrac12 - \tfrac12(y - \mu)^2e^{-s}$; put $e^{-s} = 1/\sigma^2$. (b) $\mathbb E[\mu - y] = \mu - m = b$. $\mathbb E(y - \mu)^2 = \mathbb E(\varepsilon - b)^2 = \sigma_t^2 + b^2$, since $\mathbb E\varepsilon = 0$. The second expectation vanishes exactly when $\sigma^2$ equals that second moment. (c) Substitute into the first: $b/(\sigma_t^2 + b^2)$. Its derivative with respect to $b$ is $(\sigma_t^2 - b^2)/(\sigma_t^2 + b^2)^2$, zero at $b = \sigma_t$, where the value is $\sigma_t/2\sigma_t^2$. For $b \gg \sigma_t$ it is $\approx 1/b$. (d) The factor $\sigma^{2\beta}$ is not differentiated, so it multiplies both gradients; the stationary variance of (b) is unchanged because the factor is positive; substituting it gives $b\,(\sigma_t^2 + b^2)^{-1}(\sigma_t^2 + b^2)^{\beta}$. $\qquad\blacksquare$

**What it means.**

- *Weights.* Through the mean output the loss reaches shared weights as $\sum_i \sigma_i^{2\beta - 2}(\mu_i - y_i)\,\partial\mu_i/\partial\theta$. Relative to the squared error, point $i$ counts $\sigma_i^{-2}$ times under the NLL. Adam rescales the whole gradient; it does not change the relative weights of the points.
- *A loss the network chose for itself.* Under E the expected loss of a point is $\tfrac12\log(\sigma_t^2 + b^2) + \tfrac12$, and $g_0$ is its derivative. This is the Cauchy loss of robust statistics: a redescending loss, built so that observations far from the fit stop influencing it. Here the "outliers" are the points the mean has not learned yet. For $\beta = \tfrac12$ the corresponding loss is the pseudo-Huber $\sqrt{\sigma_t^2 + b^2}$, which never redescends; for $\beta = 1$ it is the squared error.
- *Rich get richer.* A region fitted early gets a small variance and a large weight. A region fitted late gets a variance inflated by $b^2$ and a weight reduced by $\sigma_t^2/(\sigma_t^2 + b^2)$ relative to its due. The larger the misfit, the smaller the pull that should remove it.
- *Time.* Give each point its own mean (no shared weights) and count time in units of the time constant of an already fitted point. Then $du/d\tau = -u\,(1 + u^2)^{\beta - 1}$, and a misfit falls from $u_0$ to 1 in $T_\beta = \int_1^{u_0}(1 + u^2)^{1 - \beta}u^{-1}du$: $\ \log u_0 + \tfrac12(u_0^2 - 1)$ for the NLL and $\log u_0$ for $\beta = 1$. For $u_0 = 10$: 51.8, 9.42 ($\beta = \tfrac12$) and 2.30.
- *When E holds.* It holds where the mean is slow because the function is hard to fit, so that the variance head has time to follow. The lab verifies it on the failed network: the reported variance in the canopy is 0.143 against noise plus squared misfit of 0.148.

> **Why?** A colleague proposes to average fifty frames before training, so that the labels are cleaner and "the variance head has less to do". What happens to the danger described here?

## 5. Result 3: what β-NLL keeps and what it gives up

**Claim.** (a) A pair $(\mu, \sigma^2)$ at which the expected NLL gradients of (b) vanish is stationary for every β. (b) For $\beta \ne 0$ the β-NLL update is not the gradient of any function of $(\mu, s)$. (c) With correct variances, β-NLL fits a constant mean with weights $w_i \propto \sigma_i^{2\beta - 2}$, and the estimate has variance $\sum w_i^2\sigma_i^2/(\sum w_i)^2$, minimal for $\beta = 0$.

*Derivation.* (a) Both gradients are multiplied by the positive number $\sigma^{2\beta}$. (b) The update field is $A = e^{(\beta - 1)s}(\mu - y)$, $B = \tfrac12e^{\beta s}\big(1 - (y - \mu)^2e^{-s}\big)$. A gradient field needs $\partial A/\partial s = \partial B/\partial\mu$. Here $\partial A/\partial s = (\beta - 1)\,e^{(\beta - 1)s}(\mu - y)$ and $\partial B/\partial\mu = -e^{(\beta - 1)s}(\mu - y)$; they agree only for $\beta = 0$. (c) Setting the sum of the mean-gradients to zero gives $\hat\mu = \sum w_iy_i/\sum w_i$; its variance follows from independence. By the Cauchy–Schwarz inequality $(\sum w_i)^2 = (\sum w_i\sigma_i\cdot\sigma_i^{-1})^2 \le \sum w_i^2\sigma_i^2\,\sum\sigma_i^{-2}$, so the variance is at least $1/\sum\sigma_i^{-2}$, attained by $w_i \propto \sigma_i^{-2}$. $\qquad\blacksquare$

The factor $1/\sigma^2$ is therefore not a defect. With the true variances it is the inverse-variance weight of Week 1.1. β-NLL trades that efficiency for robustness of the path: for superpixels with reflectance spread evenly from 0.08 to 0.50 the efficiency is 0.94 at $\beta = \tfrac12$ and 0.80 at $\beta = 1$. Seitzer et al. recommend $\beta = \tfrac12$. Because of (b), the value of $\ell_\beta$ is not a score and must not be used to compare models; evaluate with the proper scores of Week 1.11.

## 6. Result 4: the predictive decomposition of Kendall & Gal

**Claim.** For weights $\theta \sim \pi$ (dropout masks, ensemble members, a posterior) and a Gaussian output per $\theta$,

$$\mathbb V[y \mid x] = \underbrace{\mathbb E_\pi\,\sigma_\theta^2(x)}_{\text{"aleatoric"}} + \underbrace{\mathbb V_\pi\,\mu_\theta(x)}_{\text{"epistemic"}} .$$

If in addition every member satisfies E with its own misfit $b_m$, and $\bar b$ and $v$ are the mean and variance of the $b_m$, then the aleatoric term equals $\sigma_t^2 + \bar b^2 + v$ and the epistemic term equals $v$.

*Derivation.* $\mathbb V[y] = \mathbb E[y^2] - (\mathbb E y)^2 = \mathbb E_\pi[\sigma_\theta^2 + \mu_\theta^2] - (\mathbb E_\pi\mu_\theta)^2$. For the second part, $\sigma_m^2 = \sigma_t^2 + b_m^2$ by E, and the mean of $b_m^2$ is $\bar b^2 + v$; the means $\mu_m = m + b_m$ have variance $v$. $\qquad\blacksquare$

The first statement is the law of total variance; Kendall & Gal estimate it from $T$ dropout passes as $\tfrac1T\sum_t\hat\mu_t^2 - (\tfrac1T\sum_t\hat\mu_t)^2 + \tfrac1T\sum_t\hat\sigma_t^2$. The second statement says what the terms contain. A misfit shared by all members, $\bar b^2$, sits entirely in the "aleatoric" term. Disagreement $v$ is counted twice, so the total is $\sigma_t^2 + \bar b^2 + 2v$ where the squared error of the ensemble mean is $\sigma_t^2 + \bar b^2$. The identity is exact and the labels are an interpretation, as in Week 1.11; Week 3.8 returns to this.

> **Why?** The three failed networks of the lab agree with each other where they are wrong. What would have to differ between the members for the epistemic term to register a misfit?

## 7. Labelled tests by injection

Flight frames carry no per-pixel truth. Add a known radiance $\iota$ to the raw DN of both bands through the calibration coefficients $\hat c$, and retrieve with the band depth $\hat d$ in use.

**Claim.** For a retrieval that is linear in the two signals and whose two coefficients for an increment common to both bands sum to one, as in the FLD, the retrieved increment is $\iota$ for every $\hat c_\text{in}$, $\hat c_\text{out}$ and $\hat d$.

*Derivation.* Each band's DN rises by $\iota/\hat c$ and its radiance by $\hat c\,\iota/\hat c = \iota$. Then $\Delta\hat F = (\iota - \hat d\,\iota)/(1 - \hat d) = \iota$. $\qquad\blacksquare$

The test therefore exercises the **noise model** and the **additivity** of everything after the raw frame (rounding, clipping, resampling, and any learned step, which is not additive by construction). It is blind to every error that enters injection and retrieval alike: band depth, calibration, path, spectral assumptions. It also bypasses the detector: non-linearity and response non-uniformity act on the scene's light, not on the injected signal.

## 8. Worked example

Canopy superpixel, $r = 0.50$, $F = 1.5$, exposure 2 ms, 300 DN per radiance unit.

1. $L_\text{in} = 77.9$, $L_\text{out} = 192.5$; signals 23 368 and 57 746 DN; pixel variances $0.5S + 16$ = 11 700 and 28 889 DN².
2. $u(L_\text{in}) = \sqrt{11\,700/64}/300 = 0.04507$, $u(L_\text{out}) = 0.07082$; $\sigma_F = \sqrt{0.04507^2 + 0.16 \times 0.07082^2}/0.6 = 0.0887$. Dark strip ($r = 0.08$, $F = 0.2$): 0.0355.
3. Rows of amplitude 0.6, not fitted: mean squared misfit 0.18. Under E the variance output is $0.0079 + 0.18 = 0.188$, a standard deviation of 0.433, 4.9 times the noise; the noise is 4.2 % of what is reported.
4. Weight relative to a dark superpixel: $0.0355^2/0.188 = 1/149$ under the NLL; $1/6.2$ with the true variances; $0.0355/0.433 = 1/12$ for $\beta = \tfrac12$; 1 for $\beta = 1$.
5. Cost in expected log score against the oracle: $\tfrac12\log(0.188/0.0079) = 1.59$ nats per superpixel, with coverage intact.
6. Injection on single pixels at $r = 0.4$: $\sigma_F = 0.64$ per pixel; a block of eight injected against eight untouched pixels gives the increment to $0.64\sqrt{2/8} = 0.32$.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| S1, separable training set | With regularisation or early stopping the logits stay finite; calibration then depends on the recipe and must be measured |
| E, variance follows the misfit | If the mean is fast and the variance slow there is no trap; the trap needs a mean that is hard to fit |
| N1, noise independent of the inputs' errors | Noisy inputs attenuate the mean (Week 3.2) |
| Gaussian noise | Outliers inflate the variance output locally; at a few electrons the Poisson skew matters |
| Small $\hat\sigma^2$ | Gradients scale with $1/\hat\sigma^2$: steps become unstable in well-fitted regions; bound the log-variance or lower the learning rate |
| Errors common to all labels | Learned as part of the mean; no output of the network reflects them |
| Inputs outside the training range | Both heads extrapolate without constraint |

## 10. Common misconceptions

1. *"The softmax output is the probability that the prediction is correct."* It is a normalised exponential of logits whose scale the optimiser sets.
2. *"The variance head measures the noise of the data."* It measures the squared residual around the network's own mean: noise plus squared misfit.
3. *"The intervals have 95 % coverage, so the variance is right."* The failed network of the lab covers 99 %. Coverage with sharpness, or a proper score.
4. *"β-NLL is a better likelihood."* It is not a likelihood or a loss; it is a different path to the same stationary points, at a price in efficiency.
5. *"An ensemble's spread is the model uncertainty."* It is the members' disagreement. A shared misfit is reported as aleatoric.
6. *"The injection test passed, so the retrieval is validated."* It validated the noise model and additivity.

## 11. Summary

| Result | Statement | Needs |
|---|---|---|
| Softmax scale | $d\ell/da < 0$: no finite minimiser, confidence $\to 1$ | S1, S2 |
| NLL gradients | $(\mu - y)/\sigma^2$; $\tfrac12\big(1 - (y - \mu)^2/\sigma^2\big)$ | Gaussian head |
| Settled variance | $\sigma^2 = \sigma_t^2 + b^2$ | N1, E |
| Pull on the mean | $b\,(\sigma_t^2 + b^2)^{\beta - 1}$; maximal at $b = \sigma_t$ for $\beta = 0$ | N1, E |
| Time to fit | $\log u_0 + \tfrac12(u_0^2 - 1)$ against $\log u_0$ | N1, E, one mean per point |
| β-NLL | same stationary points; not a gradient field; weights $\sigma^{2\beta - 2}$ | — |
| Decomposition | $\mathbb E\sigma_\theta^2 + \mathbb V\mu_\theta$; shared misfit is "aleatoric" | law of total variance; E |
| Injection | $\Delta\hat F = \iota$ for any $\hat c$, $\hat d$ | linear retrieval |

## 12. Cross-checks

- Mean–variance networks: Nix & Weigend, *Estimating the mean and variance of the target probability distribution* (IEEE ICNN 1994); Bishop, *Pattern Recognition and Machine Learning*, chapter 5.
- Loss attenuation and the decomposition: Kendall & Gal (arXiv:1703.04977).
- The pitfall of the NLL and β-NLL: Seitzer et al. (arXiv:2203.09168).
- Calibration of classifiers: Guo et al., *On calibration of modern neural networks* (ICML 2017); Minderer et al. (arXiv:2106.07998). Divergence of the weights on separable data: Soudry et al., *The implicit bias of gradient descent on separable data* (JMLR 2018). Confidence far from the data: Hein, Andriushchenko & Bitterwolf (CVPR 2019).
- Survey of the field: Gawlikowski et al. (arXiv:2107.03342).
- Redescending losses: Huber & Ronchetti, *Robust Statistics*.
- Numbers of this week: `tests/test_solutions.py` in this folder.
