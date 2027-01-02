# Solutions — Week 3.1

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** The danger grows. Averaging fifty frames divides $\sigma_t$ by $\sqrt{50} = 7.1$ and leaves the misfit of an unfitted region where it was, so $u = b/\sigma_t$ is seven times larger. What matters for the trap is the weight of an unfitted point relative to a fitted one, $\sigma_\text{fitted}^2/(\sigma_t^2 + b^2)$. In the worked example it was $0.0355^2/0.188 = 1/149$; with fifty frames it is $0.00503^2/0.180 = 1/7100$, and the time to fit, which goes as $u_0^2/2$, is fifty times longer. Cleaner labels are better for the final answer and worse for the path to it: the NLL discounts a misfit in proportion to how much it exceeds the noise, and the demonstration of Seitzer et al. uses nearly noise-free labels for that reason. The colleague's labels are worth having; they make $\beta > 0$, or a first phase of squared-error training, more necessary and not less.

**Section 6.** Something that decides whether the misfit occurs. The three networks share the data, the architecture, the loss and the optimiser, and the failure is a property of those: the NLL on a mean that is hard to fit. They differ only in their initial weights, which do not change the outcome, so they agree. Members trained with different losses (one of them with $\beta = \tfrac12$) or for very different lengths would disagree in the canopy. Resampling the data would not help, since every resample contains the rows. Even then the epistemic term would measure that particular disagreement and nothing more: a failure common to all members is invisible to it by construction. What exposes the failure here is a comparison with something outside the ensemble: a proper score on held-out labels, or, in this case study, the photon-transfer noise. A reported standard deviation four times the known noise of the camera needs no truth to be suspicious.

---

## P1

(a) $(1.30 - 1.90)/0.16 = -3.75$.

(b) $\tfrac12(1 - 0.36/0.16) = -0.625$. The gradient is negative, so descent moves $s$ **up**: the squared residual (0.36) exceeds the variance (0.16).

(c) $\beta = \tfrac12$: multiplied by $\sigma = 0.40$, giving $-1.50$ and $-0.25$. $\beta = 1$: multiplied by $\sigma^2 = 0.16$, giving $-0.60$ (the plain residual, as for the squared error) and $-0.10$.

(d) $(0.25 - 0.20)/0.0016 = 31.25$. Weights per unit residual: $1/0.0016 = 625$ and $1/0.16 = 6.25$, a ratio of 100. A residual twelve times smaller pulls eight times harder.

(e) $\sigma^2 \to \sigma_t^2 + b^2 = 0.089^2 + 0.60^2 = 0.368$ ($\sigma = 0.607$). The ratio becomes $0.368/0.0016 = 230$. The variance rose to explain the residual, and the pull on the mean fell from $-3.75$ to $-0.60/0.368 = -1.63$.

## P2

(a) $\partial\ell/\partial\mu = -(y - \mu)e^{-s} = (\mu - y)/\sigma^2$; $\ \partial\ell/\partial s = \tfrac12 - \tfrac12(y - \mu)^2e^{-s} = \tfrac12\big(1 - (y - \mu)^2/\sigma^2\big)$. With $y = m + \varepsilon$ and $\mu = m + b$: $\mathbb E[\mu - y] = b$ and $\mathbb E(y - \mu)^2 = \mathbb E(\varepsilon - b)^2 = \sigma_t^2 - 2b\,\mathbb E\varepsilon + b^2 = \sigma_t^2 + b^2$. So the expectations are $b/\sigma^2$ and $\tfrac12\big(1 - (\sigma_t^2 + b^2)/\sigma^2\big)$.

(b) The bracket is zero exactly when $\sigma^2 = \sigma_t^2 + b^2$. It is a minimum in $s$: the expected loss $\tfrac12 s + \tfrac12(\sigma_t^2 + b^2)e^{-s}$ is convex in $s$.

(c) Substituting, the expected pull is $g_0(b) = b/(\sigma_t^2 + b^2)$. $g_0'(b) = (\sigma_t^2 - b^2)/(\sigma_t^2 + b^2)^2$ vanishes at $b = \sigma_t$, where $g_0 = 1/(2\sigma_t)$; for a canopy superpixel that is $1/0.178 = 5.6$. For $b \gg \sigma_t$, $g_0 \approx 1/b$: the pull *falls* as the misfit grows. It is the derivative of $\tfrac12\log(\sigma_t^2 + b^2)$, which is the expected loss with the settled variance up to the constant $\tfrac12$: the Cauchy loss.

(d) The factor $\sigma^{2\beta}$ is a constant under differentiation: the gradients are $\sigma^{2\beta - 2}(\mu - y)$ and $\tfrac12\sigma^{2\beta}\big(1 - (y - \mu)^2/\sigma^2\big)$. The factor is positive, so the stationary variance is the same. The pull is $g_\beta(b) = b\,(\sigma_t^2 + b^2)^{\beta - 1}$. For $\beta = \tfrac12$: $b/\sqrt{\sigma_t^2 + b^2}$, the derivative of the pseudo-Huber loss $\sqrt{\sigma_t^2 + b^2}$, bounded by 1 and increasing. For $\beta = 1$: $b$, the derivative of $\tfrac12b^2$.

(e) Each point enters the gradient of the mean with weight $1/\sigma^2$. If the variance is high because the noise is high, that is the inverse-variance weight and it is the right one. If it is high because the mean is still wrong there, the variance output has absorbed the squared misfit, the weight is reduced by $\sigma_t^2/(\sigma_t^2 + b^2)$ below its due, and the points that most need correcting receive the least gradient.

## P3

(a) $db/dt = -\lambda\,b\,(\sigma_t^2 + b^2)^{\beta - 1}$. For $b \ll \sigma_t$ this is $-\lambda\sigma_t^{2\beta - 2}b$, so the time constant of a fitted point is $t_0 = \sigma_t^{2 - 2\beta}/\lambda$. With $\tau = t/t_0$ and $u = b/\sigma_t$: $du/d\tau = -u\,\sigma_t^{2 - 2\beta}\big(\sigma_t^2(1 + u^2)\big)^{\beta - 1} = -u\,(1 + u^2)^{\beta - 1}$.

(b) $T_\beta = \int_1^{u_0}(1 + u^2)^{1 - \beta}u^{-1}du$. $\beta = 0$: $\int(1/u + u)\,du = \log u_0 + \tfrac12(u_0^2 - 1)$, which is 13.6 for $u_0 = 5$ and 51.8 for $u_0 = 10$. $\beta = 1$: $\log u_0$, which is 1.61 and 2.30. The ratio grows as $u_0^2/(2\log u_0)$.

(c) $\dfrac{d}{du}\Big[\sqrt{1 + u^2} - \operatorname{arsinh}(1/u)\Big] = \dfrac{u}{\sqrt{1 + u^2}} + \dfrac{1}{u\sqrt{1 + u^2}} = \dfrac{\sqrt{1 + u^2}}{u}$, the integrand for $\beta = \tfrac12$. Between 1 and 10: $(10.050 - 0.100) - (1.414 - 0.881) = 9.42$.

(d) *One mean per point.* In a network the weights are shared, and what the calculation captures is the share of the gradient that a region receives; whether a small share is enough depends on how hard the function is. The calculation can err either way. *Settled variance.* If the variance output is slower than the mean there is no discount and the NLL behaves like the squared error with a fixed weight; the calculation then overstates the slowdown. It is accurate where the mean is slow for reasons of its own, which is where the problem arises.

## P4

(a) For one point, $\ell(a) = -a z_y + \log\sum_k e^{az_k}$, and $d\ell/da = -z_y + \sum_k p_kz_k = -\sum_{k \ne y}p_k\,(z_y - z_k) < 0$, since each $z_y - z_k > 0$ and each $p_k > 0$. The loss has no minimum at finite $a$: training continues to enlarge the logits, the training confidence tends to 1, and the decisions do not change.

(b) Confidence $1/(1 + e^{-2}) = 0.881$; after tripling, $1/(1 + e^{-6}) = 0.9975$. Calibration at 0.80 needs a scaled margin of $\log 4 = 1.386$, so $T = 6/1.386 = 4.33$.

(c) The ranking: a temperature is monotone, so the decisions and the accuracy stay as they are, including any accuracy lost to memorised label noise. And inputs unlike the validation set: far from the data the logits of a ReLU network grow linearly with distance, and a temperature fitted inside the data has no claim there.

## P5

(a) $\hat\mu = \sum w_iy_i/\sum w_i$ with independent $y_i$ has variance $\sum w_i^2\sigma_i^2/(\sum w_i)^2$. By Cauchy–Schwarz, $(\sum w_i)^2 = \big(\sum(w_i\sigma_i)(1/\sigma_i)\big)^2 \le \sum w_i^2\sigma_i^2\,\sum\sigma_i^{-2}$, so the variance is at least $1/\sum\sigma_i^{-2}$, with equality when $w_i\sigma_i \propto 1/\sigma_i$.

(b) With $\rho = \sigma_1/\sigma_2 = 0.404$: for $\beta = \tfrac12$, $(1 + \rho)^2/\big(2(1 + \rho^2)\big) = 0.848$; for $\beta = 1$, $4/\big((1 + \rho^2)(1 + \rho^{-2})\big) = 0.483$. Equal weights throw away half the data when half the superpixels are 2.5 times noisier. (For reflectances spread evenly over nearly the same range, as in the lab, the figures are 0.94 and 0.80: two groups at the ends of the range lose much more than an even spread does.)

(c) When the mean is hard to fit, so that the alternative is not the optimal estimate but no estimate: an efficiency of 0.85 on a fitted mean is better than 1.00 on a mean that never arrives. When the mean is easy (smooth, low-dimensional, or pretrained by squared error), the NLL's weights are the better ones, and a schedule that ends with $\beta = 0$ recovers them.

## P6

(a) Mean 1.480. Epistemic variance $0.00188$, standard deviation 0.043. Aleatoric 0.090. Total $\sqrt{0.0081 + 0.00188} = 0.100$.

(b) Each variance output settles at $0.09^2 + 0.30^2$, so "aleatoric" is 0.313. The means coincide: "epistemic" is 0. The error of the ensemble mean against a new label has root mean square $\sqrt{0.09^2 + 0.30^2} = 0.313$ as well, so the total is an honest width, but it is mislabelled: the misfit, which more training or a better loss would remove, is reported as noise, 3.5 times the true noise, and the term meant to signal reducible error reads zero.

(c) In each band the DN rises by $\iota/\hat c$ and the radiance by $\hat c\cdot\iota/\hat c = \iota$. The retrieval is linear: $\Delta\hat F = (\iota - \hat d\,\iota)/(1 - \hat d) = \iota$. Exercised: the noise model, and the additivity of the processing after the raw frame (rounding, clipping, resampling, a learned step). Not seen: the band depth, the calibration coefficients, the path to the sensor; also the detector's non-linearity and response non-uniformity, which act on light and not on numbers added afterwards.

(d) $0.64\sqrt{1/8 + 1/8} = 0.32$. The slope's standard error is $0.32/(0.866\sqrt n)$ with $\mathrm{sd}(\iota) = 3/\sqrt{12} = 0.866$; for 0.01 this needs $n = 1365$ blocks, between four and five frames of $64 \times 80$ pixels (320 blocks each).

---

## C1

(a) A's expected score is $\tfrac12\log\big(2\pi(\sigma_t^2 + b^2)\big) + \tfrac12$, B's is $\tfrac12\log(2\pi\sigma_t^2) + \tfrac12$. The difference is $\tfrac12\log(1 + b^2/\sigma_t^2) = \tfrac12\log(1 + 4.72^2) = 1.57$ nats.

(b) The mixture forecaster trails B by the mutual information between the sign and the label (Week 1.11). The components are 9.4 noise standard deviations apart and do not overlap, so this is $\log 2 = 0.69$ nats: the sign is one fair bit and the label reveals it. The remaining $1.57 - 0.69 = 0.88$ nats is the Kullback–Leibler divergence from the mixture to A's normal distribution: the price of reporting one wide hump where the outcomes lie in two narrow ones. More than half of A's deficit is shape, which no second-moment check detects.

(c) The half-width is $1.96 \times 0.429 = 0.841$; outcomes lie within $0.42 \pm$ a few times 0.089 of the centre, so an outcome falls outside only if the noise exceeds $4.7\sigma_t$: coverage 100 %. A's variance is exactly right and A over-covers; a coverage check passes A, and both proper scores fail it.

## C2

(a) Temporal variance $0.5 \times 30\,000 + 16 = 15\,016$ DN² (122.5 DN). The fixed pattern has standard deviation $0.01 \times 30\,000 = 300$ DN and differs from pixel to pixel. With only the radiance as input the mean is one number, and the variance output converges to the total: $\sqrt{15\,016 + 90\,000} = 324$ DN, 2.6 times the temporal noise.

(b) The temporal part falls to $15\,016/50 = 300$ DN²; the fixed part stays: $\sqrt{300 + 90\,000} = 300.5$ DN. Averaging does not remove a fixed pattern (Week 1.5), and the network reports it as noise that no amount of averaging reduces.

(c) The pixel's index. The excess is a reproducible function of the pixel, so a network that is given the pixel can fit it in the mean, and the variance returns to the temporal value. What it has learned is a flat-field. "Aleatoric" is relative to the inputs: the same scatter is noise for one set of inputs and signal for another.

## C3

$\delta d = 0.005 \times 0.40 = 0.002$. The sensitivity is $\partial F/\partial d = (F - L_\text{out})/(1 - d)$ (Week 1.7), and it depends on the brightness of the target: for the canopy with $r = 0.50$, $L_\text{out} = 192.5$ and the sensitivity is $-318.3$ (the figure $-254.6$ of Week 1.7 is for $r = 0.40$). So every canopy label is low by 0.64. The network reports a mean of 0.86 and a standard deviation of 0.089, the camera noise, unchanged. Its mean is wrong by 7.2 of its own standard deviations, and nothing in its output shows it: an error common to all labels is indistinguishable from a different truth. It belongs in the budget outside the network. If the band depth is uncertain by 0.5 %, $u(F) = \sqrt{0.089^2 + 0.64^2} = 0.64$ per superpixel, of which the network supplies 2 % of the variance; and because the error is common to all superpixels it does not average down over the field (Week 1.6).
