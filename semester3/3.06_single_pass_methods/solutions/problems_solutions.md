# Solutions — Week 3.6

## P1

(a) $\mathbb E[\sigma^2] = 0.3/1.5 = 0.2$; $\mathbb V[\mu] = 0.2/0.5 = 0.4$; $\mathbb V[y] = 0.6$.

(b) $\nu = 5$; $c = 0.3 \times 1.5/(0.5 \times 2.5) = 0.36$; variance $0.36 \times 5/3 = 0.6$.

(c) $\beta(1 + \upsilon)/\upsilon = c\alpha = 0.9$, so $\beta = 0.9 \times 4/5 = 0.72$. Then $\mathbb E[\sigma^2] = 0.48$ and $\mathbb V[\mu] = 0.12$; the sum is 0.6 again. The share goes from $1/1.5 = 2/3$ to $1/5$.

## P2

(a) Given $\sigma^2$, $y - \gamma = (\mu - \gamma) + (y - \mu)$ with independent normal terms of variance $\sigma^2/\upsilon$ and $\sigma^2$. With $q = (1 + \upsilon)/\upsilon$, $e = y - \gamma$, $t = \sigma^2$,

$$p(y) = \frac{\beta^\alpha}{\Gamma(\alpha)\sqrt{2\pi q}}\int_0^\infty t^{-\alpha - \frac12 - 1}e^{-(\beta + e^2/2q)/t}dt = \frac{\Gamma(\alpha + \frac12)}{\Gamma(\alpha)\sqrt{2\pi q\beta}}\Big(1 + \frac{e^2}{2q\beta}\Big)^{-(\alpha + \frac12)} .$$

This is $\mathrm{St}(\gamma, c, \nu)$ with $(\nu + 1)/2 = \alpha + \tfrac12$, so $\nu = 2\alpha$, and $\nu c = 2q\beta$, so $c = \beta(1 + \upsilon)/\upsilon\alpha$. The prefactor $1/\sqrt{\pi\nu c} = 1/\sqrt{2\pi q\beta}$ agrees.

(b) $\mathbb E[\sigma^2] = \dfrac{\beta^\alpha}{\Gamma(\alpha)}\cdot\dfrac{\Gamma(\alpha - 1)}{\beta^{\alpha - 1}} = \dfrac{\beta}{\alpha - 1}$ for $\alpha > 1$. Total variance with $\mathbb E[\mu \mid \sigma^2] = \gamma$ constant: $\mathbb V[\mu] = \mathbb E[\sigma^2]/\upsilon$. $\mathbb V[y] = \mathbb E[\sigma^2] + \mathbb V[\mu] = \dfrac{\beta(1 + \upsilon)}{\upsilon(\alpha - 1)}$. Student-t: $c\,\dfrac{2\alpha}{2\alpha - 2} = \dfrac{\beta(1 + \upsilon)}{\upsilon\alpha}\cdot\dfrac{\alpha}{\alpha - 1}$, the same.

(c) The density depends on $(\gamma, c, \alpha)$. For given values, any $\upsilon > 0$ with $\beta = c\alpha\upsilon/(1 + \upsilon)$ reproduces it. The share is $\mathbb V[\mu]/\mathbb V[y] = (1/\upsilon)/(1 + 1/\upsilon) = 1/(1 + \upsilon)$, which runs through $(0, 1)$.

(d) Whatever acts along that curve: the regulariser, the starting values and the training time, not the data.

## P3

(a) $\mathrm{Cov}(y_1, y_2) = \mathbb V[\mu]$, $\mathbb V[y_k] = \mathbb E[\sigma^2] + \mathbb V[\mu] = \mathbb V[\mu]\,(\upsilon + 1)$. The ratio is $1/(1 + \upsilon)$.

(b) $\upsilon = 1/0.80 - 1 = 0.25$. The variance within superpixels (repeat noise) is a quarter of the variance between superpixels.

(c) No. It is the variance of the true values over the canopy, together with any error that is common to both frames, such as band depth or calibration. It describes the population from which the superpixels come. For a given superpixel it is the prior; two observations of it reduce the variance of its mean to $\mathbb E[\sigma^2]/(\upsilon + 2)$ (Week 1.10).

## P4

(a) With $g = \partial\mathcal L/\partial\log c$: $\partial\mathcal L/\partial\log\beta = g$, and $\partial\log c/\partial\log\upsilon = \upsilon/(1 + \upsilon) - 1 = -1/(1 + \upsilon)$. Under the flow $d\log\beta/dt = -g$ and $d\log\upsilon/dt = g/(1 + \upsilon)$. So $d(\log\upsilon + \upsilon)/dt = (1 + \upsilon)\,d\log\upsilon/dt = g = -d\log\beta/dt$.

(b) On the final curve $\beta = \upsilon/(1 + \upsilon)$, so $\log\upsilon + \upsilon + \log\dfrac{\upsilon}{1 + \upsilon} = I$. First start: $I = 0 + 1 + 0.693 = 1.693$; at $\upsilon = 1.659$ the left side is $0.506 + 1.659 - 0.472 = 1.693$. Second start: $I = -1.609 + 0.2 + 0.693 = -0.716$; at 0.649: $-0.432 + 0.649 - 0.932 = -0.716$ (with unrounded values). Shares $1/2.659 = 0.376$ and $1/1.649 = 0.606$, with the same predictive distribution. The start $(1, 1/2)$ already lies on the final curve, $\beta = 1/2 = 1/(1 + 1)$: the gradient vanishes and nothing moves.

(c) $0.01 \times 0.16 \times 1000 = 1.6$. Nothing: the loss is a mean over the observations, and $N$ is not in the rate.

## P5

(a) $y - f = (y - m) - b$. A new $y$ is independent of the fit, so $\mathbb E[(y - f)^2 \mid x] = \sigma_t^2 - 2b\,\mathbb E[y - m] + b^2 = \sigma_t^2 + b^2$.

(b) Total: $0.04 + 0.0625 = 0.1025$. With the noise variance from replicates, 0.04, the epistemic estimate is $0.0625 = b^2$, a standard deviation of 0.25: correct. The variance head under condition E reports $\sigma_t^2 + b^2 = 0.1025$, and the difference is zero: the misfit has been booked as noise.

(c) No, if the error model was trained on errors under the old band depth. Most of its inputs look ordinary and it returns the old errors. It would notice only if it were fed errors measured after the change, which needs reference values of that flight.

## P6

(a) $0.5^4 = 0.0625$ and $1.5^4 = 5.06$.

(b) $\dfrac{400}{0.01}e^{-\Delta^2} = \tfrac12$ gives $\Delta = \sqrt{\log 80\,000} = 3.36$ in hidden units. The guarantee needs $0.0625\,\delta \ge 3.36$: $\delta = 53.8$, sixteen times more. If the map preserved distances, 3.36 would do.

(c) $g(x) = -x$: $h(x) = 0$ for every $x$. All inputs have the same features, the posterior variance is the same everywhere, and no output layer can change that. A less extreme case is $g(x) = -Px$ with a projection $P$: directions in the range of $P$ become invisible.

## C1

Posterior variance falls as $1/N$ once the data dominate the prior (Weeks 1.9 and 2.1, for a parametric model; more slowly for a flexible one). A factor of three in $N$ gives $\sqrt3 = 1.73$: from 0.153 to about 0.088. The reported number does not move.

Test without truth: split the data into two disjoint halves, train one network on each with different initialisations, and take the difference of the two predictions at new inputs. If the epistemic standard deviation $u$ of each network is an honest statement about its mean, and the two errors are independent, the difference has variance $2u^2$. With $u = 0.153$ the differences should scatter with 0.216. In the lab the actual error at 1000 points is about 0.05, so they would scatter with about 0.07. Errors common to both networks (misspecification, band depth) cancel in the difference: the test can show that $u$ is too large, or that it is too small for the part that varies; it cannot show that $u$ covers everything.

## C2

Common part $v_c$, independent part $v_i$: $\mathbb V[\bar y] = v_c + v_i/16$.

- Share 1/3: $1 + 2/16 = 1.125$, standard deviation 1.06.
- Share 1/11: $0.273 + 2.727/16 = 0.443$, standard deviation 0.67.

The split decides what averaging achieves (Weeks 1.5, 1.6). Scores computed pixel by pixel (log score, CRPS, interval score, coverage, PIT) depend on the marginal predictive distributions, which are equal for two evidential outputs with equal $\gamma$, $c$ and $\alpha$. The score of the superpixel mean, or any joint score of pixels that share the common part, tells them apart. The precise requirement is that the data contain groups and that the group membership is known.

## C3

The true signal is $L_\text{in} = F + (d_0 + \Delta)(L_\text{out} - F)$, because $L_\text{out} - F = rE_\text{out}/\pi$ is the reflected part. The retrieval with $d_0 = 0.40$ gives

$$\hat F = \frac{L_\text{in} - d_0L_\text{out}}{1 - d_0} = F + \Delta\,\frac{L_\text{out} - F}{1 - d_0} .$$

With $L_\text{out} - F = 1200\,r/\pi = 152.79$ at $r = 0.40$: $\delta\hat F = 0.004 \times 152.79/0.6 = 1.02$, the value $254.6 \times 0.004$ of Week 1.7. For $r = 0.10$: $38.20$, hence 0.25; for $r = 0.50$: $190.99$, hence 1.27. The sensitivity is proportional to the reflected radiance, so $-254.6$ belongs to $r = 0.40$ alone. (Its sign refers to the assumed depth, which is here too small.)

None of the three methods flags it in the lab. The shifted input looks like an ordinary scene with more fluorescence; only where $F + \delta\hat F$ exceeds the largest training value (a quarter of the lab's points) is it outside the training domain, and then by little. A non-fluorescent reference in the same frames reads $\hat F = \Delta\,(L_\text{out} - 0)/(1 - d_0) \ne 0$ and shows the error directly (Week 1.7).

## W. The *Why?* prompts

**Section 3 (log scores).** A score of single observations depends on the predictive distribution. All points of the curve in Result 2 have the same one, so every epistemic share obtains the same score on every data set. A comparison that could decide needs joint predictions (replicates, superpixel means), retraining (C1), or known truth, as in the lab, where the error of the mean is 0.05 and the evidential output says 0.15.

**Section 6 (why a GP escapes).** Result 5 is about a loss whose minimiser is asked to *be* the second-order distribution. A GP does not obtain its posterior by minimising a loss over second-order outputs at each input. Its uncertainty comes from a prior over functions, which makes the observations at different inputs joint draws that share one $f$, and from conditioning on them. In the terms of the argument, all $N$ observations carry information about the same unknown, so the data are not "one observation per draw". The price is that the answer depends on the prior, that is, on the kernel (Week 2.1).
