# Solutions — Week 2.5

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The two terms of $P^{-1} = (P^-)^{-1} + H^\top R^{-1}H$ are the prior precision and the precision the observation contributes ($X^\top\Sigma^{-1}X$ in Week 1.9, the Fisher information of the data): precisions add. The gain form inverts $S$, which has the size of the observation: it is the cheap one when a single look updates a state of any size, and it is the natural one for a filter, which needs the covariance $P^-$ anyway for the next prediction. The information form inverts matrices of the size of the state: it is the cheap one when many observations update a small state at once (a calibration with a hundred levels), and the safe one when the prior is vague or flat, because "no prior information" is the number zero in precision and infinity in covariance. Numerically, $P = (I - KH)P^-$ is a difference of nearly equal matrices after a precise look and can lose symmetry or positivity; the symmetric (Joseph) form $(I - KH)P^-(I - KH)^\top + KRK^\top$ is the same matrix and does not.

**Section 7.** The recursions are the same; the representation of the distribution is not. The Kalman filter carries two parameters and performs the update analytically: multiplying a normal prior by a sharp normal likelihood is exact however sharp it is, and a sharper likelihood simply gives a sharper posterior. The bootstrap particle filter carries samples that were placed *before* the observation was seen, by the dynamics, and the update can only reweight them. A sharp likelihood means the posterior occupies a small part of the region the samples cover, so few samples fall in it: the fraction is $\sqrt2\,s/\sqrt P$. It is importance sampling with a proposal (the prediction) that becomes a worse match to the target (the posterior) as the observation improves. The remedies follow from this diagnosis: more particles, or a proposal that uses the observation, so that the samples are placed where the posterior will be.

---

## P1

(a) $0.0025 + 0.04 = 0.0425$; standard deviation $0.206$ %.

(b) Innovation $0.80 - 0.30 = 0.50$; $S = 0.0425 + 0.0025 = 0.0450$; $K = 0.0425/0.0450 = 0.944$.

(c) Mean $0.30 + 0.944 \times 0.50 = 0.772$; variance $(1 - 0.944) \times 0.0425 = 0.00236$; standard deviation $0.0486$ %.

(d) $23.53 + 400 = 423.5$, and $1/423.5 = 0.00236$.

(e) $0.50^2/0.0450 = 5.56$: the look is 2.36 predicted standard deviations from its prediction, and $P(\chi^2_1 > 5.56) = 0.018$. Surprising, not damning: one such look in fifty is expected. It is a reason to look at the next innovations, and at the frame of the panel, not a reason to reject the look.

## P2

(a) $\mathbf x_k = F\mathbf x_{k-1} + \mathbf q_k$ is a linear function of a normal vector plus an independent normal vector, hence normal, with mean $F\mathbf m_{k-1}$ and covariance $\mathbb E\big[(F\boldsymbol\epsilon + \mathbf q)(F\boldsymbol\epsilon + \mathbf q)^\top\big] = FP_{k-1}F^\top + Q$, where $\boldsymbol\epsilon = \mathbf x_{k-1} - \mathbf m_{k-1}$ and the cross terms vanish by independence.

(b) The observation depends on the past only through $\mathbf x_k$, so $p(\mathbf x_k \mid y_{1:k}) \propto p(\mathbf y_k \mid \mathbf x_k)\,\mathcal N(\mathbf x_k; \mathbf m^-, P^-)$: the regression of Week 1.9 with $X = H$, $\Sigma = R$ and prior $\mathcal N(\mathbf m^-, P^-)$. Hence $P^{-1} = (P^-)^{-1} + H^\top R^{-1}H$ and $\mathbf m = P\big((P^-)^{-1}\mathbf m^- + H^\top R^{-1}\mathbf y\big)$.

*Covariance.* With $HP^-H^\top = S - R$,

$$\big((P^-)^{-1} + H^\top R^{-1}H\big)\big(P^- - P^-H^\top S^{-1}HP^-\big) = I - H^\top S^{-1}HP^- + H^\top R^{-1}HP^- - H^\top R^{-1}(S - R)S^{-1}HP^- .$$

The last term is $-H^\top R^{-1}HP^- + H^\top S^{-1}HP^-$, which cancels the two before it: the product is $I$, so $P = P^- - KHP^- = (I - KH)P^-$.

*Gain.* $PH^\top R^{-1} = P^-H^\top R^{-1} - K(S - R)R^{-1} = P^-H^\top R^{-1} - KSR^{-1} + K = K$, since $KS = P^-H^\top$.

*Mean.* $P(P^-)^{-1} = I - KH$, so $\mathbf m = (I - KH)\mathbf m^- + K\mathbf y = \mathbf m^- + K(\mathbf y - H\mathbf m^-)$.

(c) With $Q = 0$ and $F = 1$ nothing happens in the prediction, and precisions add at each look: $1/P_{n-1} = 1/P_0 + (n - 1)/s^2$. Then $K_n = P_{n-1}/(P_{n-1} + s^2) = 1/(1 + s^2/P_{n-1}) = 1/(n + s^2/P_0)$. With a flat prior, $K_n = 1/n$ and $m_n = m_{n-1} + (y_n - m_{n-1})/n$, the running mean. For $P_0 = 1$, $s = 0.05$: $K_1 = 1/1.0025 = 0.9975$, $K_5 = 1/5.0025 = 0.1999$. The gain falls as $1/n$ for ever: each new look counts for less, which is right if and only if the quantity does not move.

## P3

(a) Update $P = P^-r/(P^- + r)$, prediction $P^- = P + q$. At the fixed point $(P^-)^2 - qP^- - qr = 0$, so $P^-_\infty = \tfrac12\big(q + \sqrt{q^2 + 4qr}\big) = \tfrac12(0.04 + \sqrt{0.0016 + 0.0004}) = 0.04236$: standard deviation $0.206$ %. Gain $0.04236/0.04486 = 0.944$; updated variance $0.00236$, standard deviation $0.0486$ %.

(b) The fixed-point equation solved for the process variance per gap: $q = (P^-)^2/(P^- + r)$. With $P^- = 0.147^2 = 0.02161$: $q = 0.02161^2/0.02411 = 0.01937$, so $\tau = 0.01937/0.008 = 2.42$ minutes.

(c) $q \to 0$: $P^- \to 0$ and $K \to 0$; the filter averages all looks with equal weight and a new look changes nothing. $q \to \infty$: $K \to 1$; the filter holds the last look and forgets the rest. With $K = 0.944$ it is close to the second: each look replaces what came before.

(d) Let $L$ be the steady error (truth minus estimate) after an update. The prediction is then wrong by $L + c$; the update removes the fraction $K$ of it: $L = (1 - K)(L + c)$, so $L = c(1 - K)/K$ and the prediction error is $L + c = c/K = 0.45/0.944 = 0.477$ %. The filter states an innovation standard deviation of $\sqrt{0.04236 + 0.0025} = 0.212$ %: the innovations sit 2.25 of their standard deviations from zero, all on the same side, and their squared mean alone gives a normalised innovation squared of 5.1 where 1 is expected. A sequence of innovations with a mean is the signature of a missing state. Adding the rate to the state (the local linear trend of the lab) removes it: the filter then learns the drift from the innovations instead of being surprised by it at every look.

## P4

(a) Forwards from take-off the level at time $t$ is known with variance $q_bt$; backwards from landing with variance $q_b(T - t)$. The increments of a random walk over disjoint intervals are independent, so these are two independent estimates and precisions add: $P^s(t) = \big(1/q_bt + 1/q_b(T - t)\big)^{-1} = q_b\,t(T - t)/T$.

(b) At 10 minutes: filtered $\sqrt{0.2 \times 10} = 1.41$ DN, smoothed $\sqrt{0.2 \times 10 \times 10/20} = 1.00$ DN. At 5 minutes: filtered $\sqrt{0.2 \times 5} = 1.00$ DN, smoothed $\sqrt{0.2 \times 5 \times 15/20} = 0.87$ DN.

(c) $\delta L_\text{in} = 1.00/300 = 0.0033$, and $\delta F = \delta L_\text{in}/(1 - d) = 0.0056$, which is 0.37 % of $F$. Small at full signal. The same DN error weighs more on a dark target, where the signal is a fraction of this one while the dark level is the same.

(d) At landing, and at any time after the last observation: the smoother has no later data there. A product computed during the flight can only use the past, and its uncertainty is the filter's; quoting the smoother's for it would understate the error in mid-flight by a factor $\sqrt2$.

## P5

(a) With $w(x) = \mathcal N(y; x, s^2)$ and $x \sim \mathcal N(m, P)$: $\mathbb E\,w = \mathcal N(y; m, P + s^2)$, which at $y = m$ is $1/\sqrt{2\pi(P + s^2)}$. Since $\mathcal N(y; x, s^2)^2 = \mathcal N(y; x, s^2/2)/(2s\sqrt\pi)$, $\mathbb E\,w^2 = \mathcal N(y; m, P + s^2/2)/(2s\sqrt\pi)$, at $y = m$ equal to $1/\big(2s\sqrt\pi\sqrt{2\pi(P + s^2/2)}\big)$. The ratio is

$$\frac{(\mathbb E\,w)^2}{\mathbb E\,w^2} = \frac{2s\sqrt\pi\,\sqrt{2\pi(P + s^2/2)}}{2\pi(P + s^2)} = \frac{s\sqrt{2P + s^2}}{P + s^2} .$$

(b) $\sqrt P = 1$: $0.05\sqrt{2.0025}/1.0025 = 0.0706$, or 141 of 2000. $\sqrt P = 0.214$: $0.05\sqrt{0.0941}/0.0483 = 0.318$, or 635 of 2000 (the lab, which uses the unrounded predicted variance, prints 636).

(c) The weights of independent components multiply, and so do the fractions: $0.318^5 = 0.0033$, which leaves 6.5 of 2000 particles. With 100 components, $0.318^{100} = 2\times10^{-50}$: no ensemble survives. The number of particles needed grows exponentially with the number of independently observed dimensions, which is why particle filters are tools for small states and ensemble Kalman filters are used for large ones.

(d) Resampling. After it the particles are an unweighted sample of the current posterior, and the next look costs one factor of 0.318, not a product of all earlier ones. It destroys the diversity of the past: the survivors share few ancestors, so earlier states and anything constant are represented by a handful of distinct values.

## P6

(a) The linearised model is $y_\text{in} = \delta + e$, $y_\text{out} = e$, so $\hat\delta = y_\text{in} - y_\text{out}$. In truth $y_\text{in} - y_\text{out} = \delta(1 + e/100)$. For $\sigma_e = 1$: $\hat\delta = 0.99$, error $-0.01$ %, 0.2 of the stated standard deviation. For $\sigma_e = 30$: $\hat\delta = 0.70$, error $-0.30$ %, six stated standard deviations.

(b) Compare the second-order term over the prior, $\sigma_\delta\sigma_e/100$, with the noise of the observation, 0.035 %: 0.01 % is below it, 0.30 % is eight times above it. Curvature times spread against the scale that matters, as for the law of propagation in Week 1.1.

(c) For a state of dimension 2 with covariance $\mathrm{diag}(1, \sigma_e^2)$ and mean zero the five points are $(0, 0)$, $(\pm c, 0)$ and $(0, \pm c\,\sigma_e)$ for some scale $c$. At each of them $\delta e = 0$, so the transformed points are those of the linear function $\delta + e$: the unscented transform returns the extended filter's answer exactly.

(d) $\delta = (y_\text{in} - y_\text{out})/(1 + y_\text{out}/100)$. The derivatives at $e = -30$, $\delta = 1$ are $1/0.7 = 1.429$ with respect to $y_\text{in}$ and $-1/0.7 - 0.7/(0.49 \times 100) = -1.443$ with respect to $y_\text{out}$. Standard deviation: $0.0354\sqrt{1.429^2 + 1.443^2} = 0.072$ %, against the 0.050 % the linearisation states: with 30 % less light the in-band signal responds 30 % less to the depth.

---

## C1

The errors are $0.32/0.060 = 5.3$ times the stated standard deviation, so the 95 % interval covers with probability $2\Phi(1.96/5.3) - 1 = 0.29$. (The 70 % of the lab is the average over the whole flight, including the steps just after a look, where the filter is still right.) It is misspecification in the sense of Week 1.9, section 7: the posterior's width follows the model's own information, here a model in which the rate never changes. More looks make it worse: the stated width shrinks like that of a regression, the gain falls, and the error is set by how far the rate has wandered since the filter stopped listening.

## C2

$\log\mathcal N(0.30; 0, 0.219^2) = -0.34$ and $\log\mathcal N(0.30; 0, 0.079^2) = -5.59$: filter B loses 5.3 nats on this one look for claiming a precision it does not have. The sum of the logarithmic scores of the one-step predictions over a flight is the log likelihood (the prediction-error decomposition). Choosing $Q$ by maximum likelihood is therefore choosing the filter whose own forecasts of the next look score best under a proper scoring rule (Week 1.11): it rewards honest widths, not narrow ones.

## C3

The depth is one number per frame (apart from its fixed per-pixel pattern, Week 1.7), so its error is common to all pixels of the frame and does not average down over the plot: fully correlated errors add linearly (Week 1.1). The plot mean carries $254.6 \times 0.40 \times 0.00214 = 0.218$, or 14.5 % of $F$, in real time, and $254.6 \times 0.40 \times 0.00048 = 0.049$, or 3.3 %, after the flight, whatever the number of pixels. Two frames taken 10 s apart share almost the same depth error, since the error changes on the time scale of the gap between looks: averaging them gains almost nothing on this term. Frames from different gaps are less correlated, and the smoother's covariance between times (the off-diagonal blocks of the path's posterior) is what a mosaic's budget needs.
