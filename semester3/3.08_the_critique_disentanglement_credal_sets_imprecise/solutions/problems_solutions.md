# Solutions — Week 3.8

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Take repeated frames over a static target and compare their scatter with the aleatoric output at the same signal level. The scatter within positions estimates the noise that is redrawn from frame to frame, whatever the model's mean does. If it equals the aleatoric output, the sensor's random noise limits the prediction and a better camera (or more frames) helps. If it is smaller, the difference is misfit or an error that does not change between frames, and the smaller network is the first suspect: reducing a class lowers the replicate variance and raises the squared misfit together. Both reported changes are what a model that became too poor would produce, so they carry no evidence about the sensor.

**Section 8.** The GUM floor, 0.435, is 1.96 standard deviations of the systematic part under rectangular, independent distributions. It promises that over many calibrations whose errors are spread that way, about 95 % of the intervals contain the truth. The owner of one camera pair has one draw, which averaging does not change; the promise applies to them as a degree of belief, if they accept the distributions. The credal floor, 0.590, is the largest error the bounds allow. It promises that the systematic error of *this* pair does not exceed it, if the bounds hold, with no statement about how likely values inside are. One depends on distributions that were assigned, the other on bounds that were stated.

---

## P1

(a) Misfits $-0.40, -0.30, -0.45, -0.25$; mean $\bar b = -0.35$; mean square $(0.16 + 0.09 + 0.2025 + 0.0625)/4 = 0.12875$.

(b) Aleatoric $0.0079 + 0.12875 = 0.13665$. Epistemic $0.12875 - 0.1225 = 0.00625$. Share $0.00625/0.1429 = 4.4\,\%$.

(c) $\bar b^2 + \sigma_t^2 = 0.1225 + 0.0079 = 0.1304$. The reported total, 0.1429, is larger by $0.0125 = 2 \times 0.00625$, because the variance over members is contained in both reported terms and in neither part of the actual error of the mean. The total is nearly right; the split is not: 94 % of the actual error is bias, and it is reported as noise.

(d) Aleatoric and epistemic are outputs of the networks. The noise, 0.0079, can be estimated from repeated frames over a static target or from the photon-transfer curve. $\bar b^2$ is not available without truth; the difference between the aleatoric output and the measured noise is an estimate of $\bar b^2 + v$ to the extent that the variance outputs have settled and no fixed-pattern error is present.

## P2

(a) $(I - H)\mathbf y = (I - H)\mathbf m + (I - H)\boldsymbol\varepsilon$. Expand the squared norm; the cross term has mean zero. Since $I - H$ is symmetric and idempotent, $\mathbb E\lVert(I - H)\boldsymbol\varepsilon\rVert^2 = \sigma^2\operatorname{tr}(I - H) = \sigma^2(N - p)$. Divide by $N - p$.

(b) $\hat\mu(x) = \varphi^\top(\Phi^\top\Phi)^{-1}\Phi^\top\mathbf y$; its variance is $\sigma^2\varphi^\top(\Phi^\top\Phi)^{-1}\varphi$: a fixed $\mathbf m$ shifts the mean only. With $G = \Phi^\top\Phi$, $(\mathbf w^\top\varphi)^2 = \big((G^{1/2}\mathbf w)^\top G^{-1/2}\varphi\big)^2 \le (\mathbf w^\top G\mathbf w)(\varphi^\top G^{-1}\varphi)$, with equality at $\mathbf w = G^{-1}\varphi$. So the quadratic form is the maximum of $(\mathbf w^\top\varphi)^2/\lVert\Phi\mathbf w\rVert^2$; restricting $\mathbf w$ to a subspace cannot raise a maximum. The misfit norm is a minimum over the class, and restricting the class cannot lower it.

(c) At fixed $\mathbf w$, $\tfrac12\log s + (\sigma^2 + b_w^2)/2s$ has derivative $\tfrac1{2s}\big(1 - (\sigma^2 + b_w^2)/s\big)$, zero at $s = \sigma^2 + b_w^2$, a minimum. The excess is $b_w^2$. The squared-error coefficients minimise $\mathbb E_x\,b_w^2$ over the class, so the average at any other coefficients, including those that minimise the likelihood objective, is at least as large.

(d) $0.09 + 64 \times 0.18/61 = 0.279$. Variance over replicates $0.09 \times 3/64 = 0.0042$. True mean squared error $0.18 + 0.0042 = 0.184$.

(e) The posterior variance with $\hat\sigma^2$ plugged in, here $0.279 \times 3/64 = 0.0131$; or the pairs bootstrap. Both are three times larger than the replicate variance because the residuals contain the misfit. Both fall as $1/N$, and the squared bias does not: here they are a fourteenth of it.

## P3

(a) Healthy $[0.5, 0.7]$, drought $[0.1, 0.4]$, disease $[0.1, 0.3]$.

(b) $4 \times [0.1, 0.4] = [0.4, 1.6]$. The upper expected loss is 1.6 without irrigation and 1 with: $\Gamma$-minimax irrigates. Knowing that $P(\text{drought}) < 0.25$ would make the other action better for every member of the set. A cost of irrigation above 1.6 would also change it.

(c) Mixture weights: disease gives $0.1 + 0.2w_3 = 0.2$, so $w_3 = 0.5$; drought gives $0.2w_1 + 0.4w_2 + 0.05 = 0.1$ with $w_1 + w_2 = 0.5$, so $0.1 + 0.2w_2 = 0.05$ and $w_2 = -0.25$. Negative: the point is outside. Intervals per class describe a larger set than the original one. Upper and lower probabilities of single classes do not determine a credal set; the extreme points do.

## P4

(a) $\{\text{drought}\}$: $0.6 \times 0.7 + 0.6 \times 0.3 = 0.6$. $\{\text{drought, disease}\}$: $0.4 \times 0.7 = 0.28$. $\Omega$: 0.12. No conflict. Drought: $\mathrm{Bel} = 0.6$, $\mathrm{Pl} = 1$. Disease: $\mathrm{Bel} = 0$, $\mathrm{Pl} = 0.40$.

(b) Non-empty only for disease–disease: $10^{-4}$. $\kappa = 0.9999$. After normalisation $m_{12}(\{\text{disease}\}) = 1$; drought and healthy have plausibility 0.

(c) Products: $(0, 0, 10^{-4})$, normalised $(0, 0, 1)$. Probability does the same with the same inputs. The unacceptable conclusion comes from assigning exactly zero to hypotheses and treating both sources as fully reliable, not from using sets. This answers part of the objection; whether a rule should normalise the conflict away silently is a separate question, and the one still disputed.

## P5

(a) $s = 0.733/30 = 0.0244$. GUM: $\sqrt{0.0244^2 + 0.2198^2 + 0.0300^2} = 0.223$, half-width 0.437. Credal: $\beta_\text{max} = 207.22 \times 0.002598 + 1.5 \times 0.03464 = 0.538 + 0.052 = 0.590$; $h = 0.590 + 1.645 \times 0.0244 = 0.631$.

(b) $207.22\,a + 0.052 \le 0.15$ gives $a \le 0.047\,\%$ per band.

(c) The triangular density on $\pm2a$ gives $1 - 2 \times \tfrac12 \times \tfrac12 \times \tfrac12 = \tfrac34$. The bounds alone say nothing: lower probability 0, upper probability 1. The three quarters came from the rectangular shape and from independence.

## P6

(a) $P(Z = 1) = \tfrac12q + \tfrac12(1 - q) = \tfrac12$. $P(Y = \text{heads}, Z = 1) = \tfrac12q$. So $P(Y = \text{heads} \mid Z = 1) = q$, with lower value 0 and upper value 1. Before, it was exactly $\tfrac12$. The same happens for $Z = 0$, where it is $1 - q$: whatever is learned, a precise probability becomes vacuous. This is dilation.

(b) $(1.0 - 1.5)/0.234 = -2.14$; $\pi(1.0) = 2\Phi(-2.14) = 0.033$. Possibility of $F < 1$: 0.033. Necessity: $1 - \Pi(F \ge 1) = 0$, since the complement contains $\hat F$. Probability: 0.016. The pair $[0, 0.033]$ brackets it.

---

## C1

All distributions with mean zero and standard deviation 0.234. Chebyshev's inequality gives $P(\lvert X\rvert > h) \le u^2/h^2$, and the bound is approached by putting mass just outside $\pm h$ and the rest at zero, so $1 - u^2/h^2$ is the lower probability of $[-h, h]$. Setting it to 0.95: $h = u/\sqrt{0.05} = 4.47\,u = 1.05$, against 0.459 with $k = 1.96$. The factor 1.96 rests on the shape.

## C2

Weight of the prior $62\,500/756\,944 = 0.0826$. Posterior means from $0.0826 \times 0.396 + 0.9174 \times 0.4035 = 0.40288$ to $0.40354$: width $0.0826 \times 0.008 = 0.00066$, or 0.165 % of $d$. The imprecision of the prior alone is larger than the requirement of 0.147 %, while every single posterior has a standard deviation of 0.00115 (0.29 %). One panel reading satisfies neither; more readings reduce both, since the weight of the prior falls.

## C3

In the scatter: shot noise and read noise, which are redrawn in each frame (and flicker of the light). Not in it: response non-uniformity, dark-level error, calibration error, band-depth error, which are the same in all 50 frames. Across pixels, a smooth model cannot follow the fixed pattern; it appears as residual and is reported as aleatoric, although averaging frames does not reduce it. Errors common to all pixels appear in neither: they are learned as part of the mean. The gap between within-pixel scatter and residual variance therefore has two sources, misfit of the model and fixed pattern of the camera, and a flat-field or a shifted second pass is needed to separate them.
