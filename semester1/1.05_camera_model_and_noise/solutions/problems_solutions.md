# Solutions — Week 1.5

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** The relation links the variance of the output to its mean through one fact only: the electron count is Poisson. How many photons arrived and what fraction was converted determine the mean, but not the ratio of variance to mean. So the curve calibrates the conversion between electrons and DN, and nothing upstream of the electrons: not the quantum efficiency, not the optics, not the radiance. Radiance per DN needs a reference of known radiance, which is Week 1.6.

**Section 10.** Relative shot noise is $\sqrt{KS}/S = \sqrt{K/S}$, larger for the dimmer in-band camera. In $F$ each relative noise is multiplied by $|c_i x_i|$, which is about 100 for both radiances (Week 1.1), so the in-band camera's shot noise dominates the noise of $F$. Problem C2 puts numbers on it.

---

## P1

(a) $S = K\nu$; $\mathbb V[\mathrm{DN}] = K^2 \nu + \sigma_r^2 = K \cdot S + \sigma_r^2$.

(b) The output becomes $2(o + KN + \varepsilon_r)$: gain $2K = 1.0$ DN per electron, read noise $2\sigma_r = 8$ DN. In electrons the read noise is $4/0.5 = 8$ before and $8/1.0 = 8$ after. Amplifying after the noise has been added changes nothing that matters; only gain applied *before* a noise source reduces that source's weight in electrons.

(c) Both the mean and the variance of the output are proportional to the mean electron count, with factors $K$ and $K^2$. Their ratio is $K$ whatever the count is, so changing the light level moves a point along the line without changing its slope.

## P2

(a) $A_i - B_i = a_i - b_i$, with mean zero and variance $2\sigma_t^2$ for every pixel; $m_i$ has cancelled. The variance over pixels of the difference therefore estimates $2\sigma_t^2$.

(b) $\tfrac12(A_i + B_i) = m_i + \tfrac12(a_i + b_i)$. The second term has variance $\tfrac14 \cdot 2\sigma_t^2 = \tfrac12\sigma_t^2$ and is independent of $m_i = o_i + g_i S$, whose variance over pixels is $\sigma_o^2 + (pS)^2$.

(c) $\widehat{\sigma_\text{fp}^2} = \mathbb V_\text{pixels}\big[\tfrac12(A + B)\big] - \tfrac14\, \mathbb V_\text{pixels}[A - B]$. If a mean dark frame was subtracted first, its own temporal noise must be removed in the same way.

## P3

(a) Shot equals read: $S = \sigma_r^2/K = 16/0.5 = 32$ DN. Fixed pattern equals shot: $S = K/p^2 = 0.5/10^{-4} = 5000$ DN.

(b) Shot-limited at full well: $\sqrt{S/K} = \sqrt{131\,070} = 362$. With the non-uniformity: $1/\sqrt{K/S + p^2} = 1/\sqrt{7.63 \times 10^{-6} + 10^{-4}} = 96$.

(c) At $S = 30\,000$ DN the temporal variance of one frame is $0.5 \times 30\,000 + 16 = 15\,016$ DN², so the mean of 1000 frames has temporal standard deviation $\sqrt{15.016} = 3.9$ DN, or 0.013 %. The fixed-pattern error is $pS = 300$ DN, or 1.0 %, unchanged by averaging. The total is 1.0 %. With a perfect correction it would be 0.013 %: the averaging bought a factor of nearly 80 that the fixed pattern hides entirely.

## P4

(a) $\hat K = (v_2 - v_1)/(S_2 - S_1) = 9000/18\,000 = 0.50$ DN per electron. $u(v) = v\sqrt{2/999} = 0.0447\,v$: $44.7$ and $447$ DN². They are independent, so

$$u(\hat K) = \frac{\sqrt{44.7^2 + 447^2}}{18\,000} = \frac{450}{18\,000} = 0.025, \qquad \frac{u(\hat K)}{\hat K} = 5.0\,\% .$$

The bright point carries almost all of it.

(b) The uncertainty scales as $1/\sqrt{n - 1}$: a factor of 5 needs 25 times the pixels, about 25 000.

(c) With a relative change $\delta = 0.002$ of the source, the difference gains $\delta\, g_i S$ in pixel $i$. Its mean over pixels is $\delta S = 40$ DN; its variance over pixels is $(\delta\, p\, S)^2 = (0.002 \times 0.01 \times 20\,000)^2 = 0.16$ DN². A *variance* of the difference ignores the mean, so $v_2$ is inflated by only $0.08$ DN², negligible against its uncertainty of 447. Had the noise been computed as half the mean *square* of the difference, the 40 DN offset would have added $40^2/2 = 800$ DN², an error of 8 % in $v_2$ and in $K$. Subtract the mean.

## P5

(a) Dark current $(104.0 - 100.4)/(0.020 - 0.002) = 200$ DN/s. Offset $100.4 - 200 \times 0.002 = 100.0$ DN. The middle point, $100 + 200 \times 0.010 = 102.0$, confirms the line.

(b) Dark signal at 20 ms is 4 DN, so dark shot noise adds $K \times 4 = 2$ DN² to the 16 DN² of read noise: the noise floor rises from 4.0 to $\sqrt{18} = 4.2$ DN.

(c) $1/200 = 0.5\,\%$ at 200 DN and $1/20\,000 = 0.005\,\%$ at 20 000 DN. The error is the same in every frame taken with that offset, so it is common across the frames of a flight and does not average down. At low signal it is as large as the whole 0.5 % input uncertainty of Week 1.1, and it is specific to each camera, which is the harmful kind.

## P6

(a) Block means of $m$ independent values have variance $\sigma^2/m$; half the mean squared difference of two independent block means is $\tfrac12 \cdot 2\sigma^2/m = \sigma^2/m$. A linear drift $r$ per frame moves the centre of each block by $rm$ relative to the previous one, contributing $\tfrac12 (rm)^2$. The two are independent:

$$\sigma_A^2(m) = \frac{\sigma^2}{m} + \frac{r^2 m^2}{2} .$$

(b) Setting the derivative to zero, $-\sigma^2/m^2 + r^2 m = 0$, gives $m^\ast = (\sigma^2/r^2)^{1/3} = (16/10^{-4})^{1/3} = 54$ frames. There $\sigma_A^2 = 0.295 + 0.147 = 0.442$, an Allan deviation of 0.66 DN.

(c) At $m = 2000$: $\sigma_A^2 = 0.008 + 200 = 200$, a deviation of 14 DN, worse than a single frame's 4 DN. Two successive 2000-frame averages differ by 20 DN because the source moved. The average is a precise estimate of a quantity that was not constant.

---

## C1

A Poisson count of $N$ has relative uncertainty $1/\sqrt N$, so 0.1 % needs $N = 10^6$ electrons. One pixel-exposure holds at most $65\,535/0.5 = 131\,070$, so at least $10^6/131\,070 = 7.6$, that is 8 pixel-exposures at full well. By the Cramér–Rao bound for a Poisson mean (Week 1.3), no estimator built from the same electrons has a smaller variance. In practice 0.1 % of *repeatability* is cheap; the fixed pattern and the reference are what cost.

## C2

Relative shot noise $\sqrt{K/S}$: in-band $\sqrt{0.5/18\,800} = 0.516\,\%$; out-of-band $\sqrt{0.5/44\,700} = 0.334\,\%$. The two are independent:

$$u(F) = \sqrt{(104.4 \times 0.00516)^2 + (102.9 \times 0.00334)^2} = \sqrt{0.538^2 + 0.344^2} = 0.64,$$

which is 43 % of $F$ for one pixel in one frame. To reach 10 % of $F$, that is 0.15, average $(0.64/0.15)^2 = 18.2$, so 19 pixel-frames. The in-band camera contributes 71 % of the variance: the dimmer band sets the noise.

## C3

$P(Z > 3) = 0.00135$, so about $5120 \times 0.00135 = 6.9$ pixels are flagged when none is hot. For a family-wise rate of 5 % the Bonferroni threshold is $\Phi^{-1}(1 - 0.05/5120) = 4.27$ standard deviations (Week 1.4).

Both numbers assume the dark values of normal pixels are normally distributed out to four standard deviations. Read noise is close to normal, but dark-current non-uniformity is typically skewed with a long upper tail, so the "null" distribution of good pixels is not normal in exactly the region where the threshold sits. The sensible procedure is to estimate the tail from the data (for example from a robust fit to the core of the histogram) and to look at the p-value histogram before thresholding, as in Week 1.4, problem C3.
