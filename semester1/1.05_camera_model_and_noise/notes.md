# Week 1.5 — Camera model and noise

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols this week: $S$ mean signal above the dark level in DN; $K$ system gain in DN per electron; $\sigma_r$ read noise in DN; $p$ relative pixel response non-uniformity (PRNU); $\sigma_o$ offset non-uniformity (DSNU) in DN.

## 1. The problem

Part A treated the noise of a radiance as a given number. This week it is derived from the physics of the detector and measured from frames, so that the "Type A" entries of the budget rest on a model that can be checked. The tool is the photon-transfer curve: a plot of noise variance against mean signal whose slope and intercept are the camera's gain and read noise.

The method needs nothing but frames of a steady target. It does need them **raw**: any correction, resampling or compression applied before you see the numbers changes their statistics.

## 2. From photons to digital numbers

For one pixel during one exposure:

1. Photons arrive; a fraction (the quantum efficiency) is converted to electrons. Thermal generation adds dark electrons. The total number of electrons $N$ is Poisson distributed.
2. The charge is converted to a voltage, amplified and digitised. In the linear range the output is

   $$\mathrm{DN} = o + K N + \varepsilon_r + \varepsilon_q ,$$

   with offset $o$, gain $K$ (DN per electron), read noise $\varepsilon_r$ of variance $\sigma_r^2$ and digitisation error $\varepsilon_q$ of variance $1/12$ (a rectangular distribution of width one DN, Week 1.1).

Pixels differ. Pixel $i$ has its own response $g_i = 1 + p\,\eta_i$ and offset $o_i = o + \sigma_o \zeta_i$, fixed in time. These are the **fixed-pattern** terms.

**Assumptions for the results below.**
- **C1** The electron count is Poisson and independent between pixels and frames.
- **C2** The output is linear in the electron count.
- **C3** Read noise is independent of the signal, with the same variance in every frame.
- **C4** The target is steady and uniform over the region analysed.

## 3. Result 1: the photon-transfer relation

**Claim.** Under C1–C3 the temporal variance of a pixel is linear in its mean signal above dark:

$$\sigma_t^2 = K\,S + \sigma_r^2 + \tfrac{1}{12}, \qquad S = \mathbb E[\mathrm{DN}] - o .$$

*Derivation.* $\mathbb E[\mathrm{DN}] = o + K\,\mathbb E[N]$, so $S = K\,\mathbb E[N]$. For a Poisson variable the variance equals the mean, so

$$\mathbb V[K N] = K^2\, \mathbb V[N] = K^2\, \mathbb E[N] = K \cdot K\,\mathbb E[N] = K\,S .$$

Read noise and digitisation are independent of $N$ and add their variances. $\qquad\blacksquare$

The gain appears because the noise is counted in electrons but reported in DN: multiplying a Poisson count by $K$ multiplies its mean by $K$ and its variance by $K^2$. The ratio of variance to mean therefore reveals $K$, without knowing how many photons arrived. That is the whole method.

> **Why?** The derivation never used the quantum efficiency or the radiance of the target. Why not, and what does that imply about what a photon-transfer curve can and cannot calibrate?

## 4. Result 2: differencing two frames removes the fixed pattern

**Claim.** For two frames $A$ and $B$ of the same steady scene at the same exposure, the variance over pixels of their difference is twice the temporal variance, whatever the fixed pattern and whatever the scene:

$$\mathbb V_\text{pixels}[A - B] = 2\,\sigma_t^2 .$$

By contrast, the variance over pixels of a single frame of a uniform target is

$$\mathbb V_\text{pixels}[A] = \sigma_t^2 + (p\,S)^2 + \sigma_o^2 .$$

*Derivation.* Write $A_i = m_i + a_i$ and $B_i = m_i + b_i$, where $m_i = o_i + g_i S$ is the pixel's mean, identical in both frames, and $a_i$, $b_i$ are independent zero-mean temporal fluctuations of variance $\sigma_t^2$. Then $A_i - B_i = a_i - b_i$: the mean cancels pixel by pixel, and the difference has variance $2\sigma_t^2$. For a single frame, $m_i$ varies over pixels with variance $(pS)^2 + \sigma_o^2$ and is independent of $a_i$, so the variances add. $\qquad\blacksquare$

Strictly, $\sigma_t^2$ differs slightly from pixel to pixel because $g_i$ does; the variance of the difference estimates its average.

## 5. Three regimes

Collecting the terms for a single uncorrected pixel:

$$\sigma^2(S) = \underbrace{\sigma_r^2 + \tfrac1{12} + \sigma_o^2}_{\text{floor}} + \underbrace{K S}_{\text{shot}} + \underbrace{(pS)^2}_{\text{fixed pattern}} .$$

| Regime | Dominant term | Noise grows as | Signal-to-noise grows as |
|---|---|---|---|
| Low signal | read noise | constant | $S$ |
| Middle | shot noise | $\sqrt S$ | $\sqrt S$ |
| High signal | fixed pattern | $S$ | constant, $1/p$ |

The boundaries are at $S = \sigma_r^2/K$ (read equals shot) and $S = K/p^2$ (shot equals fixed pattern).

**The shot-noise limit.** With shot noise alone, $\mathrm{SNR} = S/\sqrt{KS} = \sqrt{S/K} = \sqrt{N}$: the square root of the number of electrons. This is the Cramér–Rao bound for a Poisson mean (Week 1.3). The best a pixel can do in one frame is $\sqrt{N_\text{full well}}$.

## 6. Result 3: fitting the curve, and how well

From a pair of frames over $n$ pixels, the temporal variance estimate $\hat v = \tfrac12 \mathbb V_\text{pixels}[A - B]$ has, for approximately normal fluctuations,

$$u(\hat v) = v \sqrt{\frac{2}{n - 1}} .$$

The uncertainty is proportional to the variance itself, so points at high signal are noisier in absolute terms. A straight-line fit of $\hat v$ against $S$ should therefore be **weighted** by $1/u^2$:

$$\hat\beta = (X^\top W X)^{-1} X^\top W y, \qquad \mathrm{Cov}(\hat\beta) = (X^\top W X)^{-1} .$$

This is the maximum-likelihood estimator for independent normal errors of known variance, and its covariance is the inverse Fisher information (Week 1.3). The slope is $K$; the intercept is $\sigma_r^2 + \tfrac1{12}$.

Two practical points. The intercept is an extrapolation to zero signal and is poorly determined by bright points; read noise is better taken from the difference of two dark frames. And the fit must be confined to the linear range (section 8).

## 7. Dark current, linearity, drift

- **Dark current.** The mean of dark frames against exposure time is a line: its intercept is the offset, its slope the dark current in DN/s. Dark electrons are Poisson too and add $K \times (\text{dark signal})$ to the temporal variance.
- **Linearity.** Plot signal above dark against exposure time for a steady target. Fit a line at low signal and look at the residuals at high signal, as a fraction of the signal.
- **Drift and the Allan variance.** For a series $y_1, y_2, \dots$ of frame means, average in consecutive blocks of $m$ and define

  $$\sigma_A^2(m) = \tfrac12 \big\langle (\bar y_{k+1} - \bar y_k)^2 \big\rangle .$$

  White noise of variance $\sigma^2$ contributes $\sigma^2/m$. A linear drift of $r$ per frame shifts successive block means by $rm$ and contributes $\tfrac12 (rm)^2$. The sum is smallest at $m^\ast = (\sigma^2/r^2)^{1/3}$: averaging more frames than that makes the result worse.

## 8. What breaks

| Assumption dropped | Consequence for the photon-transfer curve |
|---|---|
| C2, linearity: response compresses towards full well | Output fluctuations shrink by the local slope; the curve bends below the line and a fit over the full range underestimates $K$ |
| Saturation | Pinned pixels have no variance; the curve turns over. A falling variance at high signal is the signature |
| C4, target not steady between the two frames | The difference contains the change of the source; variance inflated, $K$ overestimated |
| C1, pixels not independent (resampling, demosaicing, compression, binning in software) | Variance reduced and correlated between neighbours; $K$ underestimated |
| Raw data replaced by corrected data (dark-subtracted, flat-fielded, gamma-encoded) | The offset is gone, the noise is rescaled pixel by pixel, or the relation is no longer linear. The method does not apply |
| C3, signal-dependent electronics noise | Curvature at low signal |

## 9. Worked example

Sensor: $K = 0.5$ DN per electron, $\sigma_r = 4$ DN, $p = 1\,\%$, 16-bit output, full well near 65 000 DN.

- **In electrons.** Read noise $4/0.5 = 8$ electrons; full well $65\,535/0.5 \approx 131\,000$ electrons.
- **Regime boundaries.** Read equals shot at $S = 16/0.5 = 32$ DN. Shot equals fixed pattern at $S = 0.5/10^{-4} = 5000$ DN. Over most of the range an uncorrected pixel is limited by its response non-uniformity, not by photon noise.
- **Best single-pixel SNR.** Shot-limited at full well: $\sqrt{131\,000} = 362$. With 1 % PRNU uncorrected: $1/\sqrt{K/S + p^2} = 96$ at $S = 65\,000$ DN.
- **What a single frame would say.** Fitting the spatial variance of one frame against signal gives an apparent gain of about 2 DN per electron, four times too large, because the fixed pattern is counted as noise.
- **How well $K$ is known.** Five exposures below 20 000 DN, 5120 pixels each: the weighted fit gives $K = 0.493 \pm 0.007$, a relative uncertainty of 1.4 %. Including the points up to 59 000 DN, where this sensor compresses by about 2 %, pulls the estimate down to 0.481: 4 % below the truth, almost three times the stated uncertainty and invisible in it.

## 10. Where this enters the uncertainty budget

The temporal variance of a pixel in DN becomes, through the radiometric coefficient $c$, the independent (frame-to-frame) part of the radiance uncertainty: $u_\text{ind}(L) = c\,\sigma_t(S)$. It shrinks with averaging over frames and over pixels. The fixed pattern does not shrink with frames; it is *structured* (different in every pixel, identical in every frame). After a flat-field correction its place is taken by the uncertainty of the flat field, which has the same structure. The offset and dark current enter as a correction with its own uncertainty, which matters most at low signal: the in-band channel, which is the dimmer of the two.

> **Why?** The two cameras observe radiances that differ by a factor of about 2.5. Which camera's radiance has the larger *relative* shot noise, and what does Week 1.1 say about how much that matters for $F$?

## 11. Common misconceptions

1. *"Noise is the standard deviation of a flat image."* That is temporal noise plus fixed pattern. They behave differently under averaging and belong in different rows of the budget.
2. *"Averaging $n$ frames reduces the error by $\sqrt n$."* Only the temporal part, and only until drift takes over.
3. *"More gain gives a better signal-to-noise ratio."* Gain multiplies signal and shot noise alike. It helps only against noise added after the amplifier.
4. *"The photon-transfer curve calibrates the camera."* It gives electrons per DN. It says nothing about radiance per DN, which needs a reference.
5. *"The data are 16-bit, so the precision is 1 in 65 536."* The precision of a full-well pixel is 1 in 362.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Photon transfer | $\sigma_t^2 = K S + \sigma_r^2 + \tfrac1{12}$ | C1–C3 |
| Pair difference | $\mathbb V_\text{pixels}[A - B] = 2\sigma_t^2$ | steady scene, same exposure |
| Single frame | $\sigma_t^2 + (pS)^2 + \sigma_o^2$ | uniform target |
| Shot-noise limit | $\mathrm{SNR} \le \sqrt N$ | Poisson statistics |
| Variance of a variance | $u(\hat v) = v\sqrt{2/(n-1)}$ | approximately normal fluctuations |
| Allan variance | $\sigma^2/m + \tfrac12 (rm)^2$, minimum at $(\sigma^2/r^2)^{1/3}$ | white noise plus linear drift |

- The linear camera model, photon transfer, and the measurement procedures for dark current, linearity and non-uniformity: EMVA Standard 1288, Release 4.0 (linear): the chapter on the camera model and the chapters on methods for sensitivity, linearity and noise, for dark current, and for spatial non-uniformity.
- Photon transfer in depth, including the three regimes on log–log axes: Janesick, *Photon Transfer* (SPIE 2007), chapters 3–5.
- Allan variance: Allan, Proceedings of the IEEE 54 (1966).
- Numbers of section 9: `tests/test_solutions.py` for the analytic ones; the fitted values are reproduced by the lab, with tolerances in `tests/test_lab.py`.
