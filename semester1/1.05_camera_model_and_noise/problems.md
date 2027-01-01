# Problems — Week 1.5

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.5`. Suggested time 2 h.

Use $K = 0.5$ DN per electron, $\sigma_r = 4$ DN, $p = 1\,\%$ and a full well of 65 535 DN unless told otherwise.

---

## Section A — this week

### P1. The photon-transfer relation (completion)

A pixel outputs $\mathrm{DN} = o + K N + \varepsilon_r$, with $N \sim \mathrm{Poisson}(\nu)$ and $\varepsilon_r$ independent of $N$ with variance $\sigma_r^2$.

(a) Complete: $S = \mathbb E[\mathrm{DN}] - o = \underline{\quad}$ and $\mathbb V[\mathrm{DN}] = K^2\,\underline{\quad} + \sigma_r^2 = \underline{\quad}\cdot S + \sigma_r^2$.
(b) A second amplifier stage multiplies the output by 2 after the read noise has been added. What are the new gain and the new read noise in DN? What is the read noise in electrons before and after?
(c) Explain in two sentences why the slope of variance against mean gives the gain without any knowledge of the light level.

### P2. Differencing (goal and hint)

Two frames $A$ and $B$ of the same steady scene. Pixel $i$ has mean $m_i$ in both frames and independent temporal fluctuations of variance $\sigma_t^2$.

(a) Show that the variance over pixels of $A - B$ estimates $2\sigma_t^2$ regardless of how $m_i$ varies.
(b) Show that the variance over pixels of $\tfrac12(A + B)$ for a uniform target is $\tfrac12\sigma_t^2 + (pS)^2 + \sigma_o^2$.
(c) Combine (a) and (b) into an estimator of the fixed-pattern variance.

*Hint.* Write $A_i = m_i + a_i$, $B_i = m_i + b_i$.

### P3. Regimes and limits (bare)

(a) At which signal does shot noise equal read noise, and at which does the fixed pattern equal shot noise?
(b) Give the best single-frame signal-to-noise ratio of one pixel with and without the 1 % response non-uniformity.
(c) After averaging 1000 frames of a target at 30 000 DN without flat-field correction, what is the relative error of one pixel's value? What would it be if the non-uniformity were corrected perfectly?

### P4. How well is the gain known?

A two-point photon-transfer measurement gives temporal variances $v_1 = 1000$ and $v_2 = 10\,000$ DN² at signals $S_1 = 2000$ and $S_2 = 20\,000$ DN, each variance estimated from $n = 1000$ pixel differences.

(a) Give $\hat K$ and its relative standard uncertainty, treating the signals as exact.
(b) How many pixels are needed for 1 %?
(c) The two frames of the bright pair were taken while the lamp drifted by 0.2 % between them. Estimate the resulting error in $v_2$ and compare it with its statistical uncertainty. (Consider what a uniform relative change of the signal between the frames does to the variance over pixels of the difference, given the 1 % non-uniformity.)

### P5. Dark frames

Mean dark levels at exposures of 2, 10 and 20 ms are 100.4, 102.0 and 104.0 DN.

(a) Give the offset and the dark current.
(b) How much does dark shot noise add to the temporal variance at 20 ms? Compare with the read noise.
(c) The offset used in a radiance calibration is wrong by 1 DN. Give the relative error of a radiance measured at a signal of 200 DN and at 20 000 DN. Is this error independent, structured or common across the frames of a flight?

### P6. How many frames?

A series of frame means has white noise of standard deviation 4 DN per frame and a linear drift of 0.01 DN per frame.

(a) Derive the Allan variance at block size $m$.
(b) Find the block size that minimises it and the Allan deviation there.
(c) A colleague averages 2000 frames. What is the Allan deviation at that block size, and what does it tell them?

---

## Section C — cumulative

### C1.

You want the radiance of a calibration target to 0.1 % from the camera, limited only by photon statistics. How many electrons must be collected in total? With the full well above, what is the smallest number of pixel-exposures that can deliver it? Which earlier result says that no estimator can do better?

### C2.

The in-band camera records 18 800 DN and the out-of-band camera 44 700 DN above dark on a vegetation target, per pixel and frame. Considering shot noise only, give the relative noise of each radiance and the resulting noise of $F$ for one pixel and one frame, as a fraction of $F = 1.5$. (Sensitivity coefficients times radiances from Week 1.1: $+104.4$ and $-102.9$.) How many pixel-frames must be averaged to bring it to 10 % of $F$?

### C3.

To find hot pixels you flag every pixel of a 5120-pixel dark frame whose value exceeds the mean by more than three standard deviations. How many pixels do you expect to flag if none is hot? What threshold keeps the probability of any false flag at 5 %, and what assumption about the distribution of dark values does your answer rest on?
