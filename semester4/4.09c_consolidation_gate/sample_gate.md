# Written gate — sample paper

60 minutes, closed-book, 50 points. Paper 1 of the rotation: Weeks 3.11, 3.12, 4.1, 4.3, 4.5, 4.8 and 4.9. Write into `gate_attempt.md` and commit before opening `solutions/`.

All numbers are invented for this paper. Scene for Questions 4 and 6: $E_\text{out} = 1100$, $d = 0.30$, hence $E_\text{in} = 330$. Question 6 has $r = 0.35$ and $F = 1.8$, so that $L_\text{in} = 38.565$ and $L_\text{out} = 124.349$.

---

**1. (8 points)**  
(a) Every game on $N = \{1, \dots, k\}$ can be written in one way as $v = \sum_Tc_Tu_T$, where $u_T(S) = 1$ if $T \subseteq S$ and 0 otherwise. Using this, show in at most six lines that efficiency, symmetry, null player and additivity leave only one possible value, $\phi_i = \sum_{T \ni i}c_T/|T|$. Say where each axiom enters.  
(b) $f = 2x_1 + x_2 + 3x_2x_3$ with independent standard normal inputs. Compute the attributions $\phi_1, \phi_2, \phi_3$ at $x = (1, -1, 2)$ and check their sum.  
(c) Compute $S_i$, $\mathrm{Sh}_i$ and $T_i$ for inputs 2 and 3. A colleague fixes $x_3$ at its mean because $S_3 = 0$. What fraction of the variance does he lose?  
(d) Another model is $g = x_1 - x_2$, where $x_1, x_2$ are standard normal with correlation 0.9. Compute the marginal and the conditional attributions at $x = (1.5, 1.0)$. For each of the two, say in one sentence what the number given to $x_2$ means.

**2. (8 points)** A diffusion model uses $x_t = a\,x_0 + s\,\varepsilon$ with $a = 0.8$, $s = 0.6$ and $\varepsilon \sim \mathcal N(0, 1)$ independent of $x_0$.  
(a) For any population of $x_0$, derive in at most five lines $\mathbb E[x_0 \mid x_t] = \big(x_t + s^2\,\partial_x\log p_t(x_t)\big)/a$.  
(b) Let $x_0 = +1$ (sunlit) or $-1$ (shaded) with equal probability. Show that $\hat x_0 = \tanh(a\,x_t/s^2)$. Evaluate $\hat x_0$ and the variance $C_t$ of $x_0$ given $x_t$ at $x_t = 0.3$. A measurement $y = x_0 + n$ with noise $\sigma = 0.5$ gives $y = -0.6$. Compute the exact $\mathbb E[x_0 \mid x_t, y]$, and the estimate $\hat x_0 + C_t\,(y - \hat x_0)/\sigma^2$ that guidance by diffusion posterior sampling (DPS) implies. What is wrong with the second, and which approximation causes it?  
(c) Now a normal prior with standard deviation 0.6 and a measurement with noise 0.2. The DPS samples have the mean $(1 - e^{-\lambda})\,y$ and the variance $(1 - e^{-2\lambda})/(2\lambda)$, in units in which the prior is $\mathcal N(0, 1)$. Compute $\lambda$, the standard deviations of the posterior and of the samples in the original units, and the coverage of the 95 % interval of the samples.  
(d) You compare samplers by the ordinary CRPS of ten members. Which spread does this score favour, and why? Name a check that exposes the sampler of (c).

**3. (7 points)**  
(a) $f(\mathbf x) = \mathrm{relu}(x_1 + x_2 - 1)$ at $\mathbf x = (1.5, 0.5)$. Compute the integrated gradients for the baselines $(0, 0)$ and $(0, 0.5)$. Both are complete. What has changed between them?  
(b) Integrated gradients with baseline $\mathbf 0$ give feature $j$, whose value is 0.8, the attribution $+0.50$. Add $c\,\mathrm{relu}(0.7 - x'_j)$ to the network. For which $c$ does the attribution become $-0.10$? Where does the new network differ from the old one?  
(c) Suppose that for two behaviours on a window around $x_j$ there are always two networks, one of each kind, with the same attribution vector. Show in at most four lines that every rule that reads only the attribution has $\mathrm{Spec} \le 1 - \mathrm{Sens}$ in the worst case. Does the theorem forbid (i) reading the sign of the slope of a *linear* model from its attribution, (ii) learning the local slope from the gradient? One reason each.  
(d) Method A scores 0.03 higher than method B on average; the paired difference has standard deviation 0.20 over independent tiles. How probable is the wrong order with 100 tiles, and how many tiles reduce it to 2.5 %? The true difference also varies between trained networks, with standard deviation 0.04 around 0.03. How probable is the wrong order in a study with one new network and 100 tiles?

**4. (8 points)** Stress $W \in \{0, 1\}$, dry soil $Z \in \{0, 1\}$; $Z$ is the only parent of $W$. The retrieval uses the band depth $\hat d = d(1 + \delta)$, with the same $\delta$ everywhere.  
(a) Derive $P(y \mid do(w)) = \sum_zP(y \mid w, z)\,P(z)$ from the truncated factorisation in at most four lines. State the assumptions.  
(b) Show that the retrieval returns $\hat F = F + k\,r$ with a $k$ that depends on $\delta$, and evaluate $k$ for $\delta = 2\,\%$.  
(c) Use $k = -3.0$. $P(Z = 1) = 0.4$, $P(W = 1 \mid Z = 0) = 0.25$, $P(W = 1 \mid Z = 1) = 0.75$. Mean values in the strata:

| $Z$ | $W$ | $\hat F$ | $r$ |
|---|---|---|---|
| 0 | 0 | 0.75 | 0.35 |
| 0 | 1 | 0.61 | 0.33 |
| 1 | 0 | 0.64 | 0.32 |
| 1 | 1 | 0.43 | 0.29 |

Compute the naive contrast of $\hat F$, the effect of stress on $\hat F$, and the effect of stress on $F$. Compare the first with the last and comment.  
(d) Regard $\hat F = F + k\,r$ as a function of the inputs $F$ and $r$. Compute the marginal Shapley attribution to $r$ for a patch with $r = 0.29$, relative to the mean of all patches. A plant scientist reads it as "canopy structure raises fluorescence here". What is the number right about, and what does it not say?

**5. (7 points)** A gain $\theta$ is fitted through the origin, $y = \theta x$, by minimising $\sum_i\tfrac12(y_i - \theta x_i)^2$. Three levels: $x = (1, 2, 4)$, $y = (2.0, 3.5, 3.0)$.  
(a) For a general loss $\sum_iw_i\ell_i(\theta)$ derive $\partial\hat\theta/\partial w_i$ at $w = \mathbf 1$ in at most five lines, with the conditions.  
(b) Compute $\hat\theta$, the leverages, and for each level the effect on $\hat\theta$ of having it: to first order, and exactly. Which level does the residual point to, and which one decides the gain?  
(c) Compute the standard deviation of $\hat\theta$ from the infinitesimal jackknife. Why is it no warning about the level $x = 4$?  
(d) The same formula is applied to a network whose training was stopped early. Which condition fails, and what should be differentiated instead?

**6. (12 points)** The retrieval $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ with $A = L_\text{in}/(1 - d) = 55.09$ and $B = d\,L_\text{out}/(1 - d) = 53.29$.  
(a) For $y = J(X - x)$ with $\mathrm{Cov}(X) = \Sigma$ define $s_i = \mathrm{Cov}\big(J_i(X_i - x_i), y\big)$. Show in at most six lines that $s_i = J_i(\Sigma J^\top)_i$, that the $s_i$ sum to $J\Sigma J^\top$, and that $s_i$ is the Shapley value of the game $v_\text{on}(S) = J_S\Sigma_{SS}J_S^\top$.  
(b) The relative calibration errors of the two radiances are $e_\text{in} = \varepsilon_c + \tfrac12\varepsilon_d$ and $e_\text{out} = \varepsilon_c - \tfrac12\varepsilon_d$ with independent modes, $u_c = 1.5\,\%$ and $u_d = 0.30\,\%$. Compute $u(F)$ from calibration, the shares of $L_\text{in}$ and $L_\text{out}$, and the shares of the two modes, as fractions of the variance. What does the share of $L_\text{out}$ predict for a small reduction of $u(L_\text{out})$ at fixed correlation, and why is it no advice?  
(c) The state is retrieved with an emulator of the two radiances (flat prior, two bands, two unknowns). Its errors have a standard deviation of 0.030 in each band and are independent between the bands. Noise contributes 0.50 to $F$ per pixel, independent between pixels; calibration is as in (b) and common to all pixels. Compute $u(F)$ for one pixel and for the mean of 400 pixels with the same state, and the figure for the mean if all errors are treated as independent between pixels. Name the dominant effect and its share for the pixel and for the mean.  
(d) You can afford one of three: four times as many frames, which halves the noise of each pixel; a reference that reduces $u_d$ to 0.10 %; or more simulator runs, which halve the emulator error. Choose for the plot mean and for a map of single pixels, with the total of every option. Then name one error with a share of zero in this budget that comes from the simulator, and say why these two bands cannot reveal it.
