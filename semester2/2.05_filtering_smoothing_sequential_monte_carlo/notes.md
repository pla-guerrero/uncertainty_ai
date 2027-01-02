# Week 2.5 — Filtering, smoothing, sequential Monte Carlo

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\mathbf x_k$ state at step $k$; $\mathbf y_k$ observation; $y_{1:k}$ all observations up to step $k$; $F$, $Q$ transition matrix and process-noise covariance; $H$, $R$ observation matrix and observation-noise covariance; $\mathbf m^-_k, P^-_k$ predicted and $\mathbf m_k, P_k$ filtered mean and covariance; $\mathbf m^s_k, P^s_k$ smoothed; $\mathbf v_k$ innovation with covariance $S_k$; $K_k$ Kalman gain; $G_k$ smoother gain; $w^{(i)}$ particle weights, $N_\text{eff}$ effective sample size.

Units of the running example: $\delta = 100\,(d/0.40 - 1)$, the deviation of the band depth in percent of its nominal value; $v$ its rate in percent per minute; time in minutes. The numbers of the flight (process noise above all) are a **teaching model**, stated in section 9.

## 1. The problem

Week 1.7 showed that the band depth must be right to 0.147 % for 10 % of $F$, and that a non-fluorescent reference in the scene measures it. Week 1.8 showed that it drifts, by about $+0.09$ % per minute on the morning of the example, so that one look at the reference expires within two minutes. A flight sees the reference now and then; every frame of the canopy in between needs a depth and an uncertainty for it. This is a regression problem in which the regression coefficients move while the data arrive. The week extends the linear-Gaussian calculus of Week 1.9 to that case, in three steps: in real time (filtering), after the flight (smoothing), and outside the Gaussian family (particles).

## 2. The state-space model and the two recursions

**Assumptions.** **S1** The state is a Markov chain: $p(\mathbf x_k \mid \mathbf x_{0:k-1}, y_{1:k-1}) = p(\mathbf x_k \mid \mathbf x_{k-1})$. **S2** An observation depends on the current state only: $p(\mathbf y_k \mid \mathbf x_{0:k}, y_{1:k-1}) = p(\mathbf y_k \mid \mathbf x_k)$.

Under S1 and S2 the **filtering distribution** $p(\mathbf x_k \mid y_{1:k})$ obeys

$$\underbrace{p(\mathbf x_k \mid y_{1:k-1}) = \int p(\mathbf x_k \mid \mathbf x_{k-1})\,p(\mathbf x_{k-1} \mid y_{1:k-1})\,d\mathbf x_{k-1}}_{\text{prediction}}, \qquad \underbrace{p(\mathbf x_k \mid y_{1:k}) \propto p(\mathbf y_k \mid \mathbf x_k)\,p(\mathbf x_k \mid y_{1:k-1})}_{\text{update}} .$$

The prediction is the marginalisation of a joint density; the update is Bayes' rule with the prediction as prior, and S2 is what allows the likelihood of $\mathbf y_k$ to ignore the earlier observations. A step without an observation is a prediction without an update. Everything this week is a way of carrying out these two lines.

## 3. Result 1: the Kalman filter is recursive Bayesian regression

**Assumptions.** **L1** $\mathbf x_k = F\mathbf x_{k-1} + \mathbf q_k$, $\mathbf q_k \sim \mathcal N(0, Q)$, independent of everything earlier. **L2** $\mathbf y_k = H\mathbf x_k + \mathbf r_k$, $\mathbf r_k \sim \mathcal N(0, R)$, independent of everything else. **L3** $\mathbf x_0 \sim \mathcal N(\mathbf m_0, P_0)$ before any observation. **L4** $F$, $Q$, $H$, $R$ are known (they may depend on $k$).

**Claim.** $p(\mathbf x_k \mid y_{1:k}) = \mathcal N(\mathbf m_k, P_k)$ for every $k$, with

$$\mathbf m^-_k = F\mathbf m_{k-1}, \qquad P^-_k = FP_{k-1}F^\top + Q,$$

$$\mathbf v_k = \mathbf y_k - H\mathbf m^-_k, \quad S_k = HP^-_kH^\top + R, \quad K_k = P^-_kH^\top S_k^{-1}, \quad \mathbf m_k = \mathbf m^-_k + K_k\mathbf v_k, \quad P_k = (I - K_kH)P^-_k .$$

*Derivation.* By induction. Suppose $p(\mathbf x_{k-1} \mid y_{1:k-1}) = \mathcal N(\mathbf m_{k-1}, P_{k-1})$; L3 provides the start.

*Prediction.* By L1, $\mathbf x_k$ is a linear function of $\mathbf x_{k-1}$ plus an independent normal variable. A linear function of a normal vector is normal, with the mean and covariance given by the law of propagation (Week 1.1, exact for a linear model): $\mathcal N(F\mathbf m_{k-1},\ FP_{k-1}F^\top + Q)$.

*Update, information form.* By S2 and L2 the update is the regression of Week 1.9, section 4, with weights $\mathbf w = \mathbf x_k$, prior $\mathcal N(\mathbf m^-_k, P^-_k)$, design matrix $X = H$ and noise covariance $\Sigma = R$ (dropping the index $k$):

$$P^{-1} = (P^-)^{-1} + H^\top R^{-1}H, \qquad \mathbf m = P\big((P^-)^{-1}\mathbf m^- + H^\top R^{-1}\mathbf y\big) .$$

*Gain form.* Let $S = HP^-H^\top + R$ and $K = P^-H^\top S^{-1}$. First, $P = P^- - KHP^-$. To verify, multiply by the precision above and use $HP^-H^\top = S - R$:

$$\big((P^-)^{-1} + H^\top R^{-1}H\big)\big(P^- - P^-H^\top S^{-1}HP^-\big) = I - H^\top S^{-1}HP^- + H^\top R^{-1}HP^- - H^\top R^{-1}(S - R)S^{-1}HP^- = I .$$

Second, $PH^\top R^{-1} = K$: indeed $PH^\top R^{-1} = P^-H^\top R^{-1} - K(S - R)R^{-1} = P^-H^\top R^{-1} - KSR^{-1} + K = K$, because $KS = P^-H^\top$. Third, the mean: $\mathbf m = P(P^-)^{-1}\mathbf m^- + PH^\top R^{-1}\mathbf y = (I - KH)\mathbf m^- + K\mathbf y = \mathbf m^- + K(\mathbf y - H\mathbf m^-)$. The posterior is normal, which closes the induction. $\qquad\blacksquare$

**What it means.**

- The filter is exact: under L1–L4 the pair $(\mathbf m_k, P_k)$ is a sufficient statistic of all observations so far. Nothing was approximated; the matrix inverted has the size of the observation, not of the state or of the data record.
- With $F = I$ and $Q = 0$ the state is a fixed weight vector and the recursion reproduces the batch posterior of Week 1.9 after every observation (recursive least squares). The lab verifies it to rounding.
- For a scalar observation of a scalar state, $K = P^-/(P^- + R)$: the share of the prediction's variance in the innovation's variance. $K \to 1$: the prediction is worthless, take the look. $K \to 0$: the look is worthless, keep the prediction.
- $P_k$ does not depend on the observations. The uncertainty of a planned flight can be computed before it.
- $Q$ is what keeps the filter listening. With $Q = 0$, $P_k \to 0$ and $K_k \to 0$: the filter becomes certain of a model that is never exactly right (section 10).

**Innovations.** Given $y_{1:k-1}$, the next observation is $\mathbf y_k = H\mathbf x_k + \mathbf r_k$ with $\mathbf x_k \sim \mathcal N(\mathbf m^-_k, P^-_k)$, hence $\mathbf v_k \sim \mathcal N(0, S_k)$: the predictive distribution of Week 1.9. By the chain rule,

$$\log p(y_{1:K}) = \sum_k \log\mathcal N(\mathbf v_k; 0, S_k) ,$$

the **prediction-error decomposition**. Two uses. It is the likelihood of anything in L4 that is not known, in particular $Q$. And $\mathbf v_k^\top S_k^{-1}\mathbf v_k$, the normalised innovation squared (NIS), has mean $\dim\mathbf y$ if the model is right: a check of the filter's stated uncertainty that needs no truth.

> **Why?** The gain form and the information form give the same posterior. Give one situation in which each is the cheaper or the safer one to compute, and say what the two terms of $P^{-1} = (P^-)^{-1} + H^\top R^{-1}H$ are in the vocabulary of Week 1.9.

## 4. Result 2: the steady state of a random walk seen through noise

The smallest model: scalar state, $F = H = 1$, process variance $q$ per step, observation variance $r$ at every step.

**Claim.** The predicted variance converges to $P^-_\infty = \tfrac12\big(q + \sqrt{q^2 + 4qr}\big)$, the gain to $K_\infty = P^-_\infty/(P^-_\infty + r)$, and the filter to an exponentially weighted mean, $m_k = (1 - K_\infty)m_{k-1} + K_\infty y_k$.

*Derivation.* One cycle is $P = P^-r/(P^- + r)$ followed by $P^-_\text{next} = P + q$. At a fixed point $P^- = P^-r/(P^- + r) + q$, that is $(P^-)^2 - qP^- - qr = 0$, whose positive root is the claim. The map $P^- \mapsto P^-r/(P^- + r) + q$ is increasing and concave with slope $r^2/(P^- + r)^2 < 1$, so the iteration converges from any start. The update of the mean with constant gain is the weighted mean stated. $\qquad\blacksquare$

The ratio $q/r$ alone sets the memory. $q \to 0$: $K \to 0$ and the filter is the running mean of all data. $q \gg r$: $K \to 1$ and the filter holds the last observation. Every "smoothing constant" chosen by eye in an exponential average is a statement about $q/r$ that was not written down.

## 5. Result 3: the Rauch–Tung–Striebel smoother

After the flight the target is $p(\mathbf x_k \mid y_{1:K})$ for all $k$: the **smoothing distribution**.

**Claim.** Under L1–L4, $p(\mathbf x_k \mid y_{1:K}) = \mathcal N(\mathbf m^s_k, P^s_k)$, computed backwards from $\mathbf m^s_K = \mathbf m_K$, $P^s_K = P_K$:

$$G_k = P_kF^\top\big(P^-_{k+1}\big)^{-1}, \qquad \mathbf m^s_k = \mathbf m_k + G_k\big(\mathbf m^s_{k+1} - \mathbf m^-_{k+1}\big), \qquad P^s_k = P_k + G_k\big(P^s_{k+1} - P^-_{k+1}\big)G_k^\top .$$

*Derivation (sketch, complete in its steps).* (i) Given $y_{1:k}$, the pair $(\mathbf x_k, \mathbf x_{k+1})$ is jointly normal with means $\mathbf m_k$, $\mathbf m^-_{k+1}$, covariances $P_k$, $P^-_{k+1}$ and cross-covariance $\mathrm{Cov}(\mathbf x_k, F\mathbf x_k + \mathbf q) = P_kF^\top$. (ii) Conditioning a joint normal on one of its parts: $\mathbf x_k \mid \mathbf x_{k+1}, y_{1:k} \sim \mathcal N\big(\mathbf m_k + G_k(\mathbf x_{k+1} - \mathbf m^-_{k+1}),\ P_k - G_kP^-_{k+1}G_k^\top\big)$. (iii) By S1 and S2, once $\mathbf x_{k+1}$ is given the later observations say nothing more about $\mathbf x_k$, so the same distribution is $p(\mathbf x_k \mid \mathbf x_{k+1}, y_{1:K})$. (iv) Average over $\mathbf x_{k+1} \mid y_{1:K} \sim \mathcal N(\mathbf m^s_{k+1}, P^s_{k+1})$ with the laws of total expectation and total variance: the mean is $\mathbf m_k + G_k(\mathbf m^s_{k+1} - \mathbf m^-_{k+1})$ and the covariance $P_k - G_kP^-_{k+1}G_k^\top + G_kP^s_{k+1}G_k^\top$. $\qquad\blacksquare$

**What it means.** The smoother corrects each filtered estimate by what the future taught about the next state, in proportion to how strongly the two are tied. It never touches the data again: one backward pass over the stored filter output. $P^s_k \le P_k$, with equality at the last step. The result is the posterior of the whole path, the same as conditioning the joint normal distribution of all states on all observations at once (Week 1.9's regression with the path as the weight vector); the recursion only exploits that the path's precision matrix is block-tridiagonal.

**A closed form.** A random walk with variance $q_c$ per unit time, observed exactly at $t = 0$ and $t = T$. Filtered at time $t$: variance $q_ct$. Smoothed: the forward prediction (variance $q_ct$) and the backward prediction from $T$ (variance $q_c(T - t)$) are independent estimates of the same quantity, and precisions add:

$$P^s(t) = \Big(\frac{1}{q_ct} + \frac{1}{q_c(T - t)}\Big)^{-1} = q_c\,\frac{t(T - t)}{T},$$

the Brownian bridge. At mid-interval it is $q_cT/4$, half the filtered variance there.

## 6. Beyond linear and Gaussian: three approximations

If $\mathbf x_k = f(\mathbf x_{k-1}) + \mathbf q_k$ or $\mathbf y_k = h(\mathbf x_k) + \mathbf r_k$ is not linear, the two recursions of section 2 stand but the normal family is not preserved. Three filters keep a mean and a covariance anyway.

- **Extended Kalman filter.** Replace $f$ and $h$ by their tangents at the current mean and apply Result 1 with the Jacobians as $F$ and $H$. This is the first-order law of propagation of Week 1.1 applied at every step, and it fails in the same way: when curvature times spread is not small compared with the scale that matters. For $h = \delta + e + \delta e/100$ (the raw signals of two cameras, lab A6) the neglected term has size $\sigma_\delta\sigma_e/100$, to be compared with the observation noise.
- **Unscented Kalman filter.** Propagate $2n + 1$ deterministically placed sigma points (the mean, and the mean displaced along each principal axis of the covariance) through $f$ or $h$ and take their weighted mean and covariance. It captures curvature along each axis and needs no Jacobian. It does not see a mixed term of two uncorrelated components: $(\delta - m_\delta)(e - m_e)$ vanishes at every sigma point.
- **Ensemble Kalman filter.** Carry $N$ samples; propagate each through the full model; at an observation compute the gain from the sample covariance and shift every member towards a perturbed copy of the observation. Monte Carlo propagation with a linear update: it converges to the Kalman filter as $N \to \infty$ in the linear-Gaussian case, works with $N$ far smaller than the state dimension (with inflation and localisation), and does not represent a non-Gaussian posterior.

All three return a normal approximation with a stated covariance. None of them knows when that statement is wrong.

## 7. Result 4: particles, weights, and why the weights degenerate

A particle filter carries out section 2 by Monte Carlo, with no assumption on $f$, $h$ or the noise beyond S1 and S2.

**Claim (sequential importance sampling).** Draw paths $\mathbf x^{(i)}_{0:k}$ from the prior of the state, and set $w^{(i)}_k \propto w^{(i)}_{k-1}\,p(\mathbf y_k \mid \mathbf x^{(i)}_k)$. Then the weighted sample targets $p(\mathbf x_{0:k} \mid y_{1:k})$.

*Derivation.* $p(\mathbf x_{0:k} \mid y_{1:k}) \propto p(\mathbf x_{0:k})\prod_{j \le k} p(\mathbf y_j \mid \mathbf x_j)$ by S2. Importance sampling (Week 1.13) with the prior of the path as proposal gives weights target over proposal, $\prod_j p(\mathbf y_j \mid \mathbf x_j)$, which is the recursion. $\qquad\blacksquare$

**Claim (what one observation costs).** Let the particles' observed component be $\mathcal N(m, P)$, the observation $y$ have noise variance $s^2$, and $v = y - m$. As $N \to \infty$,

$$\frac{N_\text{eff}}{N} = \frac{(\mathbb E\,w)^2}{\mathbb E\,w^2} = \frac{s\sqrt{2P + s^2}}{P + s^2}\,\exp\Big(-\frac{v^2P}{(P + s^2)(2P + s^2)}\Big) .$$

*Derivation.* With $w(x) = \mathcal N(y; x, s^2)$: $\mathbb E\,w = \mathcal N(y; m, P + s^2)$, the predictive density. The square of a normal density is $\mathcal N(y; x, s^2)^2 = \mathcal N(y; x, s^2/2)/(2s\sqrt\pi)$, so $\mathbb E\,w^2 = \mathcal N(y; m, P + s^2/2)/(2s\sqrt\pi)$. The ratio of the prefactors is $2s\sqrt\pi\,\sqrt{2\pi(P + s^2/2)}/\big(2\pi(P + s^2)\big) = s\sqrt{2P + s^2}/(P + s^2)$, and the exponents combine to $-v^2/(P + s^2) + v^2/(2P + s^2)$. $\qquad\blacksquare$

For $P \gg s^2$ the fraction is $\sqrt2\,s/\sqrt P$ at best: an observation twenty times sharper than the prediction leaves 7 % of the particles. **Degeneracy** follows: without intervention the weights are products of such factors, their variance grows with every observation, and one particle ends with all the weight. The precise observations that make a Kalman filter good make a particle filter poor. In $n$ independently observed dimensions the fractions multiply, so $N$ must grow exponentially with $n$.

**Resampling.** When $N_\text{eff}$ falls below a threshold (commonly $N/2$), draw $N$ particles with probabilities $w^{(i)}$ and reset the weights to $1/N$. Expectations are unchanged on average; the particles that the data ruled out are dropped and the others duplicated, so that the next prediction starts from the posterior. With the dynamics as proposal this is the **bootstrap filter**. It trades degeneracy of the weights for degeneracy of the ancestry: after many resamplings all particles descend from a few early ones, so the past of a particle filter is a poor smoother, and a quantity that never moves (a fixed parameter) is never refreshed.

> **Why?** A particle filter needs more particles when the observations become more precise, and a Kalman filter becomes more accurate. Both are carrying out the same two recursions. Explain where the difference comes from.

## 8. Which tool, in one paragraph

Linear dynamics, linear observations, Gaussian noise: Kalman filter and RTS smoother, exact, cost linear in the number of steps. Mild non-linearity (second-order term below the noise): extended filter. Large state with a model that can only be run, not differentiated: ensemble Kalman filter. Non-Gaussian likelihood or multimodal posterior in a few dimensions: particle filter. The tracking of band depth and dark level belongs to the first class; what takes it out is not non-linearity but a reference that is occasionally not what it is assumed to be (lab A5).

**The library.** The library part of the lab (A6) uses `dynamax`, the library named in the week's outline: state-space models written in JAX (version 1.0.3 when this entry was written). It is not in the course's requirements files: `pip install dynamax`, which brings `tfp-nightly`, `optax`, `jaxtyping` and `fastprogress` with it. Without it the lab runs, skips the calls to the library and the checkpoint skips them too. It is used for two things. `lgssm_smoother` is an independent implementation of Results 1 and 3, against which your own filter and smoother are compared. `extended_kalman_filter` and `unscented_kalman_filter` take the observation function itself and obtain its Jacobian by automatic differentiation, which is the reason to use a library for section 6. Three limits, found by reading the source of that version. It has no notion of a missing observation, so a step without a look is given an emission matrix of zero. It has no bootstrap particle filter for a general model and no ensemble Kalman filter (its one particle method is a Rao–Blackwellised filter for switching linear models), so Result 4 and the ensemble filter stay from scratch. And the option `num_iter` of its extended filter is not a Gauss–Newton iteration: it feeds the updated covariance back as the prior of the next pass and so counts the observation once per pass.

## 9. Worked example

**Teaching model, with assumed numbers.** State $(\delta, v)$; $\delta_{k+1} = \delta_k + \Delta v_k$, $v_{k+1} = v_k$, driven by white noise of spectral density $q_c = 4\times10^{-4}$ (% per minute)$^2$ per minute on the rate, so that the rate wanders by $\sqrt{q_c \times 5} = 0.045$ % per minute in five minutes; over a time $\tau$, $Q = q_c\begin{pmatrix}\tau^3/3 & \tau^2/2\\ \tau^2/2 & \tau\end{pmatrix}$. A look at the reference every five minutes with $s = 0.05$ % (about 120 pixel-frames at 0.556 %). Holding a look until the next is off by $0.09 \times 5 = 0.45$ % from the mean drift alone, three times the requirement.

1. *After a look* (the fourth of the flight, at 15 minutes): $\mathrm{sd}(\delta) = 0.0487$, $\mathrm{sd}(v) = 0.0293$, correlation $0.357$; $P_{\delta\delta} = 0.00237$, $P_{\delta v} = 0.00051$, $P_{vv} = 0.00086$.
2. *Predict five minutes.* $P^-_{\delta\delta} = P_{\delta\delta} + 2\tau P_{\delta v} + \tau^2P_{vv} + q_c\tau^3/3 = 0.00237 + 0.00510 + 0.02152 + 0.01667 = 0.04565$: $\mathrm{sd} = 0.214$ %. The look itself is 5 % of this variance, the uncertainty of the rate 58 %, the wandering of the rate during the gap 37 %. The requirement of 0.147 % is passed after 3.45 minutes.
3. *Update.* $S = 0.04565 + 0.0025 = 0.04815$ (an innovation of standard deviation 0.219 %). Gain: $0.948$ for the depth and $P^-_{v\delta}/S = 0.204$ per minute for the rate: a look that arrives 0.1 % above its prediction moves the depth by 0.095 % and the rate by 0.020 % per minute. The rate is never observed; it is learned through its covariance with the depth.
4. *After the flight.* The smoothed standard deviation is 0.046 % in mid-gap and below 0.05 % everywhere. In terms of fluorescence ($\lvert\partial F/\partial d\rvert = 254.6$, $d = 0.40$): 0.214 % of $d$ is 14.5 % of $F$; 0.048 % is 3.3 %.
5. *Dark level.* Assumed: a random walk with $q_b = 0.2$ DN$^2$ per minute, measured before and after a 20-minute flight. Mid-flight: filtered $\sqrt{0.2 \times 10} = 1.41$ DN, smoothed $\sqrt{0.2 \times 20/4} = 1.00$ DN. One DN in the in-band camera (300 DN per radiance unit) is $1/(300 \times 0.6) = 0.0056$ in $F$, or 0.37 %: at these signal levels the dark level is not where the budget is lost.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| L4, $Q$ too small or zero | Gain falls to zero, intervals shrink around a drifting error: 70 % coverage and a mean NIS of 7.6 in the lab. Misspecification in the sense of Week 1.9 |
| L4, $Q$ too large | Safe and wasteful: intervals several times too wide; the estimate itself barely suffers |
| L4, $Q$ unknown | Estimate it by the likelihood of section 3. One flight with five looks barely constrains it; pool flights |
| L2, Gaussian observation noise | A spoiled look is believed in full. A gate helps only if the prediction is far sharper than the outliers; a mixture likelihood needs particles |
| L1, L2 linear | Extended, unscented or ensemble filter; check the second-order term against the noise |
| S1, white process noise | Drift with memory (temperature, haze) makes innovations correlated: augment the state |
| Enough particles | $N_\text{eff}$ collapses with sharp observations and with dimension; resampling moves the problem to the ancestry |

## 11. Common misconceptions

1. *"The Kalman filter is an approximation that works well in practice."* Under L1–L4 it is the exact posterior. It approximates only when those assumptions do.
2. *"The filter's covariance tells me how well it is doing."* It tells what the model implies. The innovations tell how it is doing.
3. *"Process noise is a tuning knob."* It is a physical statement about how fast the state can change, and it can be estimated. Setting it by eye sets the memory of the filter by eye.
4. *"Smoothing is filtering run twice, so its result is the average of a forward and a backward filter."* Precisions add, not estimates; and the smoother is the posterior of the path, not a signal-processing convenience.
5. *"The unscented filter handles non-linearity."* Along the axes of the covariance, to second order. Not mixed terms of uncorrelated components.
6. *"More precise observations help every filter."* They starve a bootstrap particle filter.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Filtering recursions | predict by marginalising, update by Bayes' rule | S1, S2 |
| Kalman filter | $K = P^-H^\top S^{-1}$, $\mathbf m = \mathbf m^- + K\mathbf v$, $P = (I - KH)P^-$; equal to Week 1.9's regression update | L1–L4 |
| Likelihood | $\log p(y_{1:K}) = \sum_k\log\mathcal N(\mathbf v_k; 0, S_k)$; NIS has mean $\dim\mathbf y$ | L1–L4 |
| Steady state, scalar | $P^-_\infty = \tfrac12(q + \sqrt{q^2 + 4qr})$ | random walk plus noise |
| RTS smoother | $G_k = P_kF^\top(P^-_{k+1})^{-1}$; backward pass over the filter output | L1–L4 |
| Bridge | $P^s(t) = q_ct(T - t)/T$ | random walk, exact ends |
| Importance weights | $w_k \propto w_{k-1}\,p(\mathbf y_k \mid \mathbf x_k)$ | S1, S2, prior as proposal |
| Cost of a look | $N_\text{eff}/N = s\sqrt{2P + s^2}/(P + s^2)$ at $v = 0$ | Gaussian particles and look |

- Filtering equations, Kalman filter, extended and unscented filters, particle filters, RTS smoother: Särkkä & Svensson, *Bayesian Filtering and Smoothing* (2nd ed.), the chapters on each of these topics. Original papers: Kalman, Journal of Basic Engineering 82 (1960); Rauch, Tung & Striebel, AIAA Journal 3 (1965); Gordon, Salmond & Smith, IEE Proceedings F 140 (1993).
- Importance sampling, resampling, degeneracy of weights and of ancestry: Chopin & Papaspiliopoulos, *An Introduction to Sequential Monte Carlo*, the chapters on importance sampling, importance resampling and particle filtering.
- Ensemble Kalman filter, inflation and localisation: Evensen, Vossepoel & van Leeuwen, *Data Assimilation Fundamentals*, the chapters on ensemble methods.
- Numbers of this week: `tests/test_solutions.py` in this folder; the lab's numbers: `tests/test_lab.py`.
