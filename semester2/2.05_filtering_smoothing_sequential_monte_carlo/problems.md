# Problems — Week 2.5

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.5`. Suggested time 1.5 h including the derivation of P2.

Units: $\delta$ is the deviation of the band depth in percent of its nominal value; a look at the reference has standard uncertainty $s = 0.05$ % unless told otherwise; the requirement is 0.147 %.

---

## Section A — this week

### P1. One cycle of the filter (completion)

For this problem the depth is a random walk (no rate). After a look, $\delta \sim \mathcal N(0.30, 0.05^2)$. During the five minutes to the next look the process noise adds a variance of 0.04. The next look reads $y = 0.80$.

(a) Complete: the predicted variance is $\underline{\quad} + \underline{\quad} = \underline{\quad}$, a standard deviation of $\underline{\quad}$ %.
(b) Complete: the innovation is $\underline{\quad}$, its variance $S = \underline{\quad} + \underline{\quad} = \underline{\quad}$, and the gain $K = \underline{\quad}/\underline{\quad} = \underline{\quad}$.
(c) Complete: the updated mean is $0.30 + \underline{\quad} \times \underline{\quad} = \underline{\quad}$ and the updated variance $(1 - \underline{\quad}) \times \underline{\quad} = \underline{\quad}$, a standard deviation of $\underline{\quad}$ %.
(d) Obtain the same variance from the information form: $\underline{\quad} + \underline{\quad} = \underline{\quad}$.
(e) Compute the normalised innovation squared. Under the model it is $\chi^2_1$: is this look surprising?

### P2. The Kalman filter as recursive regression (goal and hint)

Model: $\mathbf x_k = F\mathbf x_{k-1} + \mathbf q_k$, $\mathbf y_k = H\mathbf x_k + \mathbf r_k$, with $\mathbf q_k \sim \mathcal N(0, Q)$, $\mathbf r_k \sim \mathcal N(0, R)$ and $p(\mathbf x_{k-1} \mid y_{1:k-1}) = \mathcal N(\mathbf m_{k-1}, P_{k-1})$.

(a) Derive the predicted mean and covariance.
(b) Write the update as the regression posterior of Week 1.9. Then show that, with $S = HP^-H^\top + R$ and $K = P^-H^\top S^{-1}$, it equals $P = (I - KH)P^-$, $\mathbf m = \mathbf m^- + K(\mathbf y - H\mathbf m^-)$.
(c) Static scalar case: $F = H = 1$, $Q = 0$, prior variance $P_0$, looks of variance $s^2$. Show that the gain at the $n$-th look is $K_n = 1/(n + s^2/P_0)$, and that with a flat prior the filter is the running mean. Evaluate $K_1$ and $K_5$ for $P_0 = 1$, $s = 0.05$.

*Hint.* For (b), multiply the claimed $P$ by the posterior precision and replace $HP^-H^\top$ by $S - R$. Then show $PH^\top R^{-1} = K$.

### P3. Steady state, and a model that is too simple (bare)

The depth as a random walk observed once per gap: process variance $q$ per gap, look variance $r = s^2$.

(a) Derive the steady-state predicted variance $P^-_\infty$ and evaluate it, the gain and the updated standard deviation for $q = 0.04$.
(b) The process variance is 0.008 per minute and a look comes every $\tau$ minutes. Find the largest $\tau$ for which the standard deviation just before a look stays within the requirement.
(c) State the limits of the gain for $q \to 0$ and $q \to \infty$ and what the filter becomes in each.
(d) The true depth is not a random walk: it rises steadily by $c = 0.45$ % per gap. Show that the random-walk filter's innovations settle at a mean of $c/K$, and compare that mean with the innovation standard deviation the filter states. Which printed quantity reveals the problem, and which change of the model removes it?

### P4. Before and after the flight (bare)

The dark level of a camera is a random walk with variance $q_b = 0.2$ DN$^2$ per minute. It is measured, in effect exactly, at take-off ($t = 0$) and at landing ($T = 20$ minutes).

(a) Derive the smoothed variance at time $t$ by combining the prediction forwards from take-off with the prediction backwards from landing.
(b) Evaluate the filtered and the smoothed standard deviation at $t = 10$ and at $t = 5$ minutes.
(c) Convert the smoothed value at mid-flight into an error of $F$ for the in-band camera (300 DN per radiance unit, $d = 0.40$, $F = 1.5$).
(d) At which times does the smoother improve nothing on the filter, and which of the two uncertainties belongs to a product computed during the flight?

### P5. What a look costs a particle filter (bare)

Particles $x^{(i)} \sim \mathcal N(m, P)$ receive weights $w^{(i)} \propto \mathcal N(y; x^{(i)}, s^2)$.

(a) Derive the large-$N$ limit of $N_\text{eff}/N = (\mathbb E\,w)^2/\mathbb E\,w^2$ for $y = m$.
(b) Evaluate it for $s = 0.05$ with $\sqrt P = 1$ (the first look, from the prior) and with $\sqrt P = 0.214$ (a later look, from a five-minute prediction). How many of 2000 particles is that?
(c) Five independent components are each observed once, each at the cost of the later look in (b). What is left of 2000 particles? Of any feasible number, with 100 components?
(d) Which step of the bootstrap filter prevents the compounding in a time series, and what does it destroy?

### P6. A product of two unknowns (bare)

The two cameras give $y_\text{in} = \delta + e + \delta e/100$ and $y_\text{out} = e$ (percent), each with noise $0.0354$ %. Prior: $\delta \sim \mathcal N(0, 1)$ and $e \sim \mathcal N(0, \sigma_e^2)$, independent. The truth is $\delta = 1$, $e = -\sigma_e$. Ignore the noise in (a).

(a) What does the extended filter, linearised at the prior mean, return for $\delta$? Give its error for $\sigma_e = 1$ and for $\sigma_e = 30$, also in units of the standard deviation it states (0.05 %).
(b) State the rule that tells in advance which of the two cases is safe.
(c) List the sigma points of the unscented transform for this prior (state $(\delta, e)$) and show that the product term contributes nothing.
(d) For $e = -30$ and $\delta = 1$: what is the actual standard deviation of $\delta$ after the look, from the noise of the two signals?

---

## Section C — cumulative (unlabelled)

### C1.

In the lab, a filter with $Q = 0$ states a standard deviation of 0.060 % for the depth just before the fifth look; the errors there have a root mean square of 0.32 %. What is the coverage of its 95 % interval at that moment, assuming normal errors? Which result of an earlier week is this, and what would more looks do?

### C2.

Two filters predict the look at 20 minutes: filter A states $\mathcal N(\hat y_A, 0.219^2)$, filter B (with $Q = 0$) states $\mathcal N(\hat y_B, 0.079^2)$. The look falls 0.30 % from both predictions. Compute the logarithmic score of each. What is the sum of such scores over all looks of a flight called, and what does that say about choosing $Q$ by maximum likelihood?

### C3.

A fluorescence map is averaged over the $10^4$ pixels of a plot, all from one frame taken just before a look. The camera noise averages down. What does the depth's uncertainty of 0.214 % (real time) or 0.048 % (after the flight) contribute to the plot mean, and how does it combine between two frames taken 10 s apart?
