# Problems — Week 5.1

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=5.1`. Budget 1 h. **Core: P1, P2, P4** (about 10, 30 and 20 minutes; P2 is the derivation of the week). P3, P5, P6 and section C are optional.

Conventions of the notes: poses take body to world, right errors, twist $(\boldsymbol\rho, \boldsymbol\theta)$. All values are teaching values.

---

## Section A — this week

### P1. A lever arm of 30 m (completion) — core

A UAV flies level. Its pose has independent errors with $\sigma_\rho = 0.02$ m and $\sigma_\theta = 0.5°$ on every axis. A target is rigidly known in the body frame, 30 m straight below: $\bar{\mathbf p}_2 = (0, 0, -30)$, $\bar R_2 = I$, $\Sigma_2 = 0$.

(a) Complete: $\boldsymbol\theta_1 \times \bar{\mathbf p}_2 = (\underline{\quad}\,\theta_y,\ \underline{\quad}\,\theta_x,\ \underline{\quad})$.
(b) Complete: the variance of the horizontal position of the target, per axis, is $\underline{\quad}^2 + (\underline{\quad} \times \underline{\quad})^2 = \underline{\quad}$ m², a standard deviation of $\underline{\quad}$ m. The vertical standard deviation is $\underline{\quad}$ m.
(c) Complete: the covariance of the first horizontal component with $\theta_y$ is $\underline{\quad}$ m rad and their correlation is $\underline{\quad}$.
(d) What would $\Sigma_1 + \Sigma_2$ have given for the horizontal standard deviation?

### P2. Two compounded poses (goal and hint) — core

(a) Show that $T\,\mathrm{Exp}(\boldsymbol\xi)\,T^{-1} = \mathrm{Exp}(\mathrm{Ad}_T\boldsymbol\xi)$ and find $\mathrm{Ad}_T$.
(b) Derive the first-order covariance of $T_1T_2$ for right errors, with a cross-covariance $\Sigma_{12}$. Mark the one step that is an approximation.
(c) For independent errors, show that $\tfrac12[A\boldsymbol\xi_1, \boldsymbol\xi_2]$ does not shift the mean and is uncorrelated with the first-order error. At which order in the errors does the covariance change?
(d) Derive the covariance of the relative pose $T_1^{-1}T_2$. What happens when both poses carry the same error, $\boldsymbol\xi_1 = \boldsymbol\xi_2$, and $\bar T_1^{-1}\bar T_2$ is the identity?

*Hint.* Insert $\bar T_2\bar T_2^{-1}$ behind $\mathrm{Exp}(\boldsymbol\xi_1)$. For (a), conjugate the $4 \times 4$ matrix of the twist.

### P3. The attitude row (bare) — optional

(a) Derive $\delta\boldsymbol\theta^+ = \mathrm{Exp}(\hat{\boldsymbol\omega}\tau)^\top\delta\boldsymbol\theta - J_r\tau(\delta\mathbf b_g + \mathbf n_g)$.
(b) Derive the Jacobian of a position fix with antenna offset $\mathbf l$ with respect to $\delta\boldsymbol\theta$.
(c) An update returns $\widehat{\delta\theta}$ of 8° about one axis. By how much, in percent of itself, does the reset change the components of the attitude error *perpendicular* to that axis? Use $J_r \approx I - \tfrac12[\cdot]_\times$.

### P4. Is this filter consistent? (bare) — core

(a) Prove that $\mathbf e^\top P^{-1}\mathbf e \sim \chi^2_n$ for $\mathbf e \sim \mathcal N(0, P)$, and give the mean when the true covariance is $\Sigma$ instead.
(b) In 25 independent simulated flights the average NEES of the pose (6 components) is 8.1. Write the statistic and its distribution, and decide at the 5 % level. ($\chi^2_{150}$: 2.5 % and 97.5 % quantiles 118.0 and 185.8.)
(c) A colleague uses 300 successive epochs of *one* flight instead and obtains a much narrower band. What is wrong with it, and why is the same procedure correct for NIS?
(d) $n = 2$; the stated variances are 1 and 1, the true ones 1.9 and 0.1. What is the mean NEES? What do you conclude about the test?
(e) All covariances given to a linear filter are too small by a factor of 4. What are its mean NEES and mean NIS, and what has happened to the estimates?

### P5. Centimetre positions, decimetre pixels (bare) — optional

(a) Derive the error of the ground point of a centre pixel in level flight at height $h$ from $\delta\mathbf p$ and $\delta\boldsymbol\theta$.
(b) In unaccelerated level flight, show that the accelerometer bias $b_x$ and the tilt $\theta_y = b_x/g$ cannot be told apart from GNSS positions.
(c) With $u(b_a) = 0.05$ m/s² per axis and $h = 30$ m, compute the resulting ground error per axis and for both axes together, and compare with a GNSS error of 0.02 m.
(d) Name two changes to the flight, and one to the processing, that reduce it.

### P6. Three points and two modes (bare) — optional

(a) $X = h\tan(\alpha + \theta)$, $h = 30$ m, $\alpha = 30°$, $\sigma_\theta = 5°$. Compute the mean with the unscented transform for $n = 1$, $\kappa = 2$, and compare with $X(0)$ and with the second-order formula.
(b) A lateral position has prior $\mathcal N(2, 10^2)$ m. Ranges fix its absolute value at 8 m but not its sign. What is the probability of the positive side?
(c) State mean and standard deviation of that two-valued posterior. Why is this a poor report?

---

## Section C — cumulative (unlabelled, optional)

### C1.

A GNSS position error has a standard deviation of 0.02 m; 90 % of its variance has an exponential correlation with a time constant of 60 s, the rest is white. A hovering UAV averages 300 fixes over 60 s. What is the standard uncertainty of the mean, and what would you have stated for independent fixes?

### C2.

The two cameras of a stereo pair are triggered 5 ms apart at a flying speed of 5 m/s. The ground sampling is 1.5 cm, and the in-band radiance changes by 5 % per pixel. What does this do to $F$ at reflectance 0.40, and which trigger synchronisation would keep the effect below 10 % of $F$? How does the answer change if the two images are registered to each other by matching features?

### C3.

A consistent 15-state filter is changed to state covariances four times too small. By how many nats does its expected log score worsen? By how many if they are four times too large? What is the coverage of its 95 % interval for one component in the first case?
