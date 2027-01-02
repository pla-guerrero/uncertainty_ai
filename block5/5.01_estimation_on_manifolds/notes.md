# Week 5.1 — Estimation on manifolds

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W. All flights and sensor values are **teaching values**, not the specification of an instrument.

Additional symbols: $R$ rotation matrix, $\mathbf p$ position, $T = (R, \mathbf p)$ pose; $[\mathbf a]_\times$ cross-product matrix, $[\mathbf a]_\times\mathbf b = \mathbf a \times \mathbf b$; $\boldsymbol\xi = (\boldsymbol\rho, \boldsymbol\theta)$ twist; $\mathrm{Exp}$, $\mathrm{Log}$ exponential map and its inverse; $\mathrm{Ad}_T$ adjoint; $J_r, J_l$ right and left Jacobian of SO(3); $\mathbf m^-, P^-$ predicted and $\mathbf m, P$ updated mean and covariance; $\boldsymbol\nu$, $S$, $K$ innovation, its covariance and the gain; $\Phi$ error-state transition matrix (Week 2.5 wrote $F$; here $F$ is fluorescence). $R_z$ is the covariance of a measurement, to keep $R$ for rotations.

## 1. The problem

Every pixel of an orthomosaic is placed on the ground with the pose of the camera at the exposure. A pose has a position, which is a vector, and a rotation, which is not: rotations cannot be added, and three angles cannot be averaged or given a normal distribution without further agreement. This week makes "the covariance of a pose" precise, propagates it, estimates it with a filter, and tests whether the stated covariance is true.

## 2. Conventions (used throughout Block 5)

| Choice | This course |
|---|---|
| Pose | $T = \begin{pmatrix} R & \mathbf p\\ 0 & 1\end{pmatrix}$ takes **body** coordinates to **world** coordinates: $\mathbf x^w = R\,\mathbf x^b + \mathbf p$ |
| World, body axes | east, north, up; body $z$ up through the vehicle, $x$ towards the nose |
| Rotation | $3 \times 3$ matrix. Quaternions are another storage format for the same object |
| Error | on the **right**, in the body frame: $T = \bar T\,\mathrm{Exp}(\boldsymbol\xi)$, $\boldsymbol\xi \sim \mathcal N(0, \Sigma)$ |
| Order of the twist | **translation first**: $\boldsymbol\xi = (\boldsymbol\rho, \boldsymbol\theta)$ |
| Sign | true equals estimate compounded with error |

Solà, Deray & Atchuthan work with the right error and the same order. Barfoot places the error on the left, $T = \mathrm{Exp}(\boldsymbol\xi)\bar T$. GTSAM uses the right error with the rotation **first**. A covariance matrix without these choices is not interpretable. Left and right errors are related by $\boldsymbol\xi_\text{left} = \mathrm{Ad}_{\bar T}\boldsymbol\xi_\text{right}$ (section 3).

## 3. Rotations and poses as Lie groups

Rotations form a group under multiplication and a smooth three-dimensional surface in the space of matrices; poses likewise, with six dimensions. Near the identity the surface is described by its tangent space, and the matrix exponential maps the tangent space onto the group:

$$\mathrm{Exp}(\boldsymbol\theta) = e^{[\boldsymbol\theta]_\times} = I + \tfrac{\sin\theta}{\theta}[\boldsymbol\theta]_\times + \tfrac{1 - \cos\theta}{\theta^2}[\boldsymbol\theta]_\times^2, \qquad \mathrm{Exp}(\boldsymbol\rho, \boldsymbol\theta) = \exp\begin{pmatrix}[\boldsymbol\theta]_\times & \boldsymbol\rho\\ 0 & 0\end{pmatrix} = \big(\mathrm{Exp}(\boldsymbol\theta),\ J_l(\boldsymbol\theta)\boldsymbol\rho\big).$$

The first closed form follows from $[\boldsymbol\theta]_\times^3 = -\theta^2[\boldsymbol\theta]_\times$, which folds the series into a sine and a cosine. An uncertain pose is a normal distribution **in the tangent space at the mean**, carried to the group by $\mathrm{Exp}$. This is a good description while the angles stay well below $\pi$.

**The adjoint. Claim.** $T\,\mathrm{Exp}(\boldsymbol\xi)\,T^{-1} = \mathrm{Exp}(\mathrm{Ad}_T\boldsymbol\xi)$, exactly, with $\mathrm{Ad}_T = \begin{pmatrix} R & [\mathbf p]_\times R\\ 0 & R\end{pmatrix}$.

*Derivation.* Since $TX^nT^{-1} = (TXT^{-1})^n$, conjugation passes through the exponential series, and it is enough to conjugate the matrix $X$ of the twist. With $R[\boldsymbol\theta]_\times R^\top = [R\boldsymbol\theta]_\times$,

$$T\begin{pmatrix}[\boldsymbol\theta]_\times & \boldsymbol\rho\\ 0 & 0\end{pmatrix}T^{-1} = \begin{pmatrix}[R\boldsymbol\theta]_\times & R\boldsymbol\rho - [R\boldsymbol\theta]_\times\mathbf p\\ 0 & 0\end{pmatrix},$$

and $-[R\boldsymbol\theta]_\times\mathbf p = [\mathbf p]_\times R\boldsymbol\theta$. Reading off translation and rotation gives the matrix. $\qquad\blacksquare$

The adjoint moves an error from one frame to another. Its off-diagonal block is the lever arm: a rotation at one point is a displacement at another.

**Two further facts.** To first order in $\boldsymbol\varepsilon$, $\mathrm{Exp}(\boldsymbol\theta + \boldsymbol\varepsilon) = \mathrm{Exp}(\boldsymbol\theta)\,\mathrm{Exp}(J_r(\boldsymbol\theta)\boldsymbol\varepsilon)$ with $J_r(\boldsymbol\theta) = J_l(-\boldsymbol\theta) = I - \tfrac12[\boldsymbol\theta]_\times + \dots$. And the product of two exponentials is the **Baker–Campbell–Hausdorff** series, $\mathrm{Log}(\mathrm{Exp}(\mathbf a)\mathrm{Exp}(\mathbf b)) = \mathbf a + \mathbf b + \tfrac12[\mathbf a, \mathbf b] + \tfrac1{12}\big([\mathbf a, [\mathbf a, \mathbf b]] + [\mathbf b, [\mathbf b, \mathbf a]]\big) + \dots$, where for twists $[\mathbf a, \mathbf b] = \big(\boldsymbol\theta_a \times \boldsymbol\rho_b + \boldsymbol\rho_a \times \boldsymbol\theta_b,\ \boldsymbol\theta_a \times \boldsymbol\theta_b\big)$.

## 4. Result 1: the covariance of two compounded poses

**Assumptions.** **C1** $T_i = \bar T_i\,\mathrm{Exp}(\boldsymbol\xi_i)$ with $\mathbb E\,\boldsymbol\xi_i = 0$ and covariances $\Sigma_1$, $\Sigma_2$; $\mathbb E[\boldsymbol\xi_1\boldsymbol\xi_2^\top] = \Sigma_{12}$. **C2** The errors are small enough that products of their components can be neglected against the errors retained, direction by direction.

**Claim.** $T = T_1T_2$ has mean $\bar T = \bar T_1\bar T_2$ and right error $\boldsymbol\xi \approx A\boldsymbol\xi_1 + \boldsymbol\xi_2$ with $A = \mathrm{Ad}_{\bar T_2^{-1}}$. Hence

$$\Sigma \approx A\,\Sigma_1A^\top + \Sigma_2 + A\,\Sigma_{12} + \Sigma_{12}^\top A^\top, \qquad A = \begin{pmatrix}\bar R_2^\top & -\bar R_2^\top[\bar{\mathbf p}_2]_\times\\ 0 & \bar R_2^\top\end{pmatrix} .$$

*Derivation.* Insert $\bar T_2\bar T_2^{-1}$ and use the adjoint identity with $T = \bar T_2^{-1}$:

$$T_1T_2 = \bar T_1\,\mathrm{Exp}(\boldsymbol\xi_1)\,\bar T_2\,\mathrm{Exp}(\boldsymbol\xi_2) = \bar T_1\bar T_2\,\big(\bar T_2^{-1}\mathrm{Exp}(\boldsymbol\xi_1)\bar T_2\big)\,\mathrm{Exp}(\boldsymbol\xi_2) = \bar T\,\mathrm{Exp}(A\boldsymbol\xi_1)\,\mathrm{Exp}(\boldsymbol\xi_2) .$$

Up to here nothing was neglected. The series of section 3 gives $\boldsymbol\xi = A\boldsymbol\xi_1 + \boldsymbol\xi_2 + \tfrac12[A\boldsymbol\xi_1, \boldsymbol\xi_2] + \dots$; C2 drops the brackets. The covariance of a linear combination is the law of propagation (Week 1.1) with the cross terms. For the entries of $A$: $\bar T_2^{-1} = (\bar R_2^\top, -\bar R_2^\top\bar{\mathbf p}_2)$, and $[\bar R_2^\top\mathbf p]_\times\bar R_2^\top = \bar R_2^\top[\mathbf p]_\times$. $\qquad\blacksquare$

**What the second-order terms add.** Let $\mathbf a = A\boldsymbol\xi_1$ and $\mathbf b = \boldsymbol\xi_2$ be independent with mean zero. The bracket $\tfrac12[\mathbf a, \mathbf b]$ is bilinear. Its mean is zero, so the mean pose is not shifted at this order, and it is uncorrelated with $\mathbf a$ and with $\mathbf b$, so it adds nothing to $\Sigma$ at third order. At **fourth** order it contributes its own covariance, $\tfrac14\mathbb E\big[[\mathbf a, \mathbf b][\mathbf a, \mathbf b]^\top\big]$, and the double brackets contribute through their covariance with $\mathbf a + \mathbf b$. These terms are written out in Barfoot & Furgale, IEEE Transactions on Robotics 30 (2014), and coded in lab A2. If the two errors are correlated the mean can shift at second order.

**What it means.** The position part of $A\boldsymbol\xi_1$ is $\bar R_2^\top(\boldsymbol\rho_1 + \boldsymbol\theta_1 \times \bar{\mathbf p}_2)$: displacement plus angle times lever arm. For a lever arm $\ell$ and isotropic errors, across the lever arm the variance is $2\sigma_\rho^2 + \ell^2\sigma_\theta^2$; along it, only $2\sigma_\rho^2$ to first order, while the bracket has standard deviation $\ell\sigma_\theta^2/\sqrt2$ there. Here first order fails first along the lever arm, where the stated uncertainty is smallest.

**Inverse and relative pose.** $T^{-1} = \bar T^{-1}\mathrm{Exp}(-\mathrm{Ad}_{\bar T}\boldsymbol\xi)$, so $\Sigma_\text{inv} = \mathrm{Ad}_{\bar T}\Sigma\,\mathrm{Ad}_{\bar T}^\top$, exactly. For $T_{12} = T_1^{-1}T_2$ the error is $\boldsymbol\xi_2 - A\boldsymbol\xi_1$ with $A = \mathrm{Ad}_{\bar T_{12}^{-1}}$: errors common to both poses cancel, and the covariance without its cross term overstates a relative pose.

> **Why?** Both poses in a product are uncertain, but only $\Sigma_1$ is transformed by an adjoint. Why is $\Sigma_2$ left alone, and what would change with errors on the left?

## 5. Result 2: the Kalman update as Gaussian conditioning

Week 2.5 derived the filter as recursive regression. The form needed here is the conditioning of a joint normal distribution, which also carried Gaussian processes (Week 2.1).

**Claim.** If $(\mathbf x, \mathbf z)$ is jointly normal with means $\mathbf m^-, \bar{\mathbf z}$, covariances $P^-, S$ and cross-covariance $C$, $S$ invertible, then $\mathbf x \mid \mathbf z \sim \mathcal N\big(\mathbf m^- + K(\mathbf z - \bar{\mathbf z}),\ P^- - KSK^\top\big)$ with $K = CS^{-1}$.

*Derivation.* Let $\mathbf e = \mathbf x - \mathbf m^- - K(\mathbf z - \bar{\mathbf z})$. Then $\mathrm{Cov}(\mathbf e, \mathbf z) = C - KS = 0$. Jointly normal and uncorrelated variables are independent, so the distribution of $\mathbf e$ does not change when $\mathbf z$ is given: normal, mean 0, covariance $P^- - KC^\top - CK^\top + KSK^\top = P^- - KSK^\top$. Add back the part fixed by $\mathbf z$. $\qquad\blacksquare$

With $\mathbf z = H\mathbf x + \mathbf r$, $\mathbf r \sim \mathcal N(0, R_z)$ independent: $C = P^-H^\top$, $S = HP^-H^\top + R_z$, which is the filter of Week 2.5. The extended, the unscented and the error-state filter all use this claim; they differ in how they obtain $\bar{\mathbf z}$, $S$ and $C$.

## 6. Result 3: the error-state filter

A mean and covariance cannot be kept for $R$ itself. The error-state filter keeps a **nominal state** on the manifold and a normal distribution for the **error**, which is small and lives in a vector space. For IMU and GNSS the nominal state is $\mathbf p, \mathbf v, R$ and the biases $\mathbf b_a, \mathbf b_g$. The error is $(\delta\mathbf p, \delta\mathbf v, \delta\boldsymbol\theta, \delta\mathbf b_a, \delta\mathbf b_g)$, with $R_\text{true} = R\,\mathrm{Exp}(\delta\boldsymbol\theta)$ and the others additive in world or sensor axes. Its pose part is the twist of section 2 with $\boldsymbol\rho = R^\top\delta\mathbf p$, to first order.

**Assumptions.** **E1** Errors small: terms of second order dropped. **E2** IMU noise $\mathbf n_a, \mathbf n_g$ and GNSS noise white, normal, with known covariance, independent of each other. **E3** Biases are random walks. **E4** The antenna's lever arm $\mathbf l$ is known.

**Claim.** Over a step $\tau$, with $\hat{\mathbf a} = \mathbf a_m - \mathbf b_a$, $\hat{\boldsymbol\omega} = \boldsymbol\omega_m - \mathbf b_g$,

$$\delta\boldsymbol\theta^+ = \mathrm{Exp}(\hat{\boldsymbol\omega}\tau)^\top\delta\boldsymbol\theta - J_r(\hat{\boldsymbol\omega}\tau)\,\tau\,(\delta\mathbf b_g + \mathbf n_g), \qquad \delta\mathbf v^+ = \delta\mathbf v - R[\hat{\mathbf a}]_\times\tau\,\delta\boldsymbol\theta - R\,\tau\,(\delta\mathbf b_a + \mathbf n_a),$$

$\delta\mathbf p^+ = \delta\mathbf p + \tau\delta\mathbf v$ plus $\tau/2$ times the change of $\delta\mathbf v$. A fix $\mathbf z = \mathbf p + R\mathbf l + \mathbf r$ has innovation $\delta\mathbf p - R[\mathbf l]_\times\delta\boldsymbol\theta + \mathbf r$.

*Derivation.* The true rate is $\hat{\boldsymbol\omega} - \delta\mathbf b_g - \mathbf n_g$. By the two facts of section 3,

$$R_\text{true}^+ = R\,\mathrm{Exp}(\delta\boldsymbol\theta)\,\mathrm{Exp}(\hat{\boldsymbol\omega}\tau)\,\mathrm{Exp}\big(-J_r\tau(\delta\mathbf b_g + \mathbf n_g)\big) = \underbrace{R\,\mathrm{Exp}(\hat{\boldsymbol\omega}\tau)}_{R^+}\,\mathrm{Exp}\big(\mathrm{Exp}(\hat{\boldsymbol\omega}\tau)^\top\delta\boldsymbol\theta\big)\,\mathrm{Exp}\big(-J_r\tau(\delta\mathbf b_g + \mathbf n_g)\big),$$

and to first order the last two exponents add. For the velocity, $R_\text{true}(\hat{\mathbf a} - \delta\mathbf b_a - \mathbf n_a) \approx R(I + [\delta\boldsymbol\theta]_\times)\hat{\mathbf a} - R(\delta\mathbf b_a + \mathbf n_a)$ and $[\delta\boldsymbol\theta]_\times\hat{\mathbf a} = -[\hat{\mathbf a}]_\times\delta\boldsymbol\theta$. The same step gives the fix. $\qquad\blacksquare$

The coefficients of the errors are the blocks of $\Phi$; $P^- = \Phi P\Phi^\top + \Gamma Q\Gamma^\top$, with $\Gamma$ mapping the IMU noise and the steps of the bias walks into the error. The update is section 5 with prior mean zero.

**Injection and reset.** After an update the error has mean $\widehat{\delta\boldsymbol\theta}$. It is moved into the nominal state, $R \leftarrow R\,\mathrm{Exp}(\widehat{\delta\boldsymbol\theta})$, and the error is from now on measured from there: the new error is $\mathrm{Log}\big(\mathrm{Exp}(\widehat{\delta\boldsymbol\theta})^{-1}\mathrm{Exp}(\delta\boldsymbol\theta)\big) \approx J_r(\widehat{\delta\boldsymbol\theta})(\delta\boldsymbol\theta - \widehat{\delta\boldsymbol\theta})$. The attitude block of $P$ is multiplied by this Jacobian from both sides. The correction is of second order in the filter's errors and is often left out.

## 7. Result 4: NEES and NIS

The **normalised estimation error squared** is $\mathbf e^\top P^{-1}\mathbf e$ with $\mathbf e$ the error and $P$ the covariance the filter states. The **normalised innovation squared** is $\boldsymbol\nu^\top S^{-1}\boldsymbol\nu$.

**Assumptions.** **N1** $\mathbf e \sim \mathcal N(0, P)$ with $P$ the *stated* covariance, invertible. **N2** For averages over runs: independent runs. **N3** For NIS: linear-Gaussian model, correctly specified.

**Claim.** (a) Under N1, NEES $\sim \chi^2_n$: mean $n$, variance $2n$. Under N2, $M$ times the average over $M$ runs is $\chi^2_{nM}$. (b) Under N3 the innovations at different times are independent, and the sum of NIS over $K$ fixes of dimension $m$ is $\chi^2_{mK}$. (c) If instead the error has mean $\mathbf b$ and covariance $\Sigma$, the mean NEES is $\mathrm{tr}(P^{-1}\Sigma) + \mathbf b^\top P^{-1}\mathbf b$.

*Derivation.* (a) Factor $P = LL^\top$. Then $\mathbf u = L^{-1}\mathbf e$ has covariance $L^{-1}PL^{-\top} = I$: independent standard normal components, and $\mathbf e^\top P^{-1}\mathbf e = \mathbf u^\top\mathbf u$. Sums of independent $\chi^2$ variables add their degrees of freedom. (b) Given the earlier observations, $\boldsymbol\nu_k \sim \mathcal N(0, S_k)$ (Week 2.5). $S_k$ does not depend on the observations, so this conditional distribution is the same whatever they were: $\boldsymbol\nu_k$ is independent of them, hence of the earlier innovations. Apply (a) to each. (c) $\mathbb E\,\mathbf e^\top P^{-1}\mathbf e = \mathrm{tr}\big(P^{-1}\mathbb E\,\mathbf e\mathbf e^\top\big)$ and $\mathbb E\,\mathbf e\mathbf e^\top = \Sigma + \mathbf b\mathbf b^\top$. $\qquad\blacksquare$

**Reading it.**

- NEES values of one run at successive times are correlated, because the errors are. They must be averaged over runs, not treated as independent along a run. NIS may be averaged along a run.
- For the error-state filter N1 and N3 hold to first order only.
- If $P_0$, $Q$ and $R_z$ are all too small by the factor $c$, the gains and the estimates are unchanged, and NEES and NIS are both $c$ times their nominal value. If only one of them is wrong, the gain is wrong too and no single factor describes the result.
- A mean of $n$ is necessary, not sufficient: by (c), overconfidence in one direction can be offset by caution in another. Look at the blocks separately.
- NIS needs no truth, and it sees only what reaches the innovations. An error that the state can follow, such as a slowly varying GNSS error, makes NIS *small* while the estimate is wrong by more than stated. In the lab, tuning on NIS then makes matters worse.

> **Why?** NIS is the check that can be made in the field, NEES the one that matters. Give an error source of your own system that passes the first and fails the second, and say which measurement would expose it.

## 8. Without the tangent, and without the Gaussian

**Unscented transform.** For $\mathbf x \sim \mathcal N(\mathbf m, P)$ take the $2n + 1$ points $\mathbf m$ and $\mathbf m \pm \sqrt{n + \kappa}\,\mathbf L_i$, with $\mathbf L_i$ the columns of a factor $LL^\top = P$, and weights $\kappa/(n + \kappa)$ and $1/2(n + \kappa)$. The weighted points reproduce mean and covariance, and by symmetry all odd moments; the mean of a function is therefore exact up to third-degree terms. First order misses $\tfrac12\mathrm{tr}(HP)$ with $H$ the Hessian. Example: $X = h\tan(\alpha + \theta)$, a ray at $\alpha = 30°$ from $h = 30$ m with an attitude error of 5°: the mean is shifted by $h\tan\alpha\sec^2\!\alpha\,\sigma^2 = 0.176$ m, which three points recover (0.180 with the higher terms) and the tangent does not. At 0.5° the shift is 2 mm. The **unscented filter** obtains $\bar{\mathbf z}$, $S$, $C$ of section 5 in this way. On a manifold the points are drawn in the tangent space, $\bar T\,\mathrm{Exp}(\boldsymbol\xi_i)$, and their mean is found by iteration. It still returns one mean and one covariance.

**Particle filter.** Week 2.5 derived it: weights multiplied by the likelihood, effective sample size $N_\text{eff} = 1/\sum_iw_i^2$, resampling below a threshold. Poses need nothing new, since a particle is a pose and the noise enters through $\mathrm{Exp}$. What it offers here is a posterior with **several modes**. A range to one beacon during a straight pass cannot distinguish a path from its mirror image. If the noise is also symmetric, the posterior odds of a path and its mirror image equal their prior odds, however many ranges arrive, until the path turns. A filter with one mean picks a side at its first linearisation, and every later update is made on that side. The price of particles is that the weight of each mode performs a random walk through the resampling steps, and zero is absorbing: a mode without particles does not return. $N_\text{eff}$ measures the weights at one moment. It does not count how many distinct ancestors are left and does not report a lost mode.

## 9. From the pose to the ground: what it does to a pixel

A pixel looks along $\mathbf r = (x, y, -1)$ in body axes. On flat ground at height 0 it sees $\mathbf X = \mathbf p + \lambda\mathbf d$ with $\mathbf d = R\mathbf r$ and $\lambda = -p_z/d_z$.

**Claim.** To first order $\delta\mathbf X = \Pi\,\big(\delta\mathbf p - \lambda R[\mathbf r]_\times\delta\boldsymbol\theta\big)$ with $\Pi = I - \mathbf d\,\mathbf e_z^\top/d_z$.

*Derivation.* $\delta\mathbf X = \delta\mathbf p + \lambda\,\delta\mathbf d + \delta\lambda\,\mathbf d$ and $\delta\mathbf d = R[\delta\boldsymbol\theta]_\times\mathbf r = -R[\mathbf r]_\times\delta\boldsymbol\theta$. The point stays on the ground, $\mathbf e_z^\top\delta\mathbf X = 0$, which fixes $\delta\lambda = -\mathbf e_z^\top(\delta\mathbf p + \lambda\delta\mathbf d)/d_z$. Insert. $\qquad\blacksquare$

- **Centre pixel, level flight at height $h$:** $\delta\mathbf X = \delta\mathbf p_h + h(-\theta_y, \theta_x)$ in the axes of the body. The heading has no effect. **Off centre:** the heading adds its angle times the distance from the nadir point.
- **The tilt is limited by the accelerometer.** In level flight without acceleration the velocity error grows as $\delta\dot{\mathbf v} = g(\theta_y, -\theta_x) - (b_x, b_y)$ in the horizontal plane: a tilt and a bias with $\theta_y = b_x/g$, $\theta_x = -b_y/g$ produce no signal. GNSS cannot separate them, whatever its precision. If the attitude was known much worse than that at the start, the tilt is then known to $u(\theta) \approx u(b_a)/g$, with $u(b_a)$ the prior uncertainty of the bias. Turning the nose separates the two, because the bias turns with the body and the tilt error does not. The short accelerations at the line ends hardly help a multirotor, whose thrust stays on its own $z$ axis; they are what makes the *heading* observable.
- **What it does to $F$.** Both cameras of a rigid pair share the pose error. By Week 3.9 a common displacement $\boldsymbol\delta$ changes the map by $\nabla F\cdot\boldsymbol\delta$ and is not amplified. It matters for comparing the map with a plot, a ground instrument or another flight. A displacement *between* the bands, from unequal trigger times for example, is amplified, and has the tolerance of Week 3.9.

## 10. Worked example

1. *Compounding.* $\sigma_\rho = 0.05$ m, $\sigma_\theta = 1° = 0.01745$ for both poses, lever arm 10 m. Across: $\sqrt{2 \times 0.0025 + 0.0305} = 0.188$ m. Along: $\sqrt{0.005} = 0.071$ m. At 10° the bracket along the lever arm has standard deviation $10 \times 0.0305/\sqrt2 = 0.215$ m, and $\sqrt{0.071^2 + 0.215^2} = 0.227$ m, three times the first-order value.
2. *The tilt limit.* $u(b_a) = 0.05$ m/s² gives $0.05/9.81 = 5.1$ mrad $= 0.29°$. From 30 m: 0.153 m per axis, 0.216 m for both axes together, from a position known to 0.02 m. The simulated flight with a fixed heading states 0.221 m at its end; with the nose turned at every line end, 0.082 m.
3. *In pixels.* With the illustrative camera of Week 3.9 (ground sampling 1.5 cm at 30 m) these are 15 and 5.5 pixels.
4. *The test.* Mean NEES of 15 states over 100 runs: 95 % band $[13.95, 16.09]$. The correctly specified filter ends at 14.9. With the IMU noise stated at a fifth of its value it ends at 145.

## 11. What breaks

| Assumption | If it fails |
|---|---|
| C2, small errors | Variance understated, in the example first in the direction with the smallest stated value; coordinates matter: after 100 steps of dead reckoning with 0.1 rad of accumulated heading error, the 95 % region covers 91 % in the twist and 80 % in world coordinates; with 0.3 rad, 49 % and 22 % |
| Independent poses | Add the cross terms. Relative poses are overstated without them if the errors are positively shared |
| E2, white GNSS noise | Overconfident position; NIS can be too *small*; model the slow error or state it separately |
| E2, known noise | NEES and NIS off, each in its own proportion; attitude suffers more than position when the IMU noise is understated |
| E1, small initial errors | Linearisation at a wrong attitude; initialise better or iterate |
| One mode | The filter states the width of one mode and is on the wrong side about as often as the prior allows (0.40 in the lab) |
| Enough particles | A mode is lost by chance, without evidence against it |

## 12. Common misconceptions

1. *"The covariance of roll, pitch and yaw is the covariance of the attitude."* Only to first order and with the Jacobian of that parametrisation. Near 90° of pitch it does not exist.
2. *"Precise GNSS gives precise maps."* The attitude acts with the flying height as lever arm.
3. *"NIS is at its nominal value, so the filter is consistent."* It is consistent with itself. See section 7.
4. *"The error-state filter is more accurate than an extended filter."* It is an extended filter, with a parametrisation in which the error stays small and the linearisation is mild.
5. *"Independent frames average down the pose error."* Bias and slow GNSS errors are shared by all frames of a flight line.

## 13. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Adjoint | $T\mathrm{Exp}(\boldsymbol\xi)T^{-1} = \mathrm{Exp}(\mathrm{Ad}_T\boldsymbol\xi)$ | exact |
| Compounding | $\Sigma = A\Sigma_1A^\top + \Sigma_2$, $A = \mathrm{Ad}_{\bar T_2^{-1}}$ | C1 with $\Sigma_{12} = 0$, C2 |
| Inverse | $\mathrm{Ad}_{\bar T}\Sigma\,\mathrm{Ad}_{\bar T}^\top$ | exact |
| Update | $K = CS^{-1}$, $P = P^- - KSK^\top$ | joint normality |
| Attitude error | $\mathrm{Exp}(\hat{\boldsymbol\omega}\tau)^\top\delta\boldsymbol\theta - J_r\tau(\delta\mathbf b_g + \mathbf n_g)$ | E1–E3 |
| NEES, NIS | $\chi^2_n$; $\chi^2_m$, independent in time | N1; N3 |
| Ground point | $\Pi(\delta\mathbf p - \lambda R[\mathbf r]_\times\delta\boldsymbol\theta)$ | flat ground, small errors |

- Lie groups, adjoint, Jacobians: Solà, Deray & Atchuthan (arXiv:1812.01537). Uncertainty on SE(3), compounding, batch and recursive estimation with IMU: Barfoot, *State Estimation for Robotics* (2nd ed.), the chapters on matrix Lie groups and pose estimation (left errors).
- Extended, unscented and particle filters, multimodal localisation: Thrun, Burgard & Fox, *Probabilistic Robotics*, the chapters on Gaussian filters, non-parametric filters and localisation.
- Numbers of this week: `tests/test_solutions.py`; the lab's numbers: `tests/test_lab.py`.
