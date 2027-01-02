# Solutions — Week 5.1

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** The error of a product is wanted on the right, in the last body frame. $\boldsymbol\xi_2$ is already there: $T_2 = \bar T_2\mathrm{Exp}(\boldsymbol\xi_2)$ has its error at the far right of $T_1T_2$. $\boldsymbol\xi_1$ sits between the two poses, in the body frame of the first, and has to be carried through $\bar T_2$ to the end. With left errors the roles are exchanged: $\mathrm{Exp}(\boldsymbol\xi_1)\bar T_1\mathrm{Exp}(\boldsymbol\xi_2)\bar T_2 = \mathrm{Exp}(\boldsymbol\xi_1)\mathrm{Exp}(\mathrm{Ad}_{\bar T_1}\boldsymbol\xi_2)\bar T_1\bar T_2$, so $\Sigma = \Sigma_1 + \mathrm{Ad}_{\bar T_1}\Sigma_2\mathrm{Ad}_{\bar T_1}^\top$. The first error is in world coordinates already and the second is transformed. The physics is the same; the matrices are not.

**Section 7.** Any slow error that the state can follow. Examples: residual atmosphere or multipath in the GNSS solution (the position follows it); a wrong coordinate of the base station (constant, invisible to the innovations); a mounting angle between camera and IMU that is not in the state at all (the filter's sensors never see it, the pixels do). What exposes them is a measurement with independent errors of the thing that is wanted: surveyed ground targets in the images, lines flown in opposite directions over the same targets (a mounting error changes sign with the heading), a flight on another day.

---

## P1

(a) $\boldsymbol\theta_1 \times (0, 0, -30) = (-30\,\theta_y,\ 30\,\theta_x,\ 0)$.

(b) $0.02^2 + (30 \times 0.008727)^2 = 0.0004 + 0.0685 = 0.0689$ m², standard deviation 0.263 m. Vertical: 0.02 m.

(c) The component is $\rho_x - 30\,\theta_y$, so the covariance is $-30 \times 0.008727^2 = -0.00228$ m rad. Correlation: $-0.00228/(0.263 \times 0.008727) = -0.997$. The position error of the target *is* the tilt error, seen from 30 m.

(d) 0.02 m: thirteen times too small.

## P2

(a) and (b): notes, sections 3 and 4. The one approximation is the replacement of $\mathrm{Log}\big(\mathrm{Exp}(A\boldsymbol\xi_1)\mathrm{Exp}(\boldsymbol\xi_2)\big)$ by the sum. The passage of $\boldsymbol\xi_1$ through $\bar T_2$ is exact.

(c) Write $\mathbf a = A\boldsymbol\xi_1$, $\mathbf b = \boldsymbol\xi_2$. Each component of $[\mathbf a, \mathbf b]$ is a sum of products $a_ib_j$, with $\mathbb E[a_ib_j] = \mathbb E[a_i]\mathbb E[b_j] = 0$: no shift. Covariance with the first-order error: terms $\mathbb E[a_ka_ib_j] = \mathbb E[a_ka_i]\,\mathbb E[b_j] = 0$, and likewise with $b_k$. The covariance of the total error therefore has no third-order term. At fourth order it gains the covariance of $\tfrac12[\mathbf a, \mathbf b]$ itself and twice the symmetric part of the covariance of the double brackets with $\mathbf a + \mathbf b$.

(d) $T_1^{-1}T_2 = \mathrm{Exp}(-\boldsymbol\xi_1)\,\bar T_{12}\,\mathrm{Exp}(\boldsymbol\xi_2) = \bar T_{12}\,\mathrm{Exp}(-A\boldsymbol\xi_1)\,\mathrm{Exp}(\boldsymbol\xi_2)$ with $A = \mathrm{Ad}_{\bar T_{12}^{-1}}$. To first order the error is $\boldsymbol\xi_2 - A\boldsymbol\xi_1$ and

$$\Sigma = A\Sigma_1A^\top + \Sigma_2 - A\Sigma_{12} - \Sigma_{12}^\top A^\top .$$

With $\bar T_{12} = I$, $A = I$, and $\boldsymbol\xi_1 = \boldsymbol\xi_2$ the product is $\mathrm{Exp}(-\boldsymbol\xi_1)\mathrm{Exp}(\boldsymbol\xi_1) = I$: no error at all, exactly. This is why two rigidly mounted cameras, or two exposures a moment apart, have a relative pose far better than either absolute one, and why a pose file without cross-covariances cannot say so.

## P3

(a) Notes, section 6.

(b) $\mathbf z = \mathbf p_\text{true} + R_\text{true}\mathbf l \approx \mathbf p + \delta\mathbf p + R(I + [\delta\boldsymbol\theta]_\times)\mathbf l$ and $[\delta\boldsymbol\theta]_\times\mathbf l = -[\mathbf l]_\times\delta\boldsymbol\theta$. The Jacobian is $-R[\mathbf l]_\times$.

(c) The new error is $(I - \tfrac12[\widehat{\delta\boldsymbol\theta}]_\times)$ times the old deviation. A perpendicular component $\varepsilon$ gains a component of size $\tfrac12 \times 0.1396\,\varepsilon = 7.0\,\%$ of $\varepsilon$, at right angles to itself and to the axis. To this order the lengths are unchanged: the reset rotates the error coordinates by half the correction. For corrections of tenths of a degree it is negligible.

## P4

(a) Notes, section 7. Mean for true covariance $\Sigma$: $\mathrm{tr}(P^{-1}\Sigma)$, plus $\mathbf b^\top P^{-1}\mathbf b$ if there is a bias.

(b) $25 \times 8.1 = 202.5$ is to be compared with $\chi^2_{150}$. The band for the average is $[118.0, 185.8]/25 = [4.72, 7.43]$. 8.1 lies above it (upper tail probability 0.3 %): the stated covariance is too small, by a factor of about $8.1/6 = 1.35$ in variance on average over the directions.

(c) The errors at successive epochs are strongly correlated, since the state carries its error along. Three hundred epochs are not 300 independent values, the average scatters far more than $\chi^2_{1800}/300$ allows, and a good filter would be rejected. Innovations of a correct linear-Gaussian filter are independent in time, so their average along one run has the stated distribution.

(d) $1.9 + 0.1 = 2$, the nominal value. The first component is overconfident, the second far too cautious, and the average does not notice. Passing is necessary, not sufficient; test the components and the blocks too, and the distribution of the values, not only their mean.

(e) Every covariance in the recursion scales together, so the gain $K = P^-H^\top S^{-1}$ is unchanged and the estimates are identical to those of the correct filter. NEES and NIS are four times their nominal means. The point estimates are as good as they can be and the stated uncertainties are half of what they should be.

## P5

(a) $\mathbf r = (0, 0, -1)$, $\lambda = h$, $\mathbf d = (0, 0, -1)$ with axes along the body. $-h[\mathbf r]_\times\delta\boldsymbol\theta = h\,\delta\boldsymbol\theta \times \mathbf r = h(-\theta_y, \theta_x, 0)$. With $\Pi$ removing the vertical component: $\delta\mathbf X = \delta\mathbf p_h + h(-\theta_y, \theta_x)$.

(b) With $\hat{\mathbf a} = (0, 0, g)$: $-[\hat{\mathbf a}]_\times\delta\boldsymbol\theta - \delta\mathbf b_a$ has the $x$ component $g\theta_y - b_x$ and the $y$ component $-g\theta_x - b_y$. For $\theta_y = b_x/g$ the $x$ component is zero at all times as long as attitude and bias stay constant in the same frame. Velocity and position then carry no trace of either, and no number of GNSS fixes helps.

(c) $0.05/9.81 = 5.10$ mrad; times 30 m is 0.153 m per axis and 0.216 m for both axes together, about eight times the GNSS error on the same basis (0.02 m per axis).

(d) Flight: turn the nose at the line ends (the bias turns with the body, the tilt error does not); make a half turn on the spot before the survey starts; fly lower. Processing: smooth after the flight, so that the separation achieved at the turns also benefits the lines before them; or use ground control.

## P6

(a) $\sqrt3 \times 5° = 8.66°$: $30\tan 38.66° = 24.00$, $30\tan 21.34° = 11.72$. Mean $\tfrac23 \times 17.32 + \tfrac16(24.00 + 11.72) = 17.50$ m. The tangent gives 17.32; the second-order term is $30 \times 0.577 \times 1.333 \times 0.00762 = 0.176$ m, giving 17.50.

(b) Odds $\exp\big[-(8 - 2)^2/200 + (8 + 2)^2/200\big] = e^{0.32} = 1.38$; probability 0.58.

(c) Mean $8 \times (2 \times 0.579 - 1) = 1.27$ m, standard deviation $16\sqrt{0.579 \times 0.421} = 7.90$ m. The mean is a place where the UAV is certainly not, and the interval mean ± 1.96 sd contains mostly positions that are excluded. Report two positions with their probabilities.

---

## C1

Slow part: variance $0.9 \times 0.0004 = 3.6 \times 10^{-4}$ m²; its time average over $T = \tau$ has the fraction $2[1 - (1 - e^{-1})] = 2e^{-1} = 0.736$ of it. White part: $0.1 \times 0.0004/300$, negligible. Total $2.65 \times 10^{-4}$ m², or 0.0163 m. For independent fixes: $0.02/\sqrt{300} = 0.0012$ m, fourteen times too small. A minute of averaging gained 19 %. This is the pattern noise of Week 1.5 in time instead of space, and it is the fourth case of the lab.

## C2

$5 \times 0.005 = 0.025$ m, or 1.67 pixels. The relative change of the reflected light is $1.67 \times 5\,\% = 8.3\,\%$, and $\delta F = 101.86 \times 0.083 = 8.5$: almost six times $F$ itself. The tolerance of 0.147 % allows 0.029 pixel, 0.44 mm on the ground, and at 5 m/s a delay of 0.09 ms. Feature matching measures the relative displacement directly, whatever caused it, so the delay no longer has to be known; what remains is the uncertainty of the matching (Week 3.9) and the part of the displacement that varies within the frame (relief, rotation during the delay). The gain 101.86 holds for reflectance 0.40 and band depth 0.40.

## C3

The difference for $P' = P/c$ is $\tfrac{15}{2}(c - 1 - \ln c)$. For $c = 4$: $7.5 \times (3 - 1.386) = 12.1$ nats. For $c = 1/4$: $7.5 \times (-0.75 + 1.386) = 4.8$ nats. Overconfidence by a factor costs more than caution by the same factor, as for every scale error under the log score (Week 1.11). Coverage: the stated standard deviation is half the true one, $2\Phi(0.98) - 1 = 67\,\%$, the number of Week 1.9 for a noise assumed at half its value.
