# Solutions — Week 5.2

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** Deleting from $\Lambda$ is conditioning: the programmer has assumed that the old poses are exactly where they were last estimated. The remaining covariance is too small, the filter trusts its own map too much, and later measurements are given too little weight. Deleting from $\Sigma$ is marginalising: the old poses are averaged out, and their uncertainty stays in what is kept. In terms of the precision matrix the correct operation is the Schur complement. It adds $-W V^{-1}W^\top$ to the block that is kept, and this joins all neighbours of the removed pose to each other. Every point seen from the old pose becomes coupled to every other such point, and after a few removals the matrix is dense. The sparsity of the full problem came from keeping the variables that explain the correlations.

**Section 5.** Neither is wrong. The images determine the block only up to a similarity, and each program has chosen a datum: one refers the height to a held image, the other to the point cloud as a whole. The two numbers answer different questions. They must agree on every quantity that does not change under shift, rotation and scale: the variance of the ratio of two distances, of an angle, and the residuals with their $\chi^2$. If they disagree there, one of them has a different noise model, a different weighting or a mistake. Neither number says how well the height is known in the world.

---

## P1

(a) Diagonal $\tfrac19 + \tfrac14 + \tfrac14 = 0.6111$, $\tfrac14$, $\tfrac14$; $\Lambda_{aq_1} = \Lambda_{aq_2} = -\tfrac14$; $\Lambda_{q_1q_2} = 0$. No observation joins the two points directly: given the camera they are independent.

(b) $S_a = 0.6111 - 2 \times \dfrac{(1/4)^2}{1/4} = 0.6111 - 2 \times 0.25 = \tfrac19$, so $u(a) = 3$ cm. Two distances to two unknown points contain no information about the camera: each pays for its own unknown.

(c) With the camera held: $u(q_1) = (1/4)^{-1/2} = 2$ cm. Marginal: $\sqrt{9 + 4} = 3.61$ cm. From the formula, $V^{-1} + V^{-1}W^\top\Sigma_aWV^{-1} = 4 + 4 \times \tfrac14 \times 9 \times \tfrac14 \times 4 = 13$.

(d) $\mathrm{Cov}(q_1, q_2) = 9$, the variance of the common camera, so the correlation is $9/13 = 0.69$. Difference: $\sqrt{13 + 13 - 2 \times 9} = \sqrt8 = 2.83$ cm. Under independence $\sqrt{26} = 5.10$ cm. Treating the camera as known gives $\sqrt{4 + 4} = 2.83$ for the difference, which is right here because the camera error cancels exactly, and 2 instead of 3.61 for a single height, which is wrong. In a real block the cancellation is only partial.

## P2

(a) Expand and complete the square, using that $V$ is symmetric and invertible (a diagonal block of a positive definite matrix):

$$\boldsymbol\delta^\top\Lambda\boldsymbol\delta = \delta\mathbf a^\top U\delta\mathbf a + 2\,\delta\mathbf a^\top W\delta\mathbf q + \delta\mathbf q^\top V\delta\mathbf q = (\delta\mathbf q + V^{-1}W^\top\delta\mathbf a)^\top V(\delta\mathbf q + V^{-1}W^\top\delta\mathbf a) + \delta\mathbf a^\top(U - WV^{-1}W^\top)\delta\mathbf a .$$

Integrate $e^{-\frac12(\cdot)}$ over $\delta\mathbf q$. Substituting $\boldsymbol\eta = \delta\mathbf q + V^{-1}W^\top\delta\mathbf a$ (Jacobian 1) turns the first factor into $\int e^{-\frac12\boldsymbol\eta^\top V\boldsymbol\eta}d\boldsymbol\eta$, a number without $\delta\mathbf a$. So $p(\delta\mathbf a) \propto e^{-\frac12\delta\mathbf a^\top S\,\delta\mathbf a}$. $S$ is positive definite, because $\delta\mathbf a^\top S\,\delta\mathbf a$ is the value of $\boldsymbol\delta^\top\Lambda\boldsymbol\delta$ at $\boldsymbol\eta = 0$. Hence $\delta\mathbf a \sim \mathcal N(0, S^{-1})$.

(b) With $\delta\mathbf q$ fixed the exponent is $-\tfrac12\delta\mathbf a^\top U\delta\mathbf a$ plus terms linear in $\delta\mathbf a$: covariance $U^{-1}$, and a mean that depends on the fixed value. For any $\mathbf v$, $\mathbf v^\top(U - S)\mathbf v = (W^\top\mathbf v)^\top V^{-1}(W^\top\mathbf v) \ge 0$, so $U \succeq S \succ 0$ and $U^{-1} \preceq S^{-1}$. (Inversion reverses the order: with $M = S^{-1/2}US^{-1/2} \succeq I$, all eigenvalues of $M^{-1}$ are at most 1, and $U^{-1} = S^{-1/2}M^{-1}S^{-1/2} \preceq S^{-1}$.)

(c) In the exponent $\boldsymbol\eta$ and $\delta\mathbf a$ separate, so they are independent, $\boldsymbol\eta \sim \mathcal N(0, V^{-1})$, and $\delta\mathbf q = \boldsymbol\eta - V^{-1}W^\top\delta\mathbf a$. The covariance of a sum of independent vectors gives $\Sigma_q = V^{-1} + V^{-1}W^\top S^{-1}WV^{-1}$.

(d) An image point involves one ground point, so no factor joins two of them and $V$ is block-diagonal with $3 \times 3$ blocks. $S_{ij} = U_{ij} - \sum_pW_{ip}V_p^{-1}W_{jp}^\top$: for two cameras $i \ne j$ the entry can be non-zero only if at least one point $p$ is seen by both.

## P3

(a) $\Lambda = \begin{pmatrix} 1 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 1 \end{pmatrix}$ mm$^{-2}$, null vector $(1, 1, 1)^\top$: a common shift.

(b) $\Sigma = \begin{pmatrix} 0 & 0 & 0 \\ 0 & 1 & 1 \\ 0 & 1 & 2 \end{pmatrix}$ mm²; standard deviations 0, 1, 1.41 mm; trace 3.

(c) $P = I - \tfrac13\mathbf 1\mathbf 1^\top$. The errors become $-(2e_1 + e_2)/3$, $(e_1 - e_2)/3$ and $(e_1 + 2e_2)/3$, with variances $5/9$, $2/9$, $5/9$: 0.745, 0.471, 0.745 mm. The trace is $12/9 = 1.33$, the smallest among the minimal datums. Nothing was measured in between.

(d) $2$ mm² in both: 1.41 mm. The gradient $(-1, 0, 1)$ is orthogonal to $(1, 1, 1)$, so the difference is estimable.

## P4

(a) $x_i = f(X - B_i)/Z$ gives $\delta x_i = \big[\tfrac fZ\delta X - \tfrac{fX}{Z^2}\delta Z\big] + \tfrac{f}{Z^2}\delta Z\,B_i$: a line in $B_i$ with an unknown intercept, because $\delta X$ is unknown. Its slope has variance $\sigma^2/\sum(B_i - \bar B)^2$. The $y$ coordinates have their own intercept and the same slope, so the information adds: $\sum|\mathbf B_i - \bar{\mathbf B}|^2$. With $\delta Z = Z^2\,(\text{slope})/f$, $\ u(Z) = \dfrac{\sigma}{f}\dfrac{Z^2}{\sqrt{\sum|\mathbf B_i - \bar{\mathbf B}|^2}}$.

(b) Two images: $\sqrt2 \times 1.5 \times 10^{-4} \times 900/4.5 = 42.4$ mm. Five images: $\sum = 10 \times 4.5^2 = 202.5$ m², $1.5 \times 10^{-4} \times 900/14.23 = 9.5$ mm. The three images in between add little; the outer two alone, with a base of 18 m, give 10.6 mm.

(c) The footprint doubles, and at the same overlap so does the base. $Z^2/B$ doubles: $u(Z)$ doubles.

(d) The uncertainty of the camera poses. It enters through $V^{-1}W^\top\Sigma_aWV^{-1}$ and is shared by neighbouring points.

## P5

(a) $x = f\,(X - C_X)/(H - Z_g)$, and the same for $y$. The image coordinates depend on $f$ and $D = H - Z_g$ only through $f/D$, **at every point**. Replace $f$ by $\lambda f$ and every $D$ by $\lambda D$: nothing changes. Null direction: $\delta f = f$, $\delta Z_g = -(H - Z_g)$ for each point, $\delta X = \delta Y = 0$, no change of the cameras. Relief does not help, because the factor applies to each depth separately. The positions of the cameras do not help either: they fix the scale of the horizontal plane and the height of the cameras, not the depth below them.

(b) The depth becomes 0.1 % too large: $30 \text{ m} \times 0.001 = 30$ mm, and the ground comes out 30 mm **too low**. In the lab the same noise with and without this error gives mean height errors of $-44.7$ and $-16.1$ mm, a difference of $-28.6$ mm.

(c) Any three of: flights at clearly different heights (then $C_Z$ differs and is measured); tilted or oblique images; a control point on the ground; a calibration of $f$ entered as an observation; a measured distance to the ground. The lab's 2° of random tilt and 0.3 m of height variation leave $f$ uncertain by 2.9 pixels, which is 0.14 %.

## P6

(a) The residual model $\mathbf t + \boldsymbol\varphi \times \mathbf c_i + \lambda\mathbf c_i$ with $\sum\mathbf c_i = 0$ has orthogonal columns for shift and for scale (section 6 of the notes), so $u(t_Z) = 30/\sqrt{28} = 5.7$ mm. $\sum|\mathbf c_i|^2 = 28\big[12^2\,\tfrac{16 - 1}{12} + 4.5^2\,\tfrac{49 - 1}{12}\big] = 28\,(180 + 81) = 7308$ m², and $u(\lambda) = 0.020/85.5 = 2.3 \times 10^{-4}$.

(b) $30 \text{ m} \times 2.34 \times 10^{-4} = 7.0$ mm; together $\sqrt{5.7^2 + 7.0^2} = 9.0$ mm. The rotations do not enter at a point below the centre: $(\boldsymbol\varphi \times \mathbf X)_Z = \varphi_XY - \varphi_YX = 0$ there.

(c) The block moves up by 50 mm, every residual stays as it was, and $\chi^2$ does not change. In the budget it is an effect common to all images: add one unknown $\mathbf b$ to all positions with its own standard uncertainty $u_b$, or add $u_b^2$ to the height variance and to every covariance between heights. Repeating the flight with the same base station does not reduce it.

---

## C1

$\chi^2/\text{dof} = 1.113$; its standard deviation is $\sqrt{2/3401} = 0.0242$, so the excess is 4.7 standard deviations: significant if the noise of 0.30 pixel is trusted. A user who does not trust it estimates the noise as $0.30\sqrt{1.113} = 0.32$ pixel, rescales the covariance by 1.113 and is satisfied. Both may miss that the model is wrong: these are the numbers of the lab's run with an unmodelled lens distortion, whose mean height error is $-43$ mm. A map of the residuals over the image, averaged over all images, would show it.

## C2

$15.5\sqrt{0.77 + 0.23/95} = 13.6$ mm. As $n \to \infty$ it tends to $15.5\sqrt{0.77} = 13.6$ mm: the limit is already reached. This is the floor of Week 2.2. Check points measure the common error of one flight; they do not average it out. (Equal standard deviations and equal correlations are a simplification of the lab's matrix, which gives the same 13.6 mm.)

## C3

$\delta_x \approx fb\,h/Z_0^2 = 2000 \times 0.10/900 = 0.222$ pixel per metre, so 0.029 pixel allows 0.13 m. What counts is the height of the surface relative to the cameras. A common shift of 50 mm of block and cameras does not change any displacement and is acceptable without limit for this purpose; it matters only for the absolute position of the map. An error of the focal length is different: it changes the distance from camera to surface. So does a wrong surface between tie points, and with 0.3 m of canopy relief that is the larger problem.
