# Problems — Week 5.2

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=5.2`.

**Core: P1 and P2, 1 h.** This is what the time budget covers. P2 is the closed-book derivation. Everything else is optional: P3 to P6 take about 15 minutes each, the cumulative section 20 minutes.

Illustrative camera throughout: $f = 2000$ pixels, $\sigma = 0.3$ pixel, flying height 30 m. Poses are camera to world, $Z$ is up.

---

## Section A — this week

### P1. One camera, two ground points (completion)

A camera height $a$ is measured by GNSS with standard uncertainty 3 cm. The vertical distances $a - q_1$ and $a - q_2$ to two ground points are each measured with 2 cm. All errors are independent. Units: cm.

(a) Complete the precision matrix in the order $(a, q_1, q_2)$: diagonal $\big(\tfrac19 + \underline{\quad},\ \underline{\quad},\ \underline{\quad}\big)$, off-diagonal $\Lambda_{aq_1} = \underline{\quad}$, $\Lambda_{q_1q_2} = \underline{\quad}$. Which factor is missing between $q_1$ and $q_2$?
(b) Complete: eliminating both points leaves $S_a = \underline{\quad} - 2 \times \underline{\quad} = \underline{\quad}$, so $u(a) = \underline{\quad}$.
(c) Complete: with the camera held fixed $u(q_1) = \underline{\quad}$; the marginal value is $u(q_1) = \sqrt{\underline{\quad} + \underline{\quad}} = \underline{\quad}$.
(d) Give the correlation of $q_1$ and $q_2$ and the standard uncertainty of $q_1 - q_2$, correct and under independence.

### P2. The marginal covariance (goal and hint)

Let $\boldsymbol\delta = (\delta\mathbf a, \delta\mathbf q)$ have density $\propto \exp(-\tfrac12\boldsymbol\delta^\top\Lambda\boldsymbol\delta)$ with $\Lambda = \begin{pmatrix} U & W \\ W^\top & V \end{pmatrix}$ positive definite.

(a) Integrate out $\delta\mathbf q$ and show that $\delta\mathbf a \sim \mathcal N(0, S^{-1})$, $S = U - WV^{-1}W^\top$.
(b) Show that fixing $\delta\mathbf q$ gives the covariance $U^{-1}$ instead, and that it is never larger than $S^{-1}$.
(c) Derive $\Sigma_q = V^{-1} + V^{-1}W^\top S^{-1}WV^{-1}$ without inverting a block matrix.
(d) In a bundle adjustment, why is $V^{-1}$ cheap, and which entries of $S$ are non-zero?

*Hint.* Complete the square in $\delta\mathbf q$. For (c), read the square as a statement about $\delta\mathbf q$ given $\delta\mathbf a$.

### P3. A datum for three benchmarks (bare)

Heights $h_1, h_2, h_3$ are connected by two levelled differences, $h_2 - h_1$ and $h_3 - h_2$, each with standard uncertainty 1 mm.

(a) Write $\Lambda$ and its null vector.
(b) Give the covariance matrix when $h_1$ is held, and the three standard deviations.
(c) Transform it to the datum $h_1 + h_2 + h_3 = \text{const}$ and give the three standard deviations and the trace.
(d) Compute $u(h_3 - h_1)$ in both datums.

### P4. Base and height (bare)

(a) Derive $u(Z)$ for a point seen by $n$ vertical cameras with known poses at horizontal offsets $\mathbf B_i$.
(b) Evaluate it at $Z = 30$ m for two images with a base of 4.5 m, and for five images in a row with that base.
(c) The flying height is doubled and the overlap kept. What happens to the base and to $u(Z)$?
(d) Name the contribution to the height uncertainty of a real block that this formula omits.

### P5. An eighth freedom (bare)

All cameras look exactly down, have the same flying height $H$ and measured, exact positions. The focal length is estimated in the adjustment.

(a) Show that the image points do not determine $f$ and the ground heights, and give the null direction. Does relief of the ground help?
(b) The focal length used is 0.1 % too long and held fixed. By how much are the ground heights wrong, and in which direction?
(c) Name three changes of the flight or of the observations that remove the freedom.

### P6. Camera positions as a datum (bare)

A rigid block has 28 cameras at the nominal positions of 4 strips, 12 m apart, with 7 images each, 4.5 m apart. Positions are measured independently with 20 mm in each horizontal component and 30 mm in the vertical.

(a) Derive and evaluate the uncertainty of the vertical shift and of the scale.
(b) What do they contribute together to the height of a point 30 m below the centre of the block?
(c) All positions share a vertical error of 50 mm. What does the block do, and what happens to $\chi^2$? How would you put this into the budget?

---

## Section C — cumulative (unlabelled)

### C1.

An adjustment reports $\chi^2 = 3785$ on 3401 degrees of freedom, with image noise stated as 0.30 pixel. Is the excess significant if the stated noise is trusted? What would a user conclude who does not trust it, and which explanation would both miss?

### C2.

Ninety-five check points have height errors with a standard deviation of 15.5 mm each and a common correlation of 0.77. What is the standard deviation of their mean, and how far can more check points reduce it?

### C3.

The two bands of a camera pair with a base of 0.10 m are registered through a surface model at a range of 30 m. The tolerance for the registration is 0.029 pixel. Which height error does it allow, and is a common height error of the block and its cameras of 50 mm acceptable?
