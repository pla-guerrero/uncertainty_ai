# Week 5.2 — Factor graphs, SLAM and the covariance of a bundle adjustment

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $\boldsymbol\theta = (\mathbf a, \mathbf q)$ all unknowns, $\mathbf a$ camera parameters, $\mathbf q$ ground points; $\mathbf h$ the observation model, $J$ its Jacobian; $\Sigma_z$ covariance of the observations; $\Lambda$ precision (information) matrix with blocks $U, W, V$; $S$ a Schur complement; $G$ basis of the gauge directions (here a matrix, not the gain of Week 1.7); $\mathbf X$ a point and $\mathbf C$ a projection centre in the world frame; $f$ focal length in pixels; $\sigma$ noise of an image coordinate; $Z$ range below the camera; $\mathbf B_i$ horizontal offset of camera $i$.

**Conventions.** World frame: $X$ east, $Y$ north, $Z$ up. Camera frame: $x$ right in the image, $y$ down, $z$ along the view. A pose is $(R, \mathbf C)$ with $\mathbf X_W = R\,\mathbf X_C + \mathbf C$: **camera to world**. Perturbation: $R \leftarrow R\exp([\boldsymbol\omega]_\times)$, $\boldsymbol\omega$ in the camera frame; $\mathbf C \leftarrow \mathbf C + \delta\mathbf C$ in the world frame. Libraries differ in all of these choices, and a covariance is meaningless without them.

**Illustrative values, assumed and not properties of an instrument:** $f = 2000$ pixels, image $2000 \times 1500$, $\sigma = 0.3$ pixel, flying height 30 m; camera positions good to 20 mm horizontally and 30 mm vertically, control points to 10 and 15 mm. Numbers marked "lab" come from a simulated block of 28 images and 286 points.

## 1. The problem

Week 3.9 stated the covariance of a bundle adjustment without deriving it, and worked with two cameras. An orthomosaic made from overlapping frames rests on such an adjustment, and a mean residual is often all that is quoted about it. This week derives the covariance of a block, explains why it does not exist until a reference is chosen, and separates what images can determine from what only GNSS or ground control can.

## 2. Factor graphs

With independent observations the posterior is a product in which each term touches few unknowns:

$$p(\boldsymbol\theta \mid \mathbf z) \propto \prod_k \phi_k(\boldsymbol\theta_k), \qquad \phi_k = \exp\big(-\tfrac12\lVert\mathbf z_k - \mathbf h_k(\boldsymbol\theta_k)\rVert^2_{\Sigma_k}\big), \qquad \lVert\mathbf r\rVert^2_\Sigma = \mathbf r^\top\Sigma^{-1}\mathbf r .$$

A **factor graph** draws the unknowns as nodes and each $\phi_k$ as a node joined to its arguments. An image point joins one camera and one ground point; a GNSS position touches one camera; a control point touches one ground point; odometry joins consecutive poses. Bundle adjustment and SLAM (simultaneous localisation and mapping) are the same inference problem on such graphs. They differ in the sensors and in whether the answer is needed during the flight.

## 3. Result 1: the Gauss–Newton step is a Gaussian posterior

**Assumptions.** **N1** $\mathbf z = \mathbf h(\boldsymbol\theta) + \boldsymbol\varepsilon$, $\boldsymbol\varepsilon \sim \mathcal N(0, \Sigma_z)$, $\Sigma_z$ known; prior information is included as further observations. **N2** $\mathbf h$ is differentiable, and $\Lambda = J^\top\Sigma_z^{-1}J$ is invertible.

**Claim.** Replace $\mathbf h$ by its linearisation at the current $\boldsymbol\theta_i$. The posterior of the increment $\boldsymbol\delta = \boldsymbol\theta - \boldsymbol\theta_i$ is then exactly $\mathcal N(\hat{\boldsymbol\delta}, \Lambda^{-1})$ with

$$\Lambda\,\hat{\boldsymbol\delta} = J^\top\Sigma_z^{-1}\big(\mathbf z - \mathbf h(\boldsymbol\theta_i)\big) .$$

$\hat{\boldsymbol\delta}$ is the Gauss–Newton step. At convergence $\hat{\boldsymbol\delta} = 0$, and $\mathcal N(\hat{\boldsymbol\theta}, \Lambda^{-1})$ is the Laplace approximation with the Gauss–Newton matrix in place of the Hessian. Block $(i, j)$ of $\Lambda$ is zero unless some factor contains both unknowns.

*Derivation.* With $\mathbf r = \mathbf z - \mathbf h(\boldsymbol\theta_i)$ the negative log posterior is $\tfrac12(\mathbf r - J\boldsymbol\delta)^\top\Sigma_z^{-1}(\mathbf r - J\boldsymbol\delta)$ plus a constant: the regression of Week 1.9. Its quadratic term is $\tfrac12\boldsymbol\delta^\top\Lambda\boldsymbol\delta$ and its linear term $-\boldsymbol\delta^\top J^\top\Sigma_z^{-1}\mathbf r$; matching with a normal density gives mean and covariance. The Hessian of the non-linear problem is $\Lambda - \sum_k(\Sigma_z^{-1}\mathbf r)_k\nabla^2h_k$ (Week 1.14), and the second term is what Gauss–Newton drops. For the sparsity, $\Lambda_{ij} = \sum_kJ_{ki}^\top\Sigma_k^{-1}J_{kj}$, and $J_{ki} = 0$ when factor $k$ does not contain $i$. $\qquad\blacksquare$

**What it means.**

- The covariance is a by-product of the last iteration. It is good when $\mathbf h$ is nearly linear across the posterior's width and the residuals are small: in the lab 300 repeated non-linear adjustments scatter as stated to within 1 %.
- Rotations are not vectors. $\boldsymbol\delta$ contains the small rotation $\boldsymbol\omega$, and the covariance belongs to this perturbation in this frame.
- $\Lambda$ is sparse and its inverse is in general dense. Conditional independence is visible in $\Lambda$, correlation in $\Sigma$.

## 4. Result 2: marginal covariance by the Schur complement

**Assumptions.** **M1** $\boldsymbol\theta = (\mathbf a, \mathbf q)$ has the density $\propto \exp(-\tfrac12\boldsymbol\delta^\top\Lambda\boldsymbol\delta)$ with $\boldsymbol\delta = (\delta\mathbf a, \delta\mathbf q)$ and $\Lambda = \begin{pmatrix} U & W \\ W^\top & V \end{pmatrix}$ positive definite.

**Claim.** (a) **Marginal**: $\delta\mathbf a \sim \mathcal N(0, S^{-1})$ with $S = U - WV^{-1}W^\top$, and $S^{-1}$ is the $\mathbf a$-block of $\Lambda^{-1}$.
(b) **Conditional**: $\delta\mathbf a \mid \delta\mathbf q$ has covariance $U^{-1}$, and $S^{-1} - U^{-1}$ is positive semi-definite, zero if and only if $W = 0$.
(c) $\ \Sigma_q = V^{-1} + V^{-1}W^\top\,\Sigma_a\,W\,V^{-1}$ and $\Sigma_{aq} = -\Sigma_aWV^{-1}$, with $\Sigma_a = S^{-1}$.

*Derivation.* (a) Complete the square in $\delta\mathbf q$, with $\mathbf m = -V^{-1}W^\top\delta\mathbf a$:

$$\boldsymbol\delta^\top\Lambda\boldsymbol\delta = (\delta\mathbf q - \mathbf m)^\top V(\delta\mathbf q - \mathbf m) + \delta\mathbf a^\top\big(U - WV^{-1}W^\top\big)\delta\mathbf a .$$

(Expanding the first term gives $\delta\mathbf q^\top V\delta\mathbf q + 2\delta\mathbf a^\top W\delta\mathbf q + \delta\mathbf a^\top WV^{-1}W^\top\delta\mathbf a$; the last part is what the second term takes back.) Integrate over $\delta\mathbf q$: the first factor is a normal density in $\delta\mathbf q$ whose integral, $(2\pi)^{n_q/2}|V|^{-1/2}$, does not depend on $\delta\mathbf a$, because the shift $\mathbf m$ does not change an integral over the whole space and $V$ is constant. What remains is $\exp(-\tfrac12\delta\mathbf a^\top S\,\delta\mathbf a)$. A positive definite $\Lambda$ makes $S$ positive definite: insert $\delta\mathbf q = \mathbf m$ above. The covariance of a marginal is the corresponding block of the joint covariance, hence $S^{-1} = (\Lambda^{-1})_{aa}$.

(b) With $\delta\mathbf q$ fixed, the terms quadratic in $\delta\mathbf a$ are $\delta\mathbf a^\top U\delta\mathbf a$, so the covariance is $U^{-1}$. $U - S = WV^{-1}W^\top \succeq 0$, and inversion reverses the order of positive definite matrices: $S^{-1} \succeq U^{-1}$. Equality needs $WV^{-1}W^\top = 0$, that is $W = 0$.

(c) From the square, $\delta\mathbf q = -V^{-1}W^\top\delta\mathbf a + \boldsymbol\eta$ with $\boldsymbol\eta \sim \mathcal N(0, V^{-1})$ independent of $\delta\mathbf a$. Take the covariance of $\delta\mathbf q$, and of $\delta\mathbf a$ with $\delta\mathbf q$. $\qquad\blacksquare$

**What it means.**

- **Fixing is not marginalising.** Deleting the rows and columns of a variable from $\Lambda$ gives the conditional: the variable is declared exactly known. Deleting them from $\Sigma$ gives the marginal: the variable is unknown and averaged out. "Triangulate with the estimated poses" does the first. In the lab it understates the horizontal standard deviation of the points by a factor of about 3 and that of the height by 1.6, and its 95 % interval for the height covers 79 %.
- **The camera term is shared.** For two points $\Sigma_{pq} = V_p^{-1}W_p^\top\Sigma_aW_qV_q^{-1}$. Heights less than 3 m apart have a correlation of 0.71 in the lab, and their difference has a standard deviation of 6.1 mm against 11.0 mm under independence. Over more than 25 m the correlation is 0.38.
- **Cost.** No observation joins two ground points, so $V$ is block-diagonal and $V^{-1}$ is one $3 \times 3$ inverse per point. The lab solves for 168 camera unknowns instead of 1026. The price is **fill-in**: $S$ couples every pair of cameras that share a point. Gaussian elimination of any variable does the same: it joins all its neighbours in the graph.
- A marginal covariance needs selected blocks of the inverse, which a sparse factorisation provides without forming all of $\Lambda^{-1}$.

> **Why?** An onboard filter with limited memory must drop old poses. One programmer deletes their rows and columns from $\Lambda$, another from $\Sigma$. What has each of them assumed, and what does the correct version do to the sparsity of $\Lambda$?

## 5. Result 3: seven gauge freedoms, and what a datum does

A **free block** has image points only. Its intrinsic parameters are known or estimated, and nothing ties it to the world.

**Claim (null space).** A similarity $\mathbf X \mapsto \lambda Q\mathbf X + \mathbf t$, applied to all points and projection centres, with $R \mapsto QR$, leaves every image point unchanged. Hence $JG = 0$ and $\Lambda G = 0$ for the seven columns of $G$, with $\mathbf e_k$ the unit vectors:

| | $\boldsymbol\omega_i$ | $\delta\mathbf C_i$ | $\delta\mathbf X_p$ |
|---|---|---|---|
| shift $k$ (3) | $0$ | $\mathbf e_k$ | $\mathbf e_k$ |
| rotation $k$ (3) | $R_i^\top\mathbf e_k$ | $\mathbf e_k \times \mathbf C_i$ | $\mathbf e_k \times \mathbf X_p$ |
| scale (1) | $0$ | $\mathbf C_i$ | $\mathbf X_p$ |

*Derivation.* Camera coordinates become $(QR)^\top\big(\lambda Q\mathbf X + \mathbf t - \lambda Q\mathbf C - \mathbf t\big) = \lambda R^\top(\mathbf X - \mathbf C)$. The image coordinates are ratios of these, so $\lambda$ cancels: $\mathbf h$ is constant along the seven-parameter family, and its derivative along each parameter is zero. For a small world rotation $\boldsymbol\varphi$, $\exp([\boldsymbol\varphi]_\times)R = R\exp([R^\top\boldsymbol\varphi]_\times)$ gives the entry for $\boldsymbol\omega$. $\qquad\blacksquare$

$\Lambda$ is singular, and a free block has no covariance. That the null space has no *further* dimensions needs enough well-spread rays; the lab finds exactly seven vanishing eigenvalues. Problem P5 shows an eighth.

A **minimal datum** is a set of seven linear conditions $B^\top\boldsymbol\delta = 0$ with $B^\top G$ invertible. It selects one solution from each family $\boldsymbol\delta + G\boldsymbol\lambda$ and does not change the fit.

**Claim (change of datum).** If $\Sigma$ is the covariance in any minimal datum, the covariance in the datum $B$ is $\Sigma_B = P\,\Sigma\,P^\top$ with $P = I - G(B^\top G)^{-1}B^\top$. For a quantity with gradient $\mathbf c$, the variance $\mathbf c^\top\Sigma_B\,\mathbf c$ is the same in all minimal datums if $\mathbf c^\top G = 0$.

*Derivation.* Two solutions with the same residuals differ by a gauge motion, $\boldsymbol\delta_B = \boldsymbol\delta + G\boldsymbol\lambda$. The condition $B^\top\boldsymbol\delta_B = 0$ gives $\boldsymbol\lambda = -(B^\top G)^{-1}B^\top\boldsymbol\delta$, that is $\boldsymbol\delta_B = P\boldsymbol\delta$. If $\mathbf c^\top G = 0$ then $\mathbf c^\top P = \mathbf c^\top$. $\qquad\blacksquare$

**What each choice does to the reported covariance** (same images, lab):

| Datum | What is declared exact | Median sd of heights | Ratio of two distances |
|---|---|---|---|
| Image 0 held, and one coordinate of image 6 | pose of one corner image, one base component | 28 mm | $1.24 \times 10^{-4}$ |
| Image 10 held, and one coordinate of image 13 | the same inside the block | 36 mm | $1.24 \times 10^{-4}$ |
| Inner constraints on the points, $B = G$ with zero camera rows | position, orientation and scale of the point cloud as a whole | 6.5 mm | $1.24 \times 10^{-4}$ |

- **In both camera datums one base carries the scale.** The images know the relative position of two projection centres to about $10^{-3}$ of the base, and over the 30 m from cameras to ground this is about 30 mm. The tilt from the attitude of the held image adds 14 mm in the corner and 4 mm in the middle. The middle image is the worse choice here because its base is half as long.
- **Inner constraints** give the smallest mean variance of the points among minimal datums: for every realisation $P$ leaves the residual of a least-squares fit of $G$ to the point displacements. The value is a statement about the shape of the block, not about the world.
- **Estimable quantities** ($\mathbf c^\top G = 0$): ratios of distances, angles, height above a local plane divided by a local distance, residuals. A height, a coordinate and a length in metres are not among them.
- **More than seven conditions are not a datum but data.** Holding five control points fixed (15 conditions) deforms the block if they are wrong and reports their error as zero. Enter them as observations with their uncertainty.

> **Why?** Two programs adjust the same images without control. One reports 28 mm for the height of a point, the other 6.5 mm. Is one of them wrong? Name a number that both must agree on.

## 6. Ground control against direct georeferencing

**Direct georeferencing** takes the datum from measured camera positions; **ground control** takes it from surveyed points. Both are factors; the question is what each leaves weakly determined.

**Claim (rigid block).** Let the shape of a block be exact, and let $n$ camera positions be measured with independent noise, $s_h$ in each horizontal and $s_v$ in the vertical component. For cameras at one height with centred horizontal positions $\mathbf c_i$, the best shift and scale have

$$u(t_Z) = \frac{s_v}{\sqrt n}, \qquad u(\lambda) = \frac{s_h}{\sqrt{\sum_i|\mathbf c_i|^2}} .$$

*Derivation.* To first order the position residuals are $\mathbf t + \boldsymbol\varphi \times \mathbf c_i + \lambda\,\mathbf c_i$ plus noise. Because $\sum\mathbf c_i = 0$, the shift columns are orthogonal to the others. The scale column $\mathbf c_i$ is orthogonal to the rotation columns, since $\mathbf c_i \cdot (\boldsymbol\varphi \times \mathbf c_i) = 0$; $\mathbf c_i$ is horizontal, so only horizontal noise enters, and it is isotropic there. Each parameter is then a separate one-column regression with variance $s^2/\sum(\text{column})^2$. $\qquad\blacksquare$

For the nominal lab block $\sum|\mathbf c_i|^2 = 7308$ m², so $u(t_Z) = 5.7$ mm and $u(\lambda) = 2.3 \times 10^{-4}$, which is 7.0 mm over the 30 m between cameras and ground: together 9.0 mm in the middle of the block. Knowing the shape exactly can only reduce the variance, so this is a lower bound there; the lab gives 14.9 mm for the central point, because the shape is itself uncertain.

| Lab, median sd of inner points | $f$ known: height | $f$ estimated: height |
|---|---|---|
| GNSS positions only | 15.5 mm | 44 mm |
| 5 control points only | 10.9 mm | 11.0 mm |
| GNSS and 1 control point | 11.6 mm | 15.7 mm |
| GNSS and 5 control points | 7.7 mm | 8.8 mm |

- **Focal length and height.** With vertical cameras at one height, stretching all depths and $f$ by the same factor leaves the images unchanged (P5). GNSS fixes the cameras, not the depth below them, so an error of 0.1 % in $f$ becomes about 30 mm of height. One point on the ground removes most of this.
- **A common GNSS error is a gauge motion.** If all positions are 50 mm too high, the block follows, and no residual changes. The marginal stays at 15.5 mm. This is a shared systematic effect in the sense of Week 1.6: it is not in the covariance unless it is put there as an additional unknown with its own uncertainty.
- **Unmodelled distortion**, one pixel at a radius of 1000 pixels, gives a mean height error of $-43$ mm with GNSS and five control points, where 7.7 mm is stated. James & Robson showed that such errors make domes in near-vertical blocks, and that oblique images help.
- **Check points** must not take part in the adjustment. Their errors share the datum: with GNSS only, the mean height error of the lab's 95 check points has a standard deviation of 13.6 mm, one of them 15.5 mm, and independence would give 1.6 mm.

## 7. Result 4: the base–height relation for many rays

**Assumptions.** **H1** Vertical images with exactly known poses at one height. **H2** Independent noise $\sigma$ in every image coordinate, small compared with the parallax.

**Claim.** A point at range $Z$ seen from horizontal offsets $\mathbf B_1, \dots, \mathbf B_n$ has

$$u(Z) = \frac{\sigma}{f}\,\frac{Z^2}{\sqrt{\sum_i|\mathbf B_i - \bar{\mathbf B}|^2}}, \qquad n = 2:\quad u(Z) = \frac{\sqrt2\,\sigma}{f}\,\frac{Z^2}{B} = \frac{\sqrt2\,\sigma}{f}\,\frac{Z}{B/Z} .$$

*Derivation.* In one image direction, $x_i = f(X - B_i)/Z$. Hence $\delta x_i = \tfrac fZ\,\delta X - \tfrac{f(X - B_i)}{Z^2}\,\delta Z$. With $\alpha = \tfrac fZ\,\delta X - \tfrac{fX}{Z^2}\,\delta Z$ and $\beta = \tfrac{f}{Z^2}\,\delta Z$ this is the straight line $\delta x_i = \alpha + \beta B_i$, whose slope has variance $\sigma^2/\sum(B_i - \bar B)^2$ (Week 1.9). The second image direction has its own intercept and the same slope, so the two sums add. Then $u(Z) = \tfrac{Z^2}{f}\,u(\beta)$. For $n = 2$ the sum is $B^2/2$. $\qquad\blacksquare$

**What it means.**

- This is the conditional covariance $V^{-1}$ of section 4. In the lab's block it agrees with the formula to 6 % at every point, although the cameras tilt by 2°. The camera term comes on top: 4.1 mm becomes 7.7 mm with GNSS and five control points.
- **Overlap.** The spread of the offsets is limited by the footprint, not by the base between neighbours. More overlap adds rays at the same opening angle. From 60 to 90 % (16 to 52 images) the conditional value falls from 5.3 to 3.0 mm and the marginal, GNSS only, from 21 to 11 mm. Matches in nearly identical images share errors, so H2 fails first at high overlap and the real gain is smaller.
- **Height.** At a fixed $B/Z$ the uncertainty grows in proportion to $Z$; at a fixed base, as $Z^2$.

## 8. Incremental smoothing

A filter (Week 2.5) marginalises all past poses. The result is a dense $\Lambda$ on what it keeps, and linearisation points that can no longer be changed. **Smoothing and mapping** keeps the trajectory. $\Lambda$ stays sparse, and its triangular factor can be organised as a tree of conditionals (the *Bayes tree*). A new factor changes only the cliques that contain its variables and those on the path to the root; iSAM2 recomputes these and re-linearises the variables that have moved.

In the lab, with a datum from the first two images only, the height of the newest camera has a standard deviation of 22 to 53 mm along strip 1. It returns to 30 mm at the end of strip 2, which flies back and shares points with strip 1: a **loop closure**. It is largest, 81 mm, at the far side. One further position, for the last image, reduces earlier cameras too: the one at 80 mm goes to 54 mm. iSAM2 agrees with the batch solution.

## 9. What to ask of your own block

If your program does not return $\Sigma$, export what defines $\Lambda$ at the solution: poses, points, undistorted image coordinates, and the stated uncertainties of control and GNSS. Then rebuild it. The lab defines a small text format for this, with a check that recognises a wrong rotation convention from the reprojection error. The **variance factor** $\hat\sigma_0^2 = \chi^2/\text{dof}$ tells whether the assumed image noise fits. It cannot see errors along gauge directions.

For the registration of two bands through a surface (Week 3.9), only the height **relative to the cameras** counts. A shift of the whole block does nothing. With that week's illustrative pair ($b = 0.10$ m) the displacement is 0.22 pixel per metre, so 6 mm between neighbouring tie points is harmless. The relief of the canopy between them is not in the tie-point covariance.

## 10. Worked example

1. A camera height $a$ is measured with 3 cm, and the distance down to a ground point, $a - q$, with 2 cm. Units cm, order $(a, q)$: $\Lambda = \begin{pmatrix} 1/9 + 1/4 & -1/4 \\ -1/4 & 1/4 \end{pmatrix}$.
2. Camera "known": $u(q) = 2$. Marginal: $S_q = \tfrac14 - \tfrac{1/16}{13/36} = \tfrac1{13}$, $u(q) = 3.61$.
3. $S_a = \tfrac{13}{36} - \tfrac14 = \tfrac19$: one ray to an unknown point says nothing about the camera.
4. Two ground points from the same camera: covariance 9, so the difference has $\sqrt{13 + 13 - 18} = 2.83$, not $\sqrt{26} = 5.10$.
5. Without the GNSS factor $\Lambda$ is singular with null vector $(1, 1)$: a gauge freedom.

## 11. What breaks

| Assumption | If it fails |
|---|---|
| N1, independent Gaussian image noise | Mismatches need a robust loss; errors shared by similar images make $\Sigma$ too small |
| N1, right model $\mathbf h$ | Distortion or $f$ errors bend or stretch the block; $\Sigma$ does not contain them |
| N2, invertible $\Lambda$ | No datum, a point with one ray, or the combination of P5 |
| H1, known poses | Use the marginal; $V^{-1}$ is too small |
| Independent GNSS errors | A common error moves the block without any residual |

## 12. Common misconceptions

1. *"The adjustment says 0.3 pixel, so the map is good to 0.3 pixel on the ground (4.5 mm)."* The residual is the noise of image points. It does not change when the whole block is displaced.
2. *"The height of this point has standard deviation 28 mm."* Relative to which datum?
3. *"Fixing the first pose removes the gauge freedom at no cost."* It changes no fit, and it changes every reported covariance. Moreover, one pose is six conditions; the scale is still free.
4. *"GNSS on every image replaces ground control."* It replaces the datum, not the check of focal length and common errors.
5. *"Marginalising old poses forgets them."* It keeps their information as a dense factor on their neighbours. Deleting them from $\Lambda$ pretends that they are exact.

## 13. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Gauss–Newton | increment $\sim \mathcal N(\hat{\boldsymbol\delta}, \Lambda^{-1})$, $\Lambda = J^\top\Sigma_z^{-1}J$ | N1, N2, linearisation |
| Marginal | $\Sigma_a = (U - WV^{-1}W^\top)^{-1} \succeq U^{-1}$ | M1 |
| Points | $\Sigma_q = V^{-1} + V^{-1}W^\top\Sigma_aWV^{-1}$ | M1 |
| Gauge | $\Lambda G = 0$, 3 shifts, 3 rotations, 1 scale | image points only |
| Datum change | $\Sigma_B = P\Sigma P^\top$ | minimal datums |
| Rigid block | $u(t_Z) = s_v/\sqrt n$, $u(\lambda) = s_h/\sqrt{\sum|\mathbf c_i|^2}$ | exact shape, one flying height |
| Base–height | $u(Z) = (\sigma/f)\,Z^2/\sqrt{\sum|\mathbf B_i - \bar{\mathbf B}|^2}$ | H1, H2 |

- Factor graphs, elimination, the Bayes tree: Dellaert & Kaess, *Factor Graphs for Robot Perception*; Carlone et al. (eds.), *SLAM Handbook*. iSAM2: Kaess et al. (International Journal of Robotics Research, 2012).
- Bundle adjustment, gauge freedom, inner constraints: Triggs et al., *Bundle adjustment — a modern synthesis*; Förstner & Wrobel, *Photogrammetric Computer Vision*, chapters on estimation and on bundle adjustment. The change of datum is Baarda's S-transformation.
- Surveys from unmanned aircraft: James, Robson & Smith (ESPL 2017); dome-shaped errors: James & Robson (ESPL 2014).
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
