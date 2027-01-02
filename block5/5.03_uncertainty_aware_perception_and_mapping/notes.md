# Week 5.3 — Uncertainty-aware perception and mapping

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $m_i \in \{0, 1\}$ cell $i$ of a map $\mathbf m$ is free or occupied; $z_t$ reading at time $t$ from the known pose $x_t$, $z_{1:t}$ all readings so far; $\operatorname{logit}p = \ln\frac{p}{1-p}$; $\ell_{t}$ log-odds of a cell after $t$ readings, $\ell_0$ of its prior; $p_1, p_0$ probability that a reading says "occupied" over an occupied and over a free cell; $c$ copy probability of two readings that share a cause. For rendered scenes: $\theta \in \mathbb R^P$ scene parameters, $R(\theta) \in \mathbb R^N$ all observed pixel values, $J = \partial R/\partial\theta$, $J_\ast$ the row of derivatives of one new rendered value, $\sigma$ image noise, $\Lambda_0$ prior precision, $H = J^\top J/\sigma^2 + \Lambda_0$, $D$ the diagonal part of $H$.

## 1. The problem

A robot, or a flight planner, acts on a representation of the world: depths, objects, a map, a scene that can be rendered from new viewpoints. Each can carry an uncertainty. This week derives two of them in full, the probability of an occupied cell and the variance of a rendered view, and for each it asks which independence or approximation makes the number cheap and what it costs. It then defines the score by which such uncertainties are usually compared, sparsification, and shows what that score does not test.

All numbers from the lab refer to synthetic teaching scenes.

## 2. Learned depth uncertainty

**Where a depth error comes from.** For a stereo pair $u(Z) = \sqrt2\,\sigma_\text{px}Z^2/(fb)$ (Week 3.9): with its illustrative values 0.64 m at 30 m. This is the part that matching noise explains. A network trained with a Gaussian likelihood predicts a mean and a standard deviation per pixel (Week 3.1) and can learn this growth, and also the dependence on texture that the formula takes as given.

**What a mean and a variance cannot say.** At the edge of a crown a pixel is crown top (28 m from the camera) with probability 0.3 and ground (30 m) with probability 0.7. The Gaussian likelihood is maximised by the mean and variance of this mixture: $29.4 \pm 0.92$ m. Nothing is at 29.4 m. In a point cloud these pixels float between the surfaces, and a map built from them acquires obstacles in free space. A Laplace likelihood moves the prediction to the conditional median, 30 m, which is a surface, but it is the wrong one in 30 % of the cases. The honest output is a distribution over depths, for example a mixture or a histogram along the ray.

**What a per-pixel number cannot say.** The errors of neighbouring pixels share causes: a wrong scale of a monocular network moves the whole image, a wrong baseline the whole stereo pair. Week 3.9 (Result 5) showed that a per-pixel loss does not see this. Averages over a plot and volumes of a crown need the correlation.

## 3. Probabilistic object detection

Feng, Harakeh, Waslander & Dietmayer review detectors that output, for each object, class probabilities and a distribution for the box, and compare several constructions on one image detector. Four points matter for the rest of this week.

- **Two uncertainties.** *What* is in the box (a categorical distribution) and *where* the box is (usually independent normal distributions of its four coordinates). Each needs its own check.
- **The coordinates are not independent.** A box 20 pixels wide whose edges have independent errors of 1 pixel has a width of $20 \pm 1.41$. If the error is a shift of the whole box the width is exact. A diagonal covariance cannot distinguish the two.
- **Calibration is conditional on a detection.** Reliability diagrams are computed over the boxes that were reported. An object that was missed has no box and no confidence; a detector can be calibrated on its output and miss half of the objects. The miss rate has to be measured separately, against a reference that does not come from the detector.
- **Post-processing changes the distribution.** Overlapping candidates are merged or suppressed after the network, and matching a box with a true object needs a threshold on their overlap. Calibration holds for one choice of both.

A miss is a reading too. With a detection rate of 0.8 and a false-alarm rate of 0.05, a detection adds $\ln(0.8/0.05) = 2.77$ to the log-odds of an object and a non-detection adds $\ln(0.2/0.95) = -1.56$. That is the subject of the next section.

## 4. Result 1: the log-odds occupancy update

**Assumptions.** **O1** The world is static and the poses $x_t$ are known. **O2** For the cell under consideration, $p(z_t \mid m_i, z_{1:t-1}) = p(z_t \mid m_i)$: *given the state of this one cell*, a reading does not depend on the earlier readings. **O3** The prior $p(m_i = 1)$ is neither 0 nor 1, and it does not depend on the poses. **O4** Under the posterior and under the prior the cells are independent: $p(\mathbf m \mid z_{1:t}) = \prod_ip(m_i \mid z_{1:t})$.

**Claim.** Under O1–O3 the log-odds $\ell_t = \operatorname{logit}p(m_i = 1 \mid z_{1:t})$ obey

$$\ell_t = \ell_{t-1} + \ln\frac{p(z_t \mid m_i = 1)}{p(z_t \mid m_i = 0)} = \ell_{t-1} + \operatorname{logit}p(m_i = 1 \mid z_t) - \ell_0 .$$

O4 is not needed for this. It is needed to read the list of cell probabilities as a distribution over maps.

*Derivation.* Bayes' rule, with everything conditional on $z_{1:t-1}$ and the poses, for $m = 1$ and $m = 0$:

$$p(m_i = m \mid z_{1:t}) = \frac{p(z_t \mid m_i = m, z_{1:t-1})\,p(m_i = m \mid z_{1:t-1})}{p(z_t \mid z_{1:t-1})} .$$

Divide the equation for $m = 1$ by that for $m = 0$. The denominator, which would need a sum over all maps, cancels. This is the reason for using odds. With O2 the first factor loses its history,

$$\frac{p(m_i = 1 \mid z_{1:t})}{p(m_i = 0 \mid z_{1:t})} = \frac{p(z_t \mid m_i = 1)}{p(z_t \mid m_i = 0)}\cdot\frac{p(m_i = 1 \mid z_{1:t-1})}{p(m_i = 0 \mid z_{1:t-1})},$$

and the logarithm is the first form. For the second, apply Bayes' rule to the single reading: $p(z_t \mid m_i = m) = p(m_i = m \mid z_t)\,p(z_t)/p(m_i = m)$, where O3 allows the same prior for every pose. In the ratio $p(z_t)$ cancels and the prior odds divide: $\ln\frac{p(z_t \mid 1)}{p(z_t \mid 0)} = \operatorname{logit}p(m_i = 1 \mid z_t) - \ell_0$. $\qquad\blacksquare$

**Reading it.**

- The first form uses a **forward model** of the sensor, the second an **inverse model** $p(m_i \mid z_t)$, which can be a trained network. The prior must then be subtracted once per reading. If the network was trained on data with another share of occupied cells, its output contains *that* prior, and that prior is the one to subtract.
- Every reading adds a number. A cell seen $n$ times has log-odds of order $n$: the update has no way to saturate. Implementations clamp $\ell$; the clamp is a statement that O1 or O2 fails, made without saying how.
- **Semantic maps.** With $K$ classes keep $\ln p(m_i = k)$ up to a common constant and add $\ln p(z_t \mid m_i = k)$, or $\ln p(m_i = k \mid z_t) - \ln p(m_i = k)$ for a segmentation network. The same derivation, the same two traps.

## 5. Result 2: how O2 and O4 fail

**A shared cause.** A pass takes $n$ readings of a cell. Suppose they share a hidden value $b \sim \mathrm{Bernoulli}(p_m)$ and each reading copies $b$ with probability $c$, otherwise it is a fresh $\mathrm{Bernoulli}(p_m)$ draw ($m$ the state of the cell). A shadow, a viewing angle or a fixed pattern acts like $b$. This is a teaching model.

**Claim.** (a) Each reading alone is as good as before: $P(z_t = 1 \mid m) = p_m$. Two readings of a pass have correlation $c^2$ given $m$. (b) A given pattern with $k$ ones has probability

$$p_m\,h_1^k(1 - h_1)^{n-k} + (1 - p_m)\,h_0^k(1 - h_0)^{n-k}, \qquad h_1 = c + (1 - c)p_m, \quad h_0 = (1 - c)p_m .$$

(c) For $c = 1$ any number of readings of a pass is worth exactly one.

*Derivation.* (a) $c\,p_m + (1 - c)p_m = p_m$. Given $m$, $\mathrm{Cov}(z_s, z_t)$ is non-zero only if both copy $b$: with $\kappa_t$ the indicator of copying and $w_t$ the fresh draw, $z_t = \kappa_tb + (1 - \kappa_t)w_t$, and all other terms contain an independent factor, so $\mathrm{Cov}(z_s, z_t) = c^2\,\mathbb V[b]$, while $\mathbb V[z_t] = p_m(1 - p_m) = \mathbb V[b]$. (b) Given $m$ and $b$ the readings are independent, with probability $h_b$ of a one. Sum over $b$. (c) $h_1 = 1$, $h_0 = 0$: only the patterns "all ones" and "all zeros" occur, with probabilities $p_m$ and $1 - p_m$. $\qquad\blacksquare$

**Worked case.** $p_1 = 0.7$, $p_0 = 0.3$, prior 0.5, one pass, six readings, all "occupied".

| Copy probability $c$ | 0 | 0.5 | 0.8 | 0.95 | 1 |
|---|---|---|---|---|---|
| Correlation of two readings | 0 | 0.25 | 0.64 | 0.90 | 1 |
| Probability that the cell is occupied | 0.994 | 0.921 | 0.799 | 0.725 | 0.700 |
| Worth, in independent readings | 6 | 2.90 | 1.63 | 1.15 | 1 |

The recursion reports 0.994 in every column: an error probability of 0.6 % where the truth for $c = 0.8$ is 20 %. In the lab's map (18 readings per cell, $c = 0.8$) it is more than 99 % sure of 67 % of the cells and wrong in 8 % of these; its mean log score, 0.87, is worse than that of the prior alone, 0.61. Nothing about the single reading has changed. Using one frame per pass and discarding five sixths of the data brings it to 0.43, and the exact likelihood of (b) to 0.36.

**Independent given the map is not independent given the cell.** O2 conditions on one cell. A sensor that looks along a beam depends on all the cells in the beam.

*Example.* Two cells, prior 0.5 each, and an error-free reading "something is in the beam". The posterior over $(m_1, m_2)$ is uniform on $(0,1), (1,0), (1,1)$, so each cell is occupied with probability $2/3$. A second identical reading says nothing new. The grid adds $\operatorname{logit}\frac23 = \ln2$ each time and reaches $32/33 = 0.970$ after five. Given the whole map these readings are perfectly independent (they are constants); given $m_1 = 0$ they all reveal the same hidden $m_2$.

The example also shows O4. After one reading the exact marginals are $2/3$, and their product gives probability $1/9$ that both cells are free. The reading has excluded this. Marginals do not determine the probability that a *path* is free.

In the lab's corridor (ten cells, a range sensor that is right in 90 % of the readings and has independent errors) the grid is exact after one reading. After ten, its log score is 0.52 against 0.41 for the exact posterior. Nine readings of "cell 3" and a single false "cell 7" leave cell 7 occupied with probability 0.78 in the grid and 0.30 exactly: the joint posterior explains the odd reading as a sensor error, while the grid, which treats cell 7 alone, sees one reading about it and nine that hardly concern it.

> **Why?** The sensor noise in the corridor is independent from reading to reading, and each grid update is exact for a single reading. Where, in the derivation of Result 1, does the step fail?

## 6. Result 3: the Fisher information of a rendered scene

A neural or Gaussian-splatting scene is a parameter vector $\theta$ and a differentiable renderer. For splatting, $\theta$ holds positions, shapes, opacities and colours of the Gaussians; along a pixel's ray, sorted from near to far, Gaussian $k$ has $\alpha_k$, transmittance $T_k = \prod_{j<k}(1 - \alpha_j)$ and weight $w_k = T_k\alpha_k$, and the pixel is $\sum_kw_k\mathbf c_k$.

**Assumptions.** **F1** $\mathbf y = R(\theta) + \boldsymbol\varepsilon$ with $\boldsymbol\varepsilon \sim \mathcal N(0, \sigma^2I)$, $\sigma$ and the camera poses known. **F2** $R$ is twice differentiable near the relevant $\theta$; for splatting this holds where the depth order of the Gaussians does not change. **F3** Prior $\theta \sim \mathcal N(\mu_0, \Lambda_0^{-1})$, and the fit $\hat\theta$ is a stationary point of the log posterior.

**Claim.** (a) The Fisher information of the images about $\theta$ is $\mathcal I(\theta) = J^\top J/\sigma^2$, the Gauss–Newton matrix. (b) The Hessian of the negative log likelihood is $\mathcal I - \sigma^{-2}\sum_n(y_n - R_n)\nabla^2R_n$, and its expectation at the true $\theta$ is $\mathcal I$. (c) The posterior of the scene linearised at $\hat\theta$ is $\mathcal N(\hat\theta, H^{-1})$, and a new rendered value $R_\ast$ (a colour or a depth) has

$$\mathbb V[R_\ast \mid \mathbf y] = J_\ast H^{-1}J_\ast^\top, \qquad \text{and a new noisy pixel } J_\ast H^{-1}J_\ast^\top + \sigma^2 .$$

(d) A set of new views with information $\mathcal I_\text{new}$ is expected to reduce the entropy of $\theta$ in the linearised model by $\tfrac12\ln\lvert I + H^{-1}\mathcal I_\text{new}\rvert \le \tfrac12\operatorname{tr}(H^{-1}\mathcal I_\text{new})$.

*Derivation.* (a) $\ln p(\mathbf y \mid \theta) = -\lVert\mathbf y - R(\theta)\rVert^2/2\sigma^2 + \text{const}$. The score is $\mathbf s = J^\top(\mathbf y - R)/\sigma^2 = J^\top\boldsymbol\varepsilon/\sigma^2$ at the true $\theta$, and $\mathcal I = \mathbb E[\mathbf s\mathbf s^\top] = J^\top\,\mathbb E[\boldsymbol\varepsilon\boldsymbol\varepsilon^\top]\,J/\sigma^4 = J^\top J/\sigma^2$. (b) Differentiate $-\mathbf s$ once more: the product rule gives $J^\top J/\sigma^2$ from $R$ and the second term from $J$. Its expectation vanishes because $\mathbb E[y_n - R_n] = 0$. (c) Replace $R$ by $R(\hat\theta) + J(\theta - \hat\theta)$: Bayesian linear regression with design matrix $J$. Its covariance is $(\Lambda_0 + J^\top J/\sigma^2)^{-1}$, and with F3 its mean is $\hat\theta$ (Week 3.4, Result 1, where the prior precision was $aI$; the argument is unchanged). $R_\ast$ is linear in $\theta$ in this model. (d) The entropy of a normal distribution is $\tfrac12\ln\lvert2\pi e\,\Sigma\rvert$, and the precision grows from $H$ to $H + \mathcal I_\text{new}$. The matrix $H^{-1/2}\mathcal I_\text{new}H^{-1/2}$ has eigenvalues $\mu_i \ge 0$, and $\ln(1 + \mu_i) \le \mu_i$. $\qquad\blacksquare$

**Reading it.**

- $J_\ast$ needs a camera pose and no image. The uncertainty of a view, and the information it would bring, can be computed before the view is taken. This is the basis of view selection in *FisherRF* (Jiang, Lei & Daniilidis). In the lab's small setting five views chosen this way gave a 7 % lower colour error than random ones, resolved only with 60 scenes, and a control that merely spreads the cameras did equally well.
- *Bayes' Rays* (Goli et al.) applies the same Laplace approximation to a different parameter: a field of small displacements of space, stored on a grid, which leaves the trained scene untouched.
- The spread of depth *along* a ray, $\sum_kw_k(z_k - \bar z)^2$, is a property of the rendered scene, not an uncertainty of it. A pane of glass in front of a wall has a large spread and can be known perfectly.
- Result 3 describes one mode of one model. In the lab, when data come from a Gaussian scene and the fit is at the right mode, 95 % intervals cover 95 % to 96 %. For solid objects, which 16 Gaussians cannot reproduce, they cover 12 % to 33 %.

## 7. Result 4: what the diagonal approximation loses

Scenes have millions of parameters, so *Bayes' Rays* and *FisherRF* keep only the diagonal $D$ of $H$.

**Claim.** Let $C = D^{-1/2}HD^{-1/2}$, with eigenvalues between $\lambda_\text{min}$ and $\lambda_\text{max}$. (a) For every direction $J_\ast \ne 0$,

$$\lambda_\text{min} \;\le\; \frac{J_\ast D^{-1}J_\ast^\top}{J_\ast H^{-1}J_\ast^\top} \;\le\; \lambda_\text{max}, \qquad \lambda_\text{min} \le 1 \le \lambda_\text{max},$$

the bounds are attained, and both equal 1 only if $H$ is diagonal. (b) The variance of a single parameter is never overstated: $1/H_{ii} \le (H^{-1})_{ii}$. (c) For diagonal $\Lambda_0$, the variance summed over the training pixels is never understated: $\sum_nJ_nD^{-1}J_n^\top \ge \sum_nJ_nH^{-1}J_n^\top$.

*Derivation.* (a) With $\mathbf v = D^{-1/2}J_\ast^\top$ the ratio is $\mathbf v^\top\mathbf v/\mathbf v^\top C^{-1}\mathbf v$. The Rayleigh quotient of $C^{-1}$ runs over $[1/\lambda_\text{max}, 1/\lambda_\text{min}]$. The diagonal of $C$ is 1, so its eigenvalues have mean 1: one is at most 1 and one at least 1, and if both bounds are 1 then $C = I$. (b) Cauchy–Schwarz for $H^{1/2}\mathbf e_i$ and $H^{-1/2}\mathbf e_i$: $1 = (\mathbf e_i^\top\mathbf e_i)^2 \le H_{ii}(H^{-1})_{ii}$. (c) Scale the parameters so that $\Lambda_0 = I$; this changes neither side. Divided by $\sigma^2$, the right side is $\operatorname{tr}(H^{-1}\mathcal I) = \sum_jf(\lambda_j)$ with $f(x) = x/(x + 1)$ and $\lambda_j$ the eigenvalues of $\mathcal I$: the number of determined parameters $\gamma$ of Week 1.9. The left side is $\sum_if(\mathcal I_{ii})$. With eigenvectors $U$, $\mathcal I_{ii} = \sum_jU_{ij}^2\lambda_j$ is a weighted mean, so $f(\mathcal I_{ii}) \ge \sum_jU_{ij}^2f(\lambda_j)$ because $f$ is concave. Sum over $i$. $\qquad\blacksquare$

**What it means.** The diagonal approximation forgets which *combinations* of parameters the images fixed. It is too wide, on average, where the scene was observed, and it can be far too narrow in a view that separates two parameters which the training views only saw together. In the lab, with the right model, diagonal intervals for depth on the far side cover 66 % instead of 95 %. Depth was never observed; it rests on such combinations.

> **Why?** A diagonal approximation is often defended by "it drops terms, so it is conservative" and as often by "it ignores covariances, so it is overconfident". Use (a) to (c) to say when each is right.

## 8. Result 5: sparsification, AUSE, and what they do not test

Let $u_1, \dots, u_n$ be predicted uncertainties and $|e_i|$ the errors. Remove the fraction $x = j/n$ of the cases with the largest $u$ and average $|e|$ over the rest. Divided by the mean over all cases this is the **sparsification curve** $S_u(x)$, with $S_u(0) = 1$. The **oracle** curve $S_{|e|}$ removes by the error itself. The **area under the sparsification error** is $\mathrm{AUSE} = \frac1n\sum_{j=0}^{n-1}\big(S_u(j/n) - S_{|e|}(j/n)\big)$. Conventions differ (squared error, no normalisation); values are comparable only within one convention.

**Claim.** (a) $S_u$ and AUSE do not change under a strictly increasing transformation of $u$. (b) $\mathrm{AUSE} \ge 0$. (c) A forecaster with correct Gaussian intervals of *equal* width for all cases has an expected AUSE that tends to 0.570 as $n \to \infty$.

*Derivation.* (a) $u$ enters only through its order. (b) Among all subsets of a given size, the one with the smallest errors has the smallest mean. (c) The order carries no information, so $\mathbb E\,S_u = 1$ up to terms that vanish with $n$. The oracle keeps the fraction $q = 1 - x$ with $|e| < t$, $q = 2\Phi(t) - 1$. For a standard normal error, $\mathbb E\big[|e|\,\mathbf 1\{|e| < t\}\big] = \sqrt{2/\pi}\,(1 - e^{-t^2/2})$ and $\mathbb E|e| = \sqrt{2/\pi}$, so the oracle is $(1 - e^{-t^2/2})/q$. Its integral over $q$ is 0.430. $\qquad\blacksquare$

**Reading it.**

- **AUSE is blind to calibration.** Divide all standard deviations by 100: in the lab AUSE stays at 0.109 and coverage falls from 0.950 to 0.016. Conversely (c) is a perfectly calibrated forecaster with a poor AUSE.
- **Zero is not attainable** by a forecaster that does not know the sign and size of its noise. The reference is the ranking by conditional risk (Week 3.7), not the oracle. Compare with a random order and with a *trivial* control.
- **It is normalised by the method's own error.** A better predictor can have a worse AUSE. In the lab the ensemble has the lower depth error between the training views (0.25 against 0.41) and the higher AUSE (0.17 against 0.07).
- It is right for what it tests: whether $u$ sorts the pixels, which is enough to *choose* the worst 20 %. It is not enough for a threshold in metres, a collision probability, or a term in an uncertainty budget. For these, report coverage or a proper score (Weeks 1.11 and 2.8) next to it.

## 9. Worked example: one translucent Gaussian

A pixel sees one Gaussian at its centre, with opacity $o = 0.5$ and brightness $b = 0.6$, over a black background: $R = ob = 0.30$. Noise $\sigma = 0.03$; prior standard deviation 0.5 for both, so $\Lambda_0 = 4I$ (assumed; the constraint to $[0, 1]$ is ignored).

1. $J = (b, o) = (0.6, 0.5)$. $H = \begin{pmatrix}404 & 333.3\\ 333.3 & 281.8\end{pmatrix}$. $\gamma = 0.99$: one parameter is determined, the product.
2. *The same pixel again.* Full: $0.0299$, essentially the noise of the one image. Diagonal: $0.0422$, too wide by $\sqrt2$.
3. *From the other side*, with a white wall (1.0) behind the Gaussian: $R_\ast = ob + (1 - o)$, $J_\ast = (b - 1, o) = (-0.4, 0.5)$. Nearly orthogonal to $J$: this view asks how opaque the Gaussian is, which the first could not tell. Full: $0.320$. Diagonal: $0.036$, too narrow by a factor of 8.9.
4. $C$ has eigenvalues 0.0121 and 1.988. By Result 4 the standard deviation can be off by factors between $\sqrt{0.0121} = 0.11$ and $\sqrt{1.988} = 1.41$: this pair of views comes close to both ends.

The full number in step 3 is as wide as the prior allows. It should be read as "not known", not as a measured spread.

## 10. What breaks

| Assumption | If it fails |
|---|---|
| O1, static world, known poses | Moving objects leave trails; pose errors blur walls and are shared by all cells of a scan (Week 5.2, *Factor graphs, SLAM, bundle-adjustment covariance*) |
| O2, readings independent given the cell | Overconfidence that grows with the number of readings; model the shared cause, or count passes and not frames |
| O4, cells independent | Path and volume probabilities are wrong even if each marginal is right |
| Right sensor model $p_1, p_0$ | Every increment is wrong by the same amount, and the errors add up |
| F1, correct renderer, independent pixels | The width follows the assumed noise, not the misfit; coverage collapses (12 % to 33 % in the lab) |
| F2, smooth renderer | At a change of depth order the image jumps and the local picture ends |
| F3, stationary point, one mode | The ensemble finds other modes and is wider; neither is a posterior over scenes |
| Full $H$ | Diagonal: Result 4 |

## 11. Common misconceptions

1. *"Independent sensor noise makes the grid update exact."* It makes readings independent given the whole map. O2 conditions on one cell.
2. *"Conditional independence is an innocent simplification."* Its effect is not noise but false certainty, and it grows with the amount of data.
3. *"The Fisher information shows where the scene was not seen."* Where no training ray passes and the scene has no Gaussian, there are no parameters, $J_\ast = 0$ and the variance is zero. The model is certain that empty space is empty.
4. *"A low AUSE means trustworthy uncertainties."* It means a good order.
5. *"An ensemble is the gold standard."* In the lab it covers 61 % to 81 % instead of 95 %, and part of the misfit is common to all members, since none can represent a solid object.
6. *"A calibrated component makes a calibrated system."* Sinha et al. argue for judging out-of-distribution behaviour at the level of the system: what matters is whether the robot stays safe, not whether one network knows that its input is unusual.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Log-odds update | $\ell_t = \ell_{t-1} + \operatorname{logit}p(m_i \mid z_t) - \ell_0$ | O1–O3 |
| Shared cause | correlation $c^2$; mixture likelihood; $c = 1$: one pass, one reading | the teaching model of section 5 |
| Rendered variance | $J_\ast(\Lambda_0 + J^\top J/\sigma^2)^{-1}J_\ast^\top$ | F1–F3, linearised |
| Diagonal | ratio in $[\lambda_\text{min}(C), \lambda_\text{max}(C)]$ | $H$ positive definite; (c) diagonal $\Lambda_0$ |
| AUSE | invariant under increasing maps; 0.570 for calibrated constant width | (c): normal errors |

- Occupancy grids and the inverse sensor model: Thrun, Burgard & Fox, *Probabilistic Robotics*, chapter on occupancy grid mapping.
- Detection: Feng et al. (arXiv:2011.10671). Scenes: Goli et al. (arXiv:2309.03185); Jiang, Lei & Daniilidis (arXiv:2311.17874). System view: Sinha et al. (arXiv:2212.14020).
- Your own stereo data: every frame of one flight shares its calibration. Treat a flight, not a frame, as the unit when a depth or a class is accumulated over frames.
- Numbers of this week: `tests/` in this folder.
