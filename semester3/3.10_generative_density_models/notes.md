# Week 3.10 — Generative density models

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $x \in \mathbb R^D$ the quantity to be generated, $y$ a condition or measurement (as in Week 2.4; Week 2.6 wrote $\theta$ and $x$ for these); $z$ a draw from the data distribution $p_\text{data}$; $\varepsilon \sim \mathcal N(0, I)$; $x = \alpha z + \sigma\varepsilon$ a noisy version of $z$, with $\alpha, \sigma$ functions of time; **flow time** $t$ from noise ($t = 0$) to data ($t = 1$); **diffusion time** $\tau$ from data ($\tau = 0$) to noise ($\tau = 1$); $p_t$ or $p_\tau$ the density of $x$ at that time; $s = \nabla\log p$ the score; $u_t(x)$ a velocity field; $v_\phi$, $s_\phi$ networks with weights $\phi$; $f$, $g$ drift and diffusion coefficient; $w$ a Wiener process (in section 9 a width); $J_T$ the Jacobian matrix of a map $T$; $q$ a model density. Gradients and divergences are with respect to $x$. The diffusion literature often writes $x_0$ for our $z$. This course writes $\varepsilon$ for noise throughout.

The scene of sections 9 and 10 is a linear-Gaussian teaching model with the illustrative shade values of Week 1.8. All data are synthetic.

## 1. The problem

Some posteriors are not normal, and their shape is the message. A block of pixels that is either sunlit or half shaded gives two separate sets of values $(F, r)$, and the mean of the two describes neither. Week 2.6 used a neural density $q_\phi$ as a black box. This week opens the box: how can a network define a density that is normalised, can be sampled, and can be learned from draws alone? The idea is transport. Start from $\mathcal N(0, I)$ and move the mass. The questions are what a given movement does to the density (sections 2 and 3), how the movement is learned (sections 4 and 6 to 8), and what kind of error remains (section 9).

## 2. Result 1: change of variables

**Assumptions.** **V1** $u \in \mathbb R^D$ has density $p_u$. **V2** $T$ is a continuously differentiable bijection with $\det J_T(u) \ne 0$ everywhere.

**Claim.** $x = T(u)$ has density

$$p_x(x) = p_u(u)\,\lvert\det J_T(u)\rvert^{-1}, \qquad u = T^{-1}(x),$$

and for a composition $T = T_n \circ \dots \circ T_1$ with $u_0 = u$, $u_k = T_k(u_{k-1})$: $\log p_x(x) = \log p_u(u) - \sum_k\log\lvert\det J_{T_k}(u_{k-1})\rvert$.

*Derivation.* For any bounded continuous $h$, $\mathbb E[h(x)] = \int h(T(u))\,p_u(u)\,du$. Substitute $u = T^{-1}(x)$; the volume element is $du = \lvert\det J_{T^{-1}}(x)\rvert\,dx$. Hence $\mathbb E[h(x)] = \int h(x)\,p_u(T^{-1}(x))\,\lvert\det J_{T^{-1}}(x)\rvert\,dx$ for all $h$, which identifies the density of $x$. Differentiating $T(T^{-1}(x)) = x$ gives $J_T(u)\,J_{T^{-1}}(x) = I$, so the determinants are reciprocal. For a composition, the chain rule gives $J_T = J_{T_n}\cdots J_{T_1}$, and the determinant of a product is the product of the determinants. $\qquad\blacksquare$

**What it means.** Mass is conserved; where the map stretches, the density falls. A **normalising flow** is a composition of simple maps with learned parameters, fitted by maximising $\log p_x$ on data. A general determinant costs $O(D^3)$, so the design problem is to find flexible maps with cheap determinants. A *coupling layer* leaves one half $u_a$ unchanged and maps the other by $x_b = u_b\odot e^{\ell(u_a)} + m(u_a)$: the Jacobian is triangular, $\log\lvert\det J\rvert = \sum_j\ell_j(u_a)$, and the inverse is explicit whatever networks $\ell$ and $m$ are.

## 3. Result 2: the instantaneous form

Let the layers become infinitesimal: $\dot x_t = v(x_t, t)$.

**Assumptions.** **C1** $v$ is continuously differentiable in $x$, continuous in $t$, and Lipschitz in $x$ uniformly in $t \in [0, 1]$, so that through each point passes exactly one trajectory and the flow map $T_t: x_0 \mapsto x_t$ is a differentiable bijection. **C2** $x_0$ has a continuously differentiable density $p_0$.

**Claim.** Along a trajectory

$$\frac{d}{dt}\log p_t(x_t) = -\nabla\cdot v(x_t, t), \qquad\text{so}\qquad \log p_1(x_1) = \log p_0(x_0) - \int_0^1\nabla\cdot v(x_t, t)\,dt,$$

and at a fixed point $p_t$ obeys the **continuity equation** $\partial_tp_t = -\nabla\cdot(p_tv)$.

*Derivation.* Let $J_t = \partial x_t/\partial x_0$. Differentiating the ODE with respect to $x_0$ gives $\dot J_t = A_tJ_t$, $J_0 = I$, with $A_t = \partial v/\partial x$ at $x_t$. Jacobi's formula for the derivative of a determinant gives $\frac{d}{dt}\log\det J_t = \operatorname{tr}(J_t^{-1}\dot J_t) = \operatorname{tr}(J_t^{-1}A_tJ_t) = \operatorname{tr}A_t = \nabla\cdot v$. So $\det J_t = \exp\int\nabla\cdot v > 0$, and Result 1 with $T = T_t$ gives $\log p_t(x_t) = \log p_0(x_0) - \log\det J_t$, whose time derivative is the claim. Expand the total derivative on the left: $\partial_t\log p_t + v\cdot\nabla\log p_t = -\nabla\cdot v$. Multiply by $p_t$: $\partial_tp_t = -v\cdot\nabla p_t - p_t\nabla\cdot v = -\nabla\cdot(p_tv)$. $\qquad\blacksquare$

**What it means.** The determinant has become a trace, and there is no restriction on the architecture: any smooth $v$ defines an invertible map and a normalised density. Sampling integrates forwards from $\mathcal N(0, I)$; evaluating $\log q(x)$ integrates backwards from $x$ and accumulates the divergence. In two dimensions the trace costs two backward passes. In many dimensions one uses $\operatorname{tr}A = \mathbb E[\eta^\top A\eta]$ for random $\eta$ with $\mathbb E[\eta\eta^\top] = I$ (Hutchinson), which makes $\log q$ unbiased and noisy, and therefore $q$ itself biased. Fitting $v$ by maximum likelihood needs an ODE solution in every training step. Sections 4 to 8 avoid that.

## 4. Result 3: denoising score matching

The score determines a density up to its constant and does not contain the constant. Learning it directly would need the unknown $\nabla\log p$. Noise solves the problem.

**Assumptions.** **D1** $\tilde x = \alpha z + \sigma\varepsilon$ with $\sigma > 0$, $z \sim p_\text{data}$ with $\mathbb E\lVert z\rVert^2 < \infty$, $\varepsilon \sim \mathcal N(0, I)$ independent of $z$. Its density is $p_\sigma(\tilde x) = \int p(\tilde x \mid z)\,p_\text{data}(z)\,dz$. **D2** $\mathbb E\lVert s_\phi(\tilde x)\rVert^2 < \infty$.

**Claim.** With the explicit and the denoising losses

$$J_\text E(\phi) = \tfrac12\mathbb E_{\tilde x}\big\lVert s_\phi(\tilde x) - \nabla\log p_\sigma(\tilde x)\big\rVert^2, \qquad J_\text D(\phi) = \tfrac12\mathbb E_{z, \tilde x}\big\lVert s_\phi(\tilde x) - \nabla_{\tilde x}\log p(\tilde x \mid z)\big\rVert^2,$$

$J_\text D(\phi) = J_\text E(\phi) + C$ with $C = \tfrac12\mathbb E\operatorname{tr}\mathrm{Cov}\big[\nabla_{\tilde x}\log p(\tilde x \mid z) \mid \tilde x\big]$, which does not depend on $\phi$. The regression target is $\nabla_{\tilde x}\log p(\tilde x \mid z) = -(\tilde x - \alpha z)/\sigma^2 = -\varepsilon/\sigma$.

*Derivation.* Step 1, the score is a conditional mean. The normal kernel is smooth with bounded derivatives, so the gradient may be taken under the integral:

$$\nabla\log p_\sigma(\tilde x) = \frac{\int\nabla p(\tilde x \mid z)\,p_\text{data}(z)\,dz}{p_\sigma(\tilde x)} = \int\nabla\log p(\tilde x \mid z)\,\frac{p(\tilde x \mid z)\,p_\text{data}(z)}{p_\sigma(\tilde x)}\,dz = \mathbb E\big[\nabla\log p(\tilde x \mid z) \mid \tilde x\big].$$

Step 2, expand. Write $g = \nabla\log p(\tilde x \mid z)$ and $\bar g(\tilde x) = \mathbb E[g \mid \tilde x] = \nabla\log p_\sigma(\tilde x)$. Then $\lVert s_\phi - g\rVert^2 = \lVert s_\phi - \bar g\rVert^2 + 2\langle s_\phi - \bar g,\ \bar g - g\rangle + \lVert\bar g - g\rVert^2$.

Step 3, the cross term vanishes. Given $\tilde x$, the first factor is fixed and $\mathbb E[\bar g - g \mid \tilde x] = 0$; take the conditional expectation first. The expectations exist by D2 and because $\mathbb E\lVert g\rVert^2 = D/\sigma^2$.

Step 4. The first term gives $J_\text E$, and $\tfrac12\mathbb E\lVert g - \bar g\rVert^2$ is $C$. $\qquad\blacksquare$

**What it means.** Predicting the noise that was added, from the noisy sample alone, is learning the score. The network cannot know which $z$ was there, so the best it can do is the conditional mean, and that is the score. The minimum of $J_\text D$ is $C$, not zero. For normal data with standard deviation $s_z$ in one dimension and $\alpha = 1$, $C = \tfrac12 s_z^2/\big(\sigma^2(s_z^2 + \sigma^2)\big)$, which grows as $1/(2\sigma^2)$ for $\sigma \to 0$: small noise makes the regression target explode, and losses over many noise levels are therefore weighted, usually by $\sigma^2$.

> **Why?** A colleague's denoising loss has stopped falling at 4.34 and he concludes that the network is too small. What would you need to know to agree, and where could you get it?

## 5. Result 4: forward SDE, reverse SDE, probability-flow ODE

**Forward.** The noising process is $dx = f(x, \tau)\,d\tau + g(\tau)\,dw$ with $x(0) \sim p_\text{data}$.

**Assumptions.** **S1** $f$ and $g$ are smooth, $f$ is Lipschitz in $x$. **S2** For $\tau > 0$ the density $p_\tau$ is positive, twice differentiable, and decays fast enough that boundary terms vanish. (If $p_\text{data}$ itself is not smooth, read "started from $p_\text{data}$" as started from $p_{\tau_0}$ with a small $\tau_0 > 0$.) **S3** For the uniqueness used in (b) and (c): the Fokker–Planck equations that occur have one solution for a given initial density (true, for example, if all drifts are Lipschitz with linear growth).

**Claim.** (a) $p_\tau$ obeys the Fokker–Planck equation $\partial_\tau p = -\nabla\cdot(fp) + \tfrac12g^2\nabla^2p$.
(b) The **probability-flow ODE** $\dfrac{dx}{d\tau} = f(x, \tau) - \tfrac12g(\tau)^2\,\nabla\log p_\tau(x)$, started from $p_\text{data}$, has the same marginal densities $p_\tau$ at every $\tau$.
(c) For every $\lambda \ge 0$ the process that runs backwards from $x(1) \sim p_1$,

$$dx = \Big[f - \tfrac{1 + \lambda^2}{2}\,g^2\,\nabla\log p_\tau\Big]d\tau + \lambda g\,d\bar w \qquad (d\tau < 0),$$

with $\bar w$ a Wiener process in backward time, has the marginals $p_\tau$ too. $\lambda = 1$ is the **reverse SDE**, $dx = [f - g^2\nabla\log p_\tau]d\tau + g\,d\bar w$; $\lambda = 0$ is the ODE of (b).

*Derivation.* (a) For a smooth $h$ with compact support, Itô's formula gives $dh = \big(f\cdot\nabla h + \tfrac12g^2\nabla^2h\big)d\tau + g\,\nabla h\cdot dw$. Take expectations; the last term has mean zero: $\int h\,\partial_\tau p = \int\big(f\cdot\nabla h + \tfrac12g^2\nabla^2h\big)p$. Integrate by parts, once and twice: $\int h\,\partial_\tau p = \int h\,\big[-\nabla\cdot(fp) + \tfrac12g^2\nabla^2p\big]$. This holds for all $h$.

(b) Since $\nabla p = p\,\nabla\log p$, the diffusion term is itself a transport term:

$$\tfrac12g^2\nabla^2p = \nabla\cdot\big(\tfrac12g^2\,p\,\nabla\log p\big) \quad\Rightarrow\quad \partial_\tau p = -\nabla\cdot\Big[\big(f - \tfrac12g^2\nabla\log p\big)\,p\Big].$$

This is the continuity equation of section 3 with velocity $f - \tfrac12g^2\nabla\log p_\tau$. The ODE and the SDE have the same initial density and the same equation, so by S3 the same $p_\tau$.

(c) Let $\tau' = 1 - \tau$ and $\hat p_{\tau'} = p_{1 - \tau'}$. The process of (c) moves forwards in $\tau'$ with drift $b = -f + \tfrac{1 + \lambda^2}{2}g^2\nabla\log p$ and diffusion $\lambda g$. By (a) its density $\rho$ obeys $\partial_{\tau'}\rho = -\nabla\cdot(b\rho) + \tfrac12\lambda^2g^2\nabla^2\rho$. Insert $\rho = \hat p$: the score part of $b$ contributes $-\tfrac{1 + \lambda^2}{2}g^2\nabla^2\hat p$, and the sum is $\nabla\cdot(f\hat p) - \tfrac12g^2\nabla^2\hat p = -\partial_\tau p$, which is $\partial_{\tau'}\hat p$. So $\hat p$ solves the equation of the process with the right initial density, and by S3 it is the density of the process. $\qquad\blacksquare$

**What it means.** The equality concerns the marginals at each time. Paths differ: the ODE is deterministic and invertible, which gives a density through section 3; the SDE is not. That the reverse SDE also reproduces the joint law of whole paths is a stronger theorem (Anderson) and is not shown here.

**The variance-preserving case.** $f = -\tfrac12\beta(\tau)x$, $g = \sqrt\beta$. Given $z$, $x(\tau)$ is normal with mean $\alpha_\tau z$, $\alpha_\tau = \exp\big(-\tfrac12\int_0^\tau\beta\big)$, and its variance obeys $\dot V = -\beta V + \beta$, $V(0) = 0$, so $\sigma_\tau^2 = 1 - \alpha_\tau^2$. The process only produces $x = \alpha_\tau z + \sigma_\tau\varepsilon$, so section 4 trains the score at every $\tau$ without simulating the SDE. Sampling starts from $\mathcal N(0, I)$ in place of $p_1$, which is an approximation as good as $\alpha_1$ is small.

**What the theorem protects.** It assumes the exact score. Let the data be $\mathcal N(0, 1)$, so that $p_\tau = \mathcal N(0, 1)$ for all $\tau$, and use $\gamma\,s$ in place of $s = -x$. With $B = \int_0^1\beta$ the sample variance becomes $e^{(1 - \gamma)B}$ for the ODE and approaches $1/(2\gamma - 1)$ for the SDE (if $\gamma > \tfrac12$). For $\gamma = 0.8$ and $B = 10.05$ the standard deviations are 2.73 and 1.29 instead of 1 (problem P5). In this example the noise of the SDE forgets old errors, and the ODE accumulates them.

## 6. Result 5: flow matching

A diffusion fixes a noising process and derives the velocity. Flow matching starts from any path of densities from noise to data.

**Assumptions.** **M1** For each $z$ (and each $y$, if there is a condition) a *conditional path* $p_t(x \mid z)$ with a velocity $u_t(x \mid z)$ that generates it: $\partial_tp_t(x \mid z) = -\nabla\cdot\big(p_t(x \mid z)\,u_t(x \mid z)\big)$. **M2** The marginal $p_t(x) = \int p_t(x \mid z)\,p_\text{data}(z)\,dz$ is positive, and integral and derivatives may be exchanged. **M3** $\mathbb E\lVert u_t(x \mid z)\rVert^2$ and $\mathbb E\lVert v_\phi(x, t)\rVert^2$ are finite.

Here: $x_t = tz + (1 - t)\varepsilon$, with $u_t(x_t \mid z) = \dot x_t = z - \varepsilon$.

**Claim.** (a) The marginal velocity $u_t(x) = \mathbb E\big[u_t(x_t \mid z) \mid x_t = x\big]$ generates $p_t(x)$.
(b) With $\mathcal L_\text{FM}(\phi) = \mathbb E_{t, x_t}\lVert v_\phi(x_t, t) - u_t(x_t)\rVert^2$ and $\mathcal L_\text{CFM}(\phi) = \mathbb E_{t, z, x_t}\lVert v_\phi(x_t, t) - u_t(x_t \mid z)\rVert^2$,

$$\mathcal L_\text{CFM}(\phi) = \mathcal L_\text{FM}(\phi) + C', \qquad C' = \mathbb E\operatorname{tr}\mathrm{Cov}\big[u_t(x_t \mid z) \mid x_t\big] .$$

*Derivation.* (a) Average M1 over $z$. The left side becomes $\partial_tp_t(x)$. On the right, $\int p_t(x \mid z)\,u_t(x \mid z)\,p_\text{data}(z)\,dz = p_t(x)\int u_t(x \mid z)\,p(z \mid x_t = x)\,dz = p_t(x)\,u_t(x)$, by Bayes' rule. So $\partial_tp_t = -\nabla\cdot(p_tu_t)$.

(b) Steps 2 to 4 of section 4, for each $t$, with $g = u_t(x_t \mid z)$ and $\bar g = u_t(x_t)$: $\mathbb E[g - \bar g \mid x_t] = 0$ by the definition of $u_t$, so the cross term with any function of $(x_t, t)$ vanishes. Average over $t$. $\qquad\blacksquare$

**What it means.** Training is plain regression on $z - \varepsilon$ with no ODE solver and no density; the solver is needed for sampling and for $\log q$. The result is the same theorem as in section 4: *a squared loss with a noisy but conditionally unbiased target has the minimiser of the loss with the clean target.* The conditional paths are straight; the marginal trajectories in general are not, because $u_t(x)$ averages over all $z$ compatible with $x$.

**The floor, in closed form.** For $z \sim \mathcal N(m, s_z^2)$ in one dimension, $x_t \sim \mathcal N(tm, V_t)$ with $V_t = t^2s_z^2 + (1 - t)^2$, and

$$u_t(x) = m + \frac{ts_z^2 - (1 - t)}{V_t}(x - tm), \qquad \mathbb V[z - \varepsilon \mid x_t] = \frac{s_z^2}{V_t}, \qquad C' = \int_0^1\frac{s_z^2}{V_t}\,dt = \frac{\pi s_z}{2} .$$

The velocity is the regression line of $z - \varepsilon$ on $x_t$: $\mathrm{Cov}(z - \varepsilon, x_t) = ts_z^2 - (1 - t)$. The residual variance is $s_z^2 + 1 - \mathrm{Cov}^2/V_t$, which simplifies to $s_z^2/V_t$, and the integral is elementary (arctangent).

> **Why?** Two networks reach conditional losses of 2.258 and 2.166. Explain why the ratio of these numbers says nothing about the ratio of their errors, and why the difference does say something.

## 7. Score and velocity are the same object

For any Gaussian path $x_t = \alpha z + \sigma\varepsilon$ with $\alpha, \sigma > 0$, the conditional velocity is $\dot\alpha z + \dot\sigma\varepsilon$. Eliminate $z = (x - \sigma\varepsilon)/\alpha$ and use $\mathbb E[\varepsilon \mid x_t = x] = -\sigma\,s(x, t)$ (section 4):

$$u_t(x) = \frac{\dot\alpha}{\alpha}\,x + \Big(\frac{\dot\alpha\,\sigma^2}{\alpha} - \sigma\dot\sigma\Big)\,s(x, t) .$$

For the variance-preserving path in $\tau$ this is $-\tfrac12\beta x - \tfrac12\beta s$, the probability-flow ODE of section 5. For the straight path it is $u_t(x) = x/t + \tfrac{1 - t}{t}\,s(x, t)$, $0 < t < 1$. Diffusion models and flow matching with Gaussian noise therefore learn the same function in different coordinates, with different weights on the noise levels. A trained $v_\phi$ gives a score, and with it the samplers of section 5.

## 8. Conditioning

Train on pairs $(z, y)$ and give $y$ to the network: $v_\phi(x, t, y)$. Apply section 6 for each fixed $y$ and average over $p(y)$. The loss is $\mathbb E_{p(y)}[\mathcal L_\text{FM}(\phi; y)] + C''$, and its minimiser generates $p(x \mid y)$ for almost every $y$ that occurs in training. Nothing but pairs from a simulator is needed. The guarantee has the limits found in Week 2.6: an average over the prior predictive, and a statement about the simulator.

## 9. Result 6: a smooth flow must leak between modes

**Assumptions.** **L1** $q$ is the density of $T(u)$, $u \sim \mathcal N(0, I)$, and $T$ is a homeomorphism with Lipschitz constant $L$. **L2** $A$ and $B$ are sets at distance $w > 0$ from each other; the rest of space is the gap. $0 < q(A) < 1$.

**Claim.** $\quad q(\text{gap}) \ge \Phi\big(\Phi^{-1}(q(A)) + w/L\big) - q(A).$

*Derivation.* Let $A' = T^{-1}(A)$, $B' = T^{-1}(B)$. For $a \in A'$, $b \in B'$: $w \le \lVert T(a) - T(b)\rVert \le L\lVert a - b\rVert$, so $B'$ is at distance at least $w/L$ from $A'$. Hence $B'$ lies outside the open neighbourhood $A'_{w/L}$. The Gaussian isoperimetric inequality (Borell; Sudakov and Tsirelson; quoted, not proved) says that among sets of given Gaussian measure half-spaces grow least, $P(A'_\eta) \ge \Phi\big(\Phi^{-1}(P(A')) + \eta\big)$. So $q(B) = P(B') \le 1 - \Phi\big(\Phi^{-1}(q(A)) + w/L\big)$, and $q(\text{gap}) = 1 - q(A) - q(B)$. $\qquad\blacksquare$

**What it means.** For small $w/L$ the leak is at least about $\varphi\big(\Phi^{-1}(q(A))\big)\,w/L$, with $\varphi$ the standard normal density. Splitting the base needs a steep map. The flow of a field with $\lVert\partial v/\partial x\rVert \le \Lambda$ has $L \le e^\Lambda$ (from $\dot J = AJ$), so moderate fields can be steep, but the steepness must sit exactly on the dividing line, where few training points lie.

**What the lab finds** (one target; one training run per network unless stated). The gap between the two illumination classes, $0.29 < r < 0.38$, has probability $2.7 \times 10^{-5}$ under the exact posterior. The density of a small network puts 4.9 % there (bound: 2.9 % at stretching 13.8), that of a larger one 0.17 %. The mean and standard deviation of $F$ are right to 2 % in both. The exact value would need $L \ge 14\,775$. Over five training runs of the small network the gap mass lies between 3.2 % and 5.2 %, whereas the tail probability $P(F > 1.9)$ lies between 0.4 and 3.0 times its true value. The leak is systematic; the tail error changes sign from run to run and would not be noticed in one of them. What to do:
- *Reweight.* The flow has a density, so its samples can be an importance proposal (Week 1.13) against prior times likelihood. The effective sample size was 67 % and 99 %, and the gap mass returned to order $10^{-5}$. This works for mass that is too much; a missed mode is not repaired and not reported.
- *Know what SBC sees.* A conditional network with 1 % stray draws on average, and 4.3 % at the observation of interest, passed SBC with 1000 replicates in all three test quantities. A share $\delta$ of draws below all others changes the lowest tenth of the ranks from 0.1 to $(0.1 - \delta)/(1 - \delta)$: 0.0909 for $\delta = 0.01$, a difference of about one standard error.
- *Give the model the discrete variable.* If the modes come from a class, infer the class and use one flow per class; the base is then a mixture and nothing has to be torn.

## 10. Worked example

The sunlit mode of the lab, $F = 1.500 \pm 0.126$, in units where the whole posterior of $F$ has mean 1.244 and standard deviation 0.313: $m = 0.820$, $s_z = 0.402$.

1. *Half way*, $t = 0.5$: $x_t$ has mean 0.410 and variance $0.25 \times 0.162 + 0.25 = 0.290$. The velocity at the mean is $m = 0.820$. Its slope is $(0.5 \times 0.162 - 0.5)/0.290 = -1.44$: trajectories converge.
2. *The density.* The divergence of $u_t$ is that slope, which is $\tfrac12\,d\log V_t/dt$. Its integral is $\tfrac12\log(V_1/V_0) = \log s_z = -0.910$. Section 3 then gives a density at $x_1$ that is $1/s_z = 2.49$ times the base density at $x_0$, as Result 1 requires for a linear map with slope $s_z$.
3. *The loss.* The floor is $\pi \times 0.402/2 = 0.632$. A network with conditional loss 0.642 has an rms velocity error of $\sqrt{0.010} = 0.10$.
4. *Denoising.* With $\sigma = 0.3$ and $\alpha = 1$: $C = \tfrac12 \times 0.162/\big(0.09 \times (0.162 + 0.09)\big) = 3.57$.

## 11. What breaks, and common misconceptions

| Assumption | If it fails |
|---|---|
| V2, C1: a bijection | dimensions cannot be added or removed; data on a lower-dimensional surface have no density, and $\log q$ can grow without limit in training |
| D1, $\sigma > 0$ | without noise the target $-\varepsilon/\sigma$ diverges and the score may not exist |
| Exact score (section 5) | SDE and ODE sample different densities; neither is the target |
| Enough solver steps | the samples and the evaluated density belong to different maps; test the integrator on a known field first |
| Bounded steepness (section 9) | mass between modes; do not read isolated intermediate samples as physics |
| $p_1 \approx \mathcal N(0, I)$ | the sampler starts from the wrong density; negligible if $\alpha_1$ is small |
| Training pairs cover $y_o$ | the conditional density is an extrapolation (Week 2.6) |

1. *"The loss is not near zero, so the model is bad."* The floor is a property of the data and the path.
2. *"The density integrates to one, so it is right."* Normalisation holds for any field, trained or not.
3. *"The probability-flow ODE gives the same samples as the SDE."* The same marginals, with an exact score.
4. *"Flow matching learns straight trajectories."* The conditional paths are straight. The marginal ones in general are not.
5. *"The samples look right, so the tails are right."* Few training points lie there. Check a tail probability against a reference, or reweight.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Change of variables | $\log p_x = \log p_u - \log\lvert\det J_T\rvert$ | V1, V2 |
| Instantaneous form | $d\log p_t(x_t)/dt = -\nabla\cdot v$; continuity equation | C1, C2 |
| Denoising | $J_\text D = J_\text E + C$; score $= -\mathbb E[\varepsilon \mid x]/\sigma$ | D1, D2 |
| Reverse family | drift $f - \tfrac{1 + \lambda^2}{2}g^2s$, diffusion $\lambda g$, same marginals | S1–S3, exact score |
| Flow matching | $\mathcal L_\text{CFM} = \mathcal L_\text{FM} + C'$; $u_t(x) = \mathbb E[z - \varepsilon \mid x_t = x]$ | M1–M3 |
| Dictionary | $u = \tfrac{\dot\alpha}{\alpha}x + \big(\tfrac{\dot\alpha\sigma^2}{\alpha} - \sigma\dot\sigma\big)s$ | Gaussian path |
| Leak | $q(\text{gap}) \ge \Phi(\Phi^{-1}(q_A) + w/L) - q_A$ | L1, L2 |

- Flows and the change of variables, coupling layers, continuous flows: Papamakarios et al., arXiv:1912.02762.
- SDEs, reverse SDE, probability-flow ODE: Song et al., arXiv:2011.13456. The equivalence of section 4 is due to Vincent, Neural Computation 23 (2011).
- Flow matching: Lipman et al., arXiv:2210.02747; both views in one notation: Holderrieth & Erives, arXiv:2506.02070.
- Rank checks: Week 2.6. Importance weights: Week 1.13. Next: Week 3.11, *Generative models as posterior samplers*.
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder.
