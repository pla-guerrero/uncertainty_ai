# Week 5.6 — Stochastic MPC and safety

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 11. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W. Poses follow Week 5.1, section 2: $T = (R, \mathbf p)$ takes body to world, world axes east–north–up, body $z$ up, errors on the right.

Additional symbols: $V$ a control sequence written as one vector, $U$ a planned sequence, $\varepsilon = V - U$; $S(V)$ the cost of flying $V$; $\Sigma$ the covariance of the sampling noise; $\lambda$ the temperature; $\delta$ the allowed probability of violating a constraint, $\kappa$ a margin factor; $h(\mathbf x)$ a barrier function, $\mathcal C = \{h \ge 0\}$ the safe set; $\gamma, k_1, k_2$ gains (1/s); $T_s$ the sampling period; $\mathbf d$ the **residual**, the part of the acceleration that the model does not contain; $\alpha$ the miscoverage of a conformal margin.

**All vehicles, winds and margins here are teaching values. The lab is a simulation for learning, and no result of it is evidence that a controller is safe to fly.**

## 1. The problem

The earlier weeks of this block attach uncertainty to poses and maps. This week acts on it: choose controls so that the vehicle does its task, and keep the probability of entering a forbidden region below a stated number. Three layers are used. A **planner** optimises the task over a horizon (section 2). A **margin** turns an uncertain constraint into a certain one (section 3). A **filter** checks each command at the last moment (section 4). Each layer comes with a nominal rate or a guarantee under assumptions; sections 5 and 6 ask what remains of them when the residual is learned and the loop is closed.

## 2. Result 1: the MPPI weights

**Assumptions.** **M1** Before any planning the controls are distributed as $p = \mathcal N(0, \Sigma)$, $\Sigma$ invertible. **M2** $S \ge 0$ is measurable and finite with positive probability under $p$; $\lambda > 0$. **M3** The expectation of $V$ under $q^\ast$ below exists.

**Claim 1 (duality).** For every density $q$ that is zero where $p$ is zero,

$$\mathbb E_q[S] + \lambda\,\mathrm{KL}(q\,\|\,p) \ \ge\ \mathcal F := -\lambda\log\mathbb E_p\big[e^{-S/\lambda}\big], \qquad \text{with equality for } q^\ast = \frac{e^{-S/\lambda}\,p}{\mathbb E_p[e^{-S/\lambda}]} .$$

*Derivation.* By definition $S = -\lambda\log(q^\ast/p) + \mathcal F$ wherever $S$ is finite. (If $q$ puts mass where $S = \infty$, the left side is infinite.) Insert this:

$$\mathbb E_q[S] + \lambda\,\mathbb E_q\Big[\log\frac qp\Big] = \mathcal F + \lambda\,\mathbb E_q\Big[\log\frac qp - \log\frac{q^\ast}p\Big] = \mathcal F + \lambda\,\mathrm{KL}(q\,\|\,q^\ast),$$

and the last divergence is non-negative and zero only for $q = q^\ast$. $\qquad\blacksquare$

$\mathcal F$ is a **free energy**: expected cost plus temperature times a divergence. This is the Donsker–Varadhan formula of Week 2.7 with $-S/\lambda$ as the function: $q^\ast$ is a Gibbs posterior with prior $p$, loss $S$ and learning rate $1/\lambda$.

**Claim 2 (the control).** Among the normal densities $q_U = \mathcal N(U, \Sigma)$, the one closest to $q^\ast$ in $\mathrm{KL}(q^\ast\|\,q_U)$ has $U^\ast = \mathbb E_{q^\ast}[V]$. With samples $V_k = \hat U + \varepsilon_k$, $\varepsilon_k \sim \mathcal N(0, \Sigma)$, drawn around any plan $\hat U$, it is estimated by

$$U^\ast \approx \hat U + \sum_k w_k\varepsilon_k, \qquad w_k = \frac{e^{-c_k/\lambda}}{\sum_je^{-c_j/\lambda}}, \qquad c_k = S(V_k) + \lambda\,\hat U^\top\Sigma^{-1}\varepsilon_k .$$

*Derivation.* $\mathrm{KL}(q^\ast\|\,q_U) = \text{const} + \tfrac12\mathbb E_{q^\ast}\big[(V - U)^\top\Sigma^{-1}(V - U)\big]$; the gradient in $U$ vanishes at $U = \mathbb E_{q^\ast}[V]$, and the function is convex. The samples come from $q_{\hat U}$, not from $q^\ast$, so they carry importance weights $q^\ast/q_{\hat U} \propto e^{-S/\lambda}\,p/q_{\hat U}$. With $V = \hat U + \varepsilon$,

$$\log\frac{p(V)}{q_{\hat U}(V)} = -\tfrac12(\hat U + \varepsilon)^\top\Sigma^{-1}(\hat U + \varepsilon) + \tfrac12\varepsilon^\top\Sigma^{-1}\varepsilon = -\tfrac12\hat U^\top\Sigma^{-1}\hat U - \hat U^\top\Sigma^{-1}\varepsilon .$$

The first term is the same for all samples and cancels when the weights are normalised. $\qquad\blacksquare$

**Reading it.**

- **Model predictive path integral control** (MPPI) applies the first control, shifts the plan by one step, uses it as the next $\hat U$, and samples again. No gradient of the cost or the dynamics is needed: collisions may enter $S$ as a jump.
- The divergence of $q_U$ from $p$ is $\tfrac12U^\top\Sigma^{-1}U$. The choice of $\Sigma$ and $\lambda$ therefore *is* a control cost of weight $\lambda\Sigma^{-1}$, whether or not one was intended.
- $\lambda \to 0$ puts all weight on the best sample; large $\lambda$ returns the mean of $p$. The **effective sample size** $1/\sum_kw_k^2$ says how many samples carry the plan.
- The estimate is a self-normalised importance-sampling mean: consistent, biased at finite $K$, and random. In the loop, this randomness is a disturbance of its own.
- $S$ is evaluated on a model. MPPI handles the constraint as a cost and states no probability.

> **Why?** Leaving out the term $\lambda\,\hat U^\top\Sigma^{-1}\varepsilon_k$ is a common error and the vehicle still flies. What is then being optimised, and how would you notice?

## 3. Result 2: tightening a linear chance constraint

Required: $P(\mathbf a^\top\mathbf x \le b) \ge 1 - \delta$, $0 < \delta < 1$. **Assumptions.** **T1** $\mathbf x$ has mean $\boldsymbol\mu$ and covariance $P$, both known; $\sigma^2 = \mathbf a^\top P\mathbf a > 0$. **T2** $\mathbf a^\top\mathbf x$ is normal.

**Claim.** (a) Under T1 and T2 the constraint holds if and only if $\mathbf a^\top\boldsymbol\mu \le b - \Phi^{-1}(1 - \delta)\,\sigma$. (b) Under T1 alone it holds for every distribution with these two moments if $\mathbf a^\top\boldsymbol\mu \le b - \sqrt{(1 - \delta)/\delta}\;\sigma$, and no smaller factor has this property.

*Derivation.* (a) $P(\mathbf a^\top\mathbf x \le b) = \Phi\big((b - \mathbf a^\top\boldsymbol\mu)/\sigma\big)$, and $\Phi$ is increasing.

(b) Let $Y = \mathbf a^\top\mathbf x - \mathbf a^\top\boldsymbol\mu$, mean 0 and variance $\sigma^2$, and $t > 0$. For any $s \ge 0$, $Y \ge t$ implies $(Y + s)^2 \ge (t + s)^2$, so by Markov's inequality

$$P(Y \ge t) \le \frac{\mathbb E(Y + s)^2}{(t + s)^2} = \frac{\sigma^2 + s^2}{(t + s)^2} .$$

The right side is smallest at $s = \sigma^2/t$, where it equals $\sigma^2/(\sigma^2 + t^2)$: **Cantelli's inequality**. It is at most $\delta$ if and only if $t \ge \sigma\sqrt{(1 - \delta)/\delta}$; put $t = b - \mathbf a^\top\boldsymbol\mu$. For the last statement, let $Y = \kappa\sigma$ with probability $1/(1 + \kappa^2)$ and $-\sigma/\kappa$ otherwise. This has mean 0 and variance $\sigma^2$, and $P(Y \ge \kappa\sigma) = 1/(1 + \kappa^2)$, which exceeds $\delta$ for every $\kappa < \sqrt{(1 - \delta)/\delta}$. Given a smaller margin factor $\kappa'$, choose $\kappa$ between $\kappa'$ and that root: this distribution violates the margin $\kappa'\sigma$ with probability above $\delta$. $\qquad\blacksquare$

| $\delta$ | Gaussian $\kappa$ | Cantelli $\kappa$ | ratio | largest violation of the Gaussian margin, any shape |
|---|---|---|---|---|
| 0.10 | 1.282 | 3.000 | 2.3 | 0.378 |
| 0.05 | 1.645 | 4.359 | 2.7 | 0.270 |
| 0.01 | 2.326 | 9.950 | 4.3 | 0.156 |

- The last column is $1/(1 + \kappa^2)$ at the Gaussian $\kappa$. The price of not knowing the shape grows as $\delta$ falls: $\kappa \approx 1/\sqrt\delta$ against $\approx\sqrt{2\log(1/\delta)}$.
- Shapes between: with unit variance, a shifted exponential violates the 5 % Gaussian margin in 7.1 % of cases and the 1 % margin in 3.6 %. Student-$t_3$ violates the first in 3.2 % and the second in 1.4 %. Agreement at one level says little about another.
- **Both need the right mean and variance.** Neither protects against a biased mean. An error $\beta\sigma$ of the mean turns the Gaussian rate into $1 - \Phi(\kappa - \beta)$: for $\kappa = 1.645$, $\beta = 1$, 26 %.
- **The constraint is for one instant.** For $N$ instants, $P(\text{any violated}) \le \sum_tP(\text{violated at } t)$ (Boole), so $\delta/N$ each is enough, whatever the dependence. For $N = 70$ and $\delta = 0.10$ this gives $\kappa = 2.98$ (Gaussian) and 26.4 (Cantelli).

## 4. Result 3: barrier functions and the safety filter

Dynamics $\dot{\mathbf x} = f(\mathbf x) + g(\mathbf x)\mathbf u$; $h$ continuously differentiable.

**Claim 1 (forward invariance).** Let $\mathbf x(t)$ be a solution of the closed loop, and let $\dot h \ge -\gamma h$ hold along it at all times, $\gamma > 0$. Then $h(0) \ge 0$ implies $h(t) \ge 0$ for as long as the solution exists.

*Derivation.* $\frac{d}{dt}\big(e^{\gamma t}h\big) = e^{\gamma t}(\dot h + \gamma h) \ge 0$, so $h(t) \ge e^{-\gamma t}h(0) \ge 0$. $\qquad\blacksquare$

The same holds with $\dot h \ge -\alpha(h)$ for any strictly increasing $\alpha$ with $\alpha(0) = 0$: if $h(t_1) < 0$, let $t_0$ be the last time before $t_1$ with $h = 0$; on $(t_0, t_1]$ $h < 0$, hence $\dot h \ge -\alpha(h) > 0$, and $h$ would rise from 0 to a negative value. The condition limits the speed of approach in proportion to the distance left. At the boundary it says only "do not go out". A **control barrier function** is an $h$ for which every $\mathbf x$ has an admissible $\mathbf u$ that satisfies it.

**Claim 2 (one-constraint filter).** With $\dot h = L_fh + L_gh\,\mathbf u$ the condition is linear in $\mathbf u$: $\mathbf a^\top\mathbf u \ge c$, $\mathbf a = (L_gh)^\top$, $c = -L_fh - \gamma h$. If $\mathbf a \ne 0$ and $\mathbf u$ is otherwise unconstrained, the minimiser of $\tfrac12\lVert\mathbf u - \mathbf u_0\rVert^2$ is

$$\mathbf u^\ast = \mathbf u_0 + \frac{\max(0,\ c - \mathbf a^\top\mathbf u_0)}{\lVert\mathbf a\rVert^2}\,\mathbf a .$$

*Derivation.* The problem is convex with a linear constraint, so the Karush–Kuhn–Tucker conditions are necessary and sufficient: $\mathbf u - \mathbf u_0 = \eta\mathbf a$, $\eta \ge 0$, $\mathbf a^\top\mathbf u \ge c$, $\eta(\mathbf a^\top\mathbf u - c) = 0$. If $\mathbf a^\top\mathbf u_0 \ge c$, $\eta = 0$ satisfies them. Otherwise the constraint is active, and $\mathbf a^\top\mathbf u_0 + \eta\lVert\mathbf a\rVert^2 = c$ gives $\eta = (c - \mathbf a^\top\mathbf u_0)/\lVert\mathbf a\rVert^2 > 0$. $\qquad\blacksquare$

**Position constraints.** For $\ddot{\mathbf p} = \mathbf u$ and $h(\mathbf p)$, $\dot h$ does not contain $\mathbf u$. Define $\psi = \dot h + k_1h$ and impose $\dot\psi + k_2\psi \ge 0$. Claim 1 applied to $\psi$ and then to $h$: if $\psi(0) \ge 0$ and $h(0) \ge 0$, both stay non-negative. The safe set is now smaller: a vehicle with $h > 0$ that is too fast is outside it. For a keep-out circle, $h = \lVert\mathbf p\rVert - R_0$ and $\mathbf n = \mathbf p/\lVert\mathbf p\rVert$,

$$\mathbf n^\top\ddot{\mathbf p} \ \ge\ c = -\frac{\lVert\mathbf v\rVert^2 - \dot h^2}{\lVert\mathbf p\rVert} - (k_1 + k_2)\dot h - k_1k_2h .$$

**What fails.**

- **Sampling.** The proof needs the condition at every instant; a computer imposes it every $T_s$. For $\dot x = u$, $h = x$ and an active filter, $x \to (1 - \gamma T_s)x$: the sign flips for $\gamma T_s > 1$, and the iteration diverges for $\gamma T_s > 2$. A condition on the sampled state itself, $h_{k+1} \ge (1 - \gamma T_s)h_k$ with $0 < \gamma T_s \le 1$, keeps $h_k \ge 0$ at the samples by induction, but is in general not linear in $\mathbf u$ and is silent between samples.
- **Model error.** Let the true condition hold only up to an error, $\dot\psi + k_2\psi \ge -\epsilon$ at all times with $\epsilon \ge 0$. Then $\psi + \epsilon/k_2$ obeys Claim 1, so $\psi \ge -\epsilon/k_2$, and once more $h \ge -\epsilon/(k_1k_2)$, if both hold at the start. The set degrades gracefully, and the bound is attained at rest under a constant error.
- **Input limits.** If $c/\lVert\mathbf a\rVert$ exceeds the largest admissible $\lVert\mathbf u\rVert$, no admissible control satisfies the condition and the guarantee is gone. Checking this over the set is the hard part of certifying a barrier function.

## 5. Learned residuals

Write $\ddot{\mathbf p} = \mathbf u + \mathbf d$ and learn $\mathbf d$ from flights, with a predictive mean and standard deviation, for instance a Gaussian process (Week 2.1). With $\mu$ and $s$ the predicted mean and standard deviation of $\mathbf n^\top\mathbf d$, section 3 turns the barrier condition into $\mathbf n^\top\mathbf u \ge c - \mu + \kappa s$. This filter has a *nominal* rate $\delta$ per step. Three things separate it from the real one.

1. **Dependence.** The wind of a flight is shared by all its steps. Fitting 300 steps as independent overstates the information, and the error of the mean does not average out within a flight.
2. **Tails** at the level $\delta$, not near the centre.
3. **Data from another controller.** Positions in flight data are results, not settings. In the lab the wind pushes vehicles towards the mast, so the data contain large clearances mainly for calm flights, and the model learns that it is calm farther out. This is confounding. The predictive variance is small there, because there are data there.

> **Why?** The predicted standard deviation of the learned residual (0.38 m/s²) is not much smaller than the spread of the wind's push in the training flights (0.47 m/s²). Yet in the lab it removes almost all entries into the circle. Where does the benefit come from?

## 6. Result 4: the unit of a conformal margin, and closing the loop

Let flight $i$ produce scores $s_{i1}, \dots, s_{iN}$, here $s = (\mu - \mathbf n^\top\mathbf d)/s_\text{pred}$: positive when the vehicle is pushed towards the mast more than predicted.

**Assumptions.** **X1** Flights $1, \dots, n + 1$ are exchangeable: same controller, vehicle and distribution of conditions. **X2** The predictor and the score were fixed without these flights.

**Claim.** With $M_i = \max_ts_{it}$, $k = \lceil(n + 1)(1 - \alpha)\rceil \le n$ and $\hat q = M_{(k)}$, $P(s_{n+1,t} \le \hat q \text{ for all } t) \ge 1 - \alpha$.

*Derivation.* The event is $M_{n+1} \le \hat q$. $M_i$ is one fixed function of flight $i$, so by X1 and X2 $M_1, \dots, M_{n+1}$ are exchangeable, and the quantile lemma (Week 2.11) gives $P(M_{n+1} \le M_{(k)}) \ge k/(n + 1) \ge 1 - \alpha$. Dependence within a flight plays no role. $\qquad\blacksquare$

**Why not the steps.** The $nN$ steps together with one step of the next flight are not exchangeable: steps of one flight share a wind, and a permutation across flights changes the joint distribution. The pooled quantile still covers about $1 - \alpha$ of *steps* on average when there are many flights, but the promise needed is for flights. In lab A4 a 90 % step margin covers 59 % of flights, and scatters over calibration sets as if there were 400 scores, not 14 000. This is the prompt with many claims of Week 4.11: the guarantee is for the unit that is exchangeable.

**What closing the loop does.** The scores were recorded with margin 0. Installing $\hat q$ changes the commands, hence the positions, hence the residuals and the predictions. Flight $n + 1$ comes from *another distribution* than flights 1 to $n$: X1 fails, by our own action. For independent flights the loss is at most the total variation distance between the two distributions of $M$ (Week 4.11, section 3), which nobody knows beforehand, and the direction of the change is not known either. In the lab a 10 % margin is exceeded in 44 % of flights: the margin moves the vehicle outwards, where the confounded model underestimates the wind.

**What is valid.**

- Scores that do not depend on the control. Lindemann et al. plan among moving obstacles whose motion is assumed not to react to the vehicle; the prediction errors then keep their distribution.
- **Freeze, then certify.** Iterate the margin as a design tool, fix the controller, fly *new* flights, and apply the claim, or a binomial interval, to them. The statement concerns this controller under these conditions. With no violation in $n$ independent flights the one-sided 95 % upper bound on the rate is $1 - 0.05^{1/n} \approx 3/n$: 1.0 % for 300 flights.

## 7. Worked example

Mast at the origin, $R_0 = 1$ m, $k_1 = k_2 = 2$ s⁻¹; vehicle at $\mathbf p = (-0.9, 1.2)$ m, $\mathbf v = (2, 0)$ m/s, plan $\mathbf u_0 = 0$.

1. $\lVert\mathbf p\rVert = 1.5$, $\mathbf n = (-0.6, 0.8)$, $h = 0.5$, $\dot h = -1.2$; $\psi = -1.2 + 1.0 = -0.2$. The state is already outside the set that Claim 1 protects: too fast for its distance. The filter still gives the best correction.
2. $c = -2.56/1.5 + 4 \times 1.2 - 4 \times 0.5 = 1.09$ m/s². Filter without residual: $\mathbf u = 1.09\,\mathbf n = (-0.66, 0.87)$ m/s².
3. Residual: mean $(0, -0.8)$ m/s², standard deviation 0.38 in every direction. $\mu = -0.64$; the bound becomes $1.09 + 0.64 = 1.73$ with the mean alone, 2.36 with the Gaussian margin at 5 %, 3.39 with Cantelli's.
4. The thrust axis $R\mathbf e_z$ must point along $(\mathbf u, 9.81)$: tilts of 10.0°, 13.5° and 19.1°. The margin is paid in tilt, and a camera looking down looks elsewhere.
5. If the residual is underestimated by 0.5 m/s² for long, the clearance lost is at most $0.5/4 = 0.125$ m.

## 8. The lab in one table

300 flights per controller. Nominal: 0.05 per step for the Gaussian and Cantelli margins, 0.10 per flight for the conformal one. An **exceedance** is a step whose score is above the margin.

| Controller | $\kappa$ | steps | flights | flights entering the circle, 95 % interval |
|---|---|---|---|---|
| planner only | – | – | – | 0.630 [0.573, 0.685] |
| filter, no residual | – | – | – | 0.407 [0.351, 0.465] |
| filter and learned mean | 0 | 0.787 | 1.000 | 0.017 [0.005, 0.038] |
| Gaussian | 1.64 | 0.224 | 0.890 | 0.003 [0.000, 0.018] |
| Cantelli | 4.36 | 0.005 | 0.077 | 0.000 [0.000, 0.012] |
| conformal, from $\kappa = 0$ | 3.07 | 0.050 | 0.440 | 0.000 [0.000, 0.012] |
| third margin, frozen, new flights | 4.31 | – | 0.097 | 0.000 [0.000, 0.012] |

Exceedance is a statement about the error model, entry about the mission. They differ because the barrier condition has slack behind it (section 4). The interval for steps must be found by resampling flights.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| M1–M3, good model in $S$ | The plan is optimal for another vehicle; few effective samples make it erratic |
| T1, known moments | Neither margin keeps its rate; a biased mean is the worst offender in the lab |
| T2, normal tails | Error grows as $\delta$ falls; up to 27 % instead of 5 % |
| Condition at every instant | $\gamma T_s$ small enough, or a margin for the motion between samples |
| Exact model in the filter | Penetration up to $\epsilon/(k_1k_2)$ |
| X1, same closed loop | No guarantee; recalibrate on the frozen controller |

## 10. Common misconceptions

1. *"The constraint is violated in at most 5 % of flights."* The tightening is per instant; per flight the rate can be many times larger.
2. *"Cantelli is assumption-free."* It assumes the mean and the variance.
3. *"A barrier function guarantees safety."* For the model, in continuous time, with admissible controls and a start inside the set.
4. *"300 flights of 70 steps are 21 000 calibration points."* They are 300.
5. *"Conformal margins remain valid because they make no distributional assumption."* They assume the same distribution, and the controller is part of it.
6. *"No violation in the simulation, so it is safe."* It bounds a rate, in the simulator.

## 11. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Duality | $\mathbb E_qS + \lambda\mathrm{KL}(q\|p) \ge -\lambda\log\mathbb E_pe^{-S/\lambda}$, equality at $q^\ast \propto pe^{-S/\lambda}$ | $q \ll p$ |
| MPPI | $w_k \propto \exp\big(-[S(V_k) + \lambda\hat U^\top\Sigma^{-1}\varepsilon_k]/\lambda\big)$ | normal sampling, same $\Sigma$ |
| Tightening | $\kappa = \Phi^{-1}(1 - \delta)$ or $\sqrt{(1 - \delta)/\delta}$ | moments known; normal for the first |
| Invariance | $\dot h \ge -\gamma h \Rightarrow h(t) \ge e^{-\gamma t}h(0)$ | every instant, true dynamics |
| Filter | $\mathbf u_0 + \max(0, c - \mathbf a^\top\mathbf u_0)\,\mathbf a/\lVert\mathbf a\rVert^2$ | one constraint, no input limits |
| Error bound | $h \ge -\epsilon/(k_1k_2)$ | shortfall at most $\epsilon$, good start |
| Trajectory margin | $P(\max_ts_t \le \hat q) \ge 1 - \alpha$ | exchangeable flights, same controller |

- MPPI: Williams et al., *Information theoretic MPC* (arXiv:1707.02342). Sampling-based and receding-horizon control: Tedrake, *Underactuated Robotics*.
- Barrier functions and the quadratic-programme filter: Ames et al. (arXiv:1903.11199). Learning with safety constraints: Brunke et al. (arXiv:2108.06266).
- Chance constraints: Boyd & Vandenberghe, *Convex Optimization*, chapter 4; the moment-based factor: Calafiore & El Ghaoui, Journal of Optimization Theory and Applications 130 (2006).
- Conformal prediction for planning: Lindemann et al. (arXiv:2210.10254, arXiv:2409.00536).
- Numbers of this week: `tests/test_solutions.py`, and `tests/test_lab.py` for those marked as lab results.
