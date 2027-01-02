# Week 4.8 — Causal and counterfactual explanation

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $V_1, \dots, V_n$ variables of a causal model, $U_i$ their noises, $\mathrm{pa}_i$ the parents of $V_i$ in the graph; $do(w)$ an intervention that sets $W$ to $w$; $S$ canopy structure; $\varphi$ relative fluorescence yield; $\delta$ relative error of the band depth used in the retrieval, $\hat d = d(1 + \delta)$; $k(\delta)$ the sensitivity of the retrieved $\hat F$ to reflectance. In section 6, $\mathbf s$ are sources, $\mathbf x$ observations, $\mathbf z$ recovered components.

## 1. The problem

"Why is $F$ low here?" can ask for a property of the predictor (Weeks 4.1 to 4.3), or for what would have happened had something been different. The second needs a model of what moves what. This week sets up that model, derives what it allows one to compute from data, and shows two limits: causes cannot be recovered from independence alone, and explanations of a predictor do not become statements about the world by being phrased as counterfactuals. The graph of the case study (section 8) is an **illustrative assumption** with assumed coefficients, not a finding about plants.

## 2. Structural causal models and three rungs

A **structural causal model** (SCM) is a set of assignments $V_i := f_i(\mathrm{pa}_i, U_i)$ along an acyclic graph, with independent noises $U_i$. Independence of the noises says that every common cause of two variables is in the graph. The assignment sign matters: an intervention $do(W = w)$ replaces the line of $W$ by $W := w$ and leaves all others as they are (**modularity**).

| Rung | Question | Quantity | Needs |
|---|---|---|---|
| 1 Association | What do I expect of patches seen to be stressed? | $P(y \mid w)$ | data |
| 2 Intervention | What happens if I stress patches? | $P(y \mid do(w))$ | data and graph, or an experiment |
| 3 Counterfactual | What would *this* stressed patch have given without stress? | $P(Y_{w'} \mid w, y)$ | data, graph and the functions $f_i$ |

**Rung 2 does not determine rung 3.** Let $W$ and $U$ be independent fair coins. $Y := U$ and $Y := W \oplus U$ (exclusive or) both give $P(Y = 1 \mid do(w)) = \tfrac12$ for each $w$. A unit with $W = 0$, $Y = 1$ has $U = 1$ in both. Under $W = 1$ the first model says $Y = 1$ and the second $Y = 0$. No experiment that sees each unit under one value of $W$ separates them.

## 3. Result 1: back-door adjustment from the truncated factorisation

**Assumptions.** **C1** An acyclic SCM with independent noises, so that $P(v_1, \dots, v_n) = \prod_i P(v_i \mid \mathrm{pa}_i)$, and modularity. **C2** (back-door criterion) The set $Z$ contains no descendant of $W$ and blocks every path between $W$ and $Y$ that starts with an arrow into $W$. **C3** (positivity) $P(w \mid t, z) > 0$ for all values $t$ of the parents of $W$ and $z$ of $Z$ that occur.

**Claim.** (a) $P(v \mid do(w)) = \prod_{V_i \ne W}P(v_i \mid \mathrm{pa}_i)$ for $v$ consistent with $W = w$, and 0 otherwise. (b) With $T = \mathrm{pa}_W$: $P(y \mid do(w)) = \sum_tP(y \mid w, t)\,P(t)$. (c) $P(y \mid do(w)) = \sum_zP(y \mid w, z)\,P(z)$.

*Derivation.* (a) The intervention replaces the factor $P(w \mid t)$ by an indicator and, by modularity, changes no other factor.

(b) Divide and multiply by the missing factor: $P(v \mid do(w)) = P(v)/P(w \mid t) = P(v \mid w, t)\,P(t)$ for $v$ consistent with $w$. Sum over everything except $Y$ and $T$.

(c) Insert $z$ into (b): $P(y \mid do(w)) = \sum_t\sum_zP(y \mid w, t, z)\,P(z \mid w, t)\,P(t)$. Two independences finish the proof.
*First*, $Z \perp W \mid T$: given its parents, a variable is independent of its non-descendants. So $P(z \mid w, t) = P(z \mid t)$.
*Second*, $Y \perp T \mid W, Z$. Suppose a path from some $T_0 \in T$, $T_0 \notin Z$, to $Y$ were open given $\{W, Z\}$. Follow it from $Y$ until the first node $C$ whose openness needs conditioning on $W$: either $C = W$, entered through an arrow, or a collider $C$ with a directed path to $W$ that avoids $Z$. In the second case continue along that directed path to $W$; $C$ is then no collider, and it is not in $Z$. If no such node exists, go on to $T_0$ and take the arrow $T_0 \to W$. Each time the result is a route from $Y$ to $W$ that ends with an arrow into $W$ and is open given $Z$ alone, which C2 excludes. (A route that visits a node twice can be shortened to an open path; this is a standard lemma on d-separation.)
Hence $P(y \mid do(w)) = \sum_zP(y \mid w, z)\sum_tP(z \mid t)P(t) = \sum_zP(y \mid w, z)\,P(z)$. $\qquad\blacksquare$

**Reading it.** Compare with $P(y \mid w) = \sum_zP(y \mid w, z)\,P(z \mid w)$: the two differ in one place, the weights of the strata. Adjustment asks for the outcome in each stratum at the population's shares. The criterion is sufficient, not necessary. Whether C1 and C2 hold cannot be read from the data that are to be adjusted.

> **Why?** A colleague adjusts for every variable in the table "to be safe". Give two kinds of variable for which this does harm, and the part of Result 1 that fails for each.

## 4. Result 2: a linear-Gaussian counterfactual

For a fully observed unit: **abduction** (find the unit's noises), **action** (replace the equation of $W$), **prediction** (recompute with the same noises).

**Claim.** Let $\mathbf v = \mathbf c + B\mathbf v + \mathbf u$ with $B$ strictly lower triangular. If $V_i$ is changed from its observed value by $a$ and $\mathbf u$ is kept, then $\Delta\mathbf v = a\,(I - B)^{-1}\mathbf e_i$, the same for every unit.

*Derivation.* Non-descendants of $V_i$, its parents among them, do not change. Every other row $j \ne i$ keeps its equation and its $u_j$: $\Delta v_j = \sum_kB_{jk}\Delta v_k$. Row $i$ has $\Delta v_i = a$ and $\sum_kB_{ik}\Delta v_k = 0$. Together $(I - B)\Delta\mathbf v = a\,\mathbf e_i$, and $I - B$ has unit diagonal, so it is invertible. $\qquad\blacksquare$

In this class the noises cancel in differences and matter for levels. If only part of the unit is observed, abduction gives a distribution of $\mathbf u$ (Gaussian conditioning, Week 1.9), and the counterfactual level inherits its width (problem P3).

## 5. Worked example: one patch on three rungs

Dryness $Z$, stress index $W$, reflectance $R$, retrieved $\hat F$ (assumed coefficients; $-2.56$ is $k$ for a 1 % depth error, section 8):

$$Z = U_Z,\quad W = 0.8Z + U_W,\quad R = 0.40 - 0.03W + U_R,\quad \hat F = 1.5 - 0.05Z - 0.15W - 2.56R + U_F,$$

standard deviations of the noises $1, 0.6, 0.02, 0.05$, hence $\mathbb V[W] = 1$.

- **Rung 2.** The total effect per unit of $W$ is $-0.15 + (-2.56)(-0.03) = -0.0732$. $\mathbb E[\hat F \mid do(W = 1)] = 1.5 - 0.15 - 2.56 \times 0.37 = 0.4028$; under $do(W = 0)$ it is 0.476.
- **Rung 1.** $\mathbb E[Z \mid W = 1] = 0.8$, so $\mathbb E[\hat F \mid W = 1] = 0.4028 - 0.04 = 0.3628$. The observational slope is $-0.0732 - 0.04 = -0.1132$.
- **Rung 3.** A patch has $(Z, W, R, \hat F) = (1, 1, 0.36, 0.45)$. *Abduction*: $U_R = 0.36 - 0.37 = -0.01$; the equation predicts $\hat F = 0.3784$, so $U_F = 0.0716$. *Action*: $W := 0$. *Prediction*: $R' = 0.40 - 0.01 = 0.39$, $\hat F' = 1.5 - 0.05 - 2.56 \times 0.39 + 0.0716 = 0.5232$.

The patch's own effect is $0.45 - 0.5232 = -0.0732$, as Result 2 demands. Its level without stress, 0.523, is not the population's 0.476: this patch is a bright one for reasons that have nothing to do with stress.

## 6. Result 3: independence does not identify causes (Darmois)

**Non-linear ICA.** Observed $\mathbf x = f(\mathbf s) \in \mathbb R^n$; the sources $s_1, \dots, s_n$ are independent, $f$ is an unknown smooth invertible map. Can $\mathbf s$ be recovered, up to order and a separate invertible transformation of each component, by searching for a map that makes the outputs independent?

**Assumptions.** **D1** $\mathbf x$ has a continuous density $p$ that is positive on $\mathbb R^n$, with continuous positive marginal densities of $(x_1, \dots, x_i)$ for each $i$. **D2** At least one observed component depends on two or more sources. **D3** The class of maps searched contains the map constructed below. (If that map is to be differentiable, the conditional distribution functions must also be differentiable in the conditioning variables.)

**Claim.** For any such $\mathbf x$, whatever $f$ and $\mathbf s$ were, define
$$z_i = g_i(\mathbf x) = F_i(x_i \mid x_1, \dots, x_{i-1}) = \int_{-\infty}^{x_i}p(t \mid x_1, \dots, x_{i-1})\,dt, \qquad i = 1, \dots, n .$$
(a) $g$ is a bijection from $\mathbb R^n$ to $(0, 1)^n$. (b) $z_1, \dots, z_n$ are independent and uniform. (c) Under D2, after a suitable ordering of the observations, $z_1$ depends on at least two sources: $\mathbf z$ is not $\mathbf s$ up to order and componentwise transformations. (d) There is a continuum of further solutions.

*Derivation.* (a) By D1, for fixed $x_1, \dots, x_{i-1}$ the function $F_i$ is continuous and strictly increasing in $x_i$, from 0 to 1. Given $\mathbf z$, solve $z_1 = F_1(x_1)$ for $x_1$, then $z_2 = F_2(x_2 \mid x_1)$ for $x_2$, and so on; each step has exactly one solution.

(b) Fix $x_1, \dots, x_{i-1}$. Given these values $X_i$ has the continuous, strictly increasing distribution function $F_i(\cdot \mid x_1, \dots, x_{i-1})$, so by the probability integral transform $P(Z_i \le q \mid x_1, \dots, x_{i-1}) = q$ for $q \in (0, 1)$. The right side does not contain $x_1, \dots, x_{i-1}$. Hence $Z_i$ is uniform and independent of $(X_1, \dots, X_{i-1})$, and therefore of $(Z_1, \dots, Z_{i-1})$, which is a function of them. Apply this for $i = 2, \dots, n$: $P(Z_1 \le q_1, \dots, Z_n \le q_n) = \prod_iq_i$.

(c) Put the component named in D2 first. $z_1 = F_1(x_1)$ is a strictly increasing function of $x_1 = f_1(\mathbf s)$, so it varies with every source $x_1$ varies with. An output that equals an invertible function of one source varies with one.

(d) $\boldsymbol\xi = \Phi^{-1}(\mathbf z)$, componentwise, is a vector of independent standard normal variables. So is $Q\boldsymbol\xi$ for every orthogonal matrix $Q$, because $QQ^\top = I$. For $n \ge 2$ these are infinitely many different solutions. $\qquad\blacksquare$

**What it means.** The construction uses only the distribution of $\mathbf x$, which is all that data can give. Both $(\mathbf s, f)$ and $(\mathbf z, g^{-1})$ are models with independent sources and an invertible mixing that produce this distribution exactly. No sample size and no independence score separates them. The Gaussian case is familiar: for a linear mixture of normal sources, $\boldsymbol\xi$ is the whitened data by Cholesky factor, a rotation of the sources.

**In the lab** two Laplace sources are mixed by $x_1 = s_1 + 0.8s_2$, $x_2 = s_2 + 2\sin x_1$. The Darmois outputs pass the independence tests and have rank correlations of 0.75 and 0.60 (first output), $-0.63$ and 0.76 (second) with the two sources. Both outputs are mixtures.

**What restores identifiability** (results to cite; each has its own conditions, and recovery is up to order and transformations of each component, or weaker):

| Extra information | Idea | Source |
|---|---|---|
| Restricted class: linear mixing, at most one Gaussian source | D3 fails: the class does not contain $g$ | Comon (1994) |
| Auxiliary variable: sources independent *given* an observed time, label or environment that changes their distributions enough | one map must work for all values of it | Hyvärinen, Sasaki & Turner (2019); Khemakhem et al. (2020) |
| Interventions on the latent variables | the distribution shifts in one mechanism at a time | reviewed from the causal side in Schölkopf et al. |
| Sparsity: each observation depends on few sources, or each mechanism on few variables | mixtures are denser than the truth | Zheng, Ng & Zhang (2022) |

The lab shows the second row for one pair of maps: if the scale of $s_2$ triples in a new environment, the true unmixing still gives independent outputs and the old Darmois map does not. **Causal representation learning** asks for more than ICA, since its latent variables are themselves causally connected and not independent; independence-based identification is not even the right target there, and the need for such extra information is the greater.

> **Why?** A network learns latent variables of canopy images under an independence penalty, and someone names one of them "structure" because it correlates with leaf area. What exactly does Result 3 say about this, and what would be evidence?

## 7. Nearest counterfactuals and recourse

**Counterfactual explanation** (Wachter, Mittelstadt and Russell): for a predictor $f$, an input $\mathbf x$ and a wanted output $y'$, find $\arg\min_{\mathbf x'}\max_\lambda\ \lambda\,(f(\mathbf x') - y')^2 + \sum_j|x_j' - x_j|/m_j$, with $m_j$ the median absolute deviation of feature $j$. It needs access to $f$ and no causal model. It is a statement about $f$.

**Claim (linear predictor).** For $f(\mathbf x) = b + \mathbf w^\top\mathbf x$ and a wanted rise $g > 0$, the smallest distance is $g/\max_j|w_j|m_j$. If the maximum is attained by one $j$ only, the nearest counterfactual changes that feature alone, by $g/w_j$.

*Derivation.* $g = \sum_jw_j\Delta_j \le \sum_j|w_j|m_j\,\frac{|\Delta_j|}{m_j} \le \max_j|w_j|m_j\sum_j\frac{|\Delta_j|}{m_j}$. Equality requires that $\Delta$ vanish wherever $|w_j|m_j$ is not maximal, and that $w_j\Delta_j \ge 0$. $\qquad\blacksquare$

"The one thing that matters for this case" is therefore the same feature for every case, and the sparsity comes from the distance, not from the world.

**Recourse** (Karimi, Schölkopf and Valera) asks what to *do*. Acting on feature $i$ moves its descendants. By Result 2 a linear SCM of the features gives the rise $a\,\mathbf w^\top(I - B)^{-1}\mathbf e_i$ for an action $a$, where the nearest-counterfactual reading gives $a\,w_i$.

**In the lab** a linear model and a small network predict $F$ in the field of Week 2.10 from $F_0$ (nominal retrieval), $L_\text{out}$, sunlit fraction $\hat s$, $\theta^2$ and frames. Wanted: 0.2 more.

- Nearest counterfactual of the linear model: $L_\text{out}$ up by 23.4, the same for all cells. Carried out in the simulator as a change of *reflectance*, it raises the prediction by 0.24 and the true $F$ by nothing.
- Action on the sunlit fraction, linear model: 0.21 per unit with the other columns frozen, so no cell has a feasible action; 1.24 per unit along the graph. The true effect on $F$ is 1.31 per unit.
- Network: $-0.42$ frozen, 1.36 along the graph. Frozen, 43 of 200 cells get a recommendation, 24 of them to *reduce* the sunlit fraction; 17 of the 43 reach at least 90 % of the target when carried out. With the graph: 194 recommendations, 166 reach it.

## 8. The case study: what does stress do to retrieved fluorescence?

**Illustrative graph (assumed):**

```text
Z soil dryness -> W water stress,  Z -> S structure,  Z -> phi yield
W -> phi -> F ---------------> Fhat      physiological path
W -> S -> r -----------------> Fhat      artefact path, sensitivity k(delta)
delta band-depth error ------> Fhat
```

**The retrieval equation is the last mechanism.** With $L_\text{in} = dc + F$, $L_\text{out} = c + F$, $c = rE_\text{out}/\pi$, the retrieval with $\hat d = d(1 + \delta)$ gives $(L_\text{in} - \hat dL_\text{out})/(1 - \hat d) = F + c\,(d - \hat d)/(1 - \hat d)$, that is

$$\hat F = F + k(\delta)\,r, \qquad k(\delta) = -\frac{E_\text{in}}{\pi}\,\frac{\delta}{1 - d(1 + \delta)} \approx -254.6\,\delta .$$

(The factor $E_\text{in}/\pi(1 - d) = 254.6$ equals $|\partial F/\partial d|$ of Week 1.7 only because $r = d = 0.40$ in the default scene.) For $\delta = 1\,\%$, $k = -2.564$. If stress lowers $F$ by 0.15 and $r$ by 0.03, the retrieved effect is $-0.150 + 0.077 = -0.073$: half of the real effect is hidden. For $\delta = -1\,\%$ it is $-0.226$, exaggerated by half. Randomising the stress would not change this, since the artefact lies downstream of $W$.

**Which adjustment gives what.**

**Claim.** In the graph above, with $\delta$ independent of all other variables: (a) adjusting for $Z$ gives the total effect on $\hat F$, both paths; (b) $\sum_zP(z)\big\{\mathbb E[\hat F \mid W = 1, r, z] - \mathbb E[\hat F \mid W = 0, r, z]\big\}$ is the effect on true $F$, for every $r$; (c) the difference of the two is the artefact, $\mathbb E[k(\delta)]$ times the effect of stress on $r$.

*Derivation.* (a) $Z$ is the only parent of $W$: Result 1(b). (b) Since $\hat F = F + k(\delta)r$ and $\delta$ is independent of the rest, $\mathbb E[\hat F \mid w, r, z] = \mathbb E[F \mid w, r, z] + \mathbb E[k(\delta)]\,r$. The second term is the same for both $w$ and cancels. $F$ is a function of $\varphi$, and $\varphi \perp r \mid W, Z$: the connections between them run through $W$ or $Z$ as common causes and are blocked. So $\mathbb E[F \mid w, r, z] = \mathbb E[F \mid w, z]$, and Result 1 with outcome $F$ gives the effect on $F$. (c) Subtract; $\mathbb E[k(\delta)\,r] = \mathbb E[k(\delta)]\,\mathbb E[r]$ under each intervention. $\qquad\blacksquare$

As a by-product, the slope of $\hat F$ on $r$ at fixed $W, Z$ is $\mathbb E[k(\delta)]$: the band-depth error can be read off it. The lab returns 0.98 % for a true 1 %.

**Coverage** (2000 simulated campaigns of 300 patches, nominal 95 %):

| Contrast | Mean | Covers effect on $\hat F$ ($-0.073$) | Covers effect on $F$ ($-0.150$) |
|---|---|---|---|
| naive | $-0.186$ | 0.001 | 0.598 |
| adjusted for $Z$ | $-0.072$ | 0.950 | 0.043 |
| adjusted for $Z$ and $r$ | $-0.149$ | 0.160 | 0.940 |
| depth from a reference, adjusted for $Z$ | $-0.149$ | 0.035 | 0.947 |

(The lab measures reflectance as $\hat r = \pi L_\text{out}/E_\text{out} = r + \pi F/E_\text{out}$. The fluorescence term is 0.004 of a reflectance of 0.4; its effect on the contrast is below 0.002.)

Each adjusted interval is right for its own question and wrong for the other. An interval measures sampling scatter around the quantity estimated; that this is the quantity wanted is a causal claim the interval does not contain.

**When (b) fails.** *A hidden common cause of $S$ and $\varphi$* (nitrogen, say): conditioning on $r$, a descendant of the collider $S$, opens $W \to S \leftarrow U \to \varphi$. In the lab the estimate moves from $-0.149$ to $-0.045$, coverage of the effect on $F$ to 0.01. *Structure changes the emission* ($S \to F$, physically likely through absorbed light and escape of photons): adjusting for $r$ removes that real path together with the artefact, and the slope on $r$ suggests $\delta = 0.28\,\%$. *$\delta$ depends on $W$* (stressed plots flown later): a path outside $r$; an excess of 0.1 % shifts the estimate by about $-0.10$. Correcting $d$ with a non-fluorescent reference (Week 1.7) survives the first two, and the third if there is a reference in every flight. Removing the error at its source needs weaker assumptions about the plant than removing it by adjustment.

## 9. Attribution is not causation

Every attribution of Weeks 4.1 to 4.3 is computed from $f$ and the distribution of the inputs.

**Claim.** No function of $f$ and $P(\mathbf x)$ can equal the causal effect of an input on the prediction in all models.

*Derivation.* Let $(X_1, X_2)$ be standard normal with correlation $\rho \ne 0$ and $f = x_2$. Model I: $X_2 := \rho X_1 + U$. Model II: $X_1 := \rho X_2 + U'$. With Gaussian noises of variance $1 - \rho^2$ both give the same $P(\mathbf x)$, and $f$ is the same. The effect of $do(X_1 = x)$ on $\mathbb E f$ is $\rho x$ in I and 0 in II. $\qquad\blacksquare$

Marginal values credit $X_1$ with nothing, which is right in II; the one-player conditional game gives $\rho x_1$, which is right in I. A second gap is between the prediction and the world: with reflectance in section 7, the effect on $f$ was causal and the effect on $F$ was zero. An attribution map therefore supports "the model used this", never by itself "this caused that".

## 10. What breaks

| Assumption | If it fails |
|---|---|
| C1, all common causes in the graph | Hidden confounding; no adjustment for observed variables need suffice |
| C2, no descendants of $W$ in $Z$ | Part of the effect is removed, or a collider is opened |
| C3, positivity | Strata without contrast; a regression fills them by extrapolation |
| Linear additive noise in Result 2 | Effects differ between units; rung 3 depends on the assumed form |
| D1, positive density | The construction needs adapting; the non-uniqueness of section 6(d) is not cured by this |
| $r$ measured without error | The artefact is only partly removed (Week 1.6 attenuation, problem C1) |
| Graph of the features in recourse | A confident recommendation that does not work |

## 11. Common misconceptions

1. *"Adjust for everything measured."* Not for mediators of the effect you want, nor for colliders.
2. *"A randomised experiment settles it."* It removes confounding of $W$. It does not turn $\hat F$ into $F$.
3. *"The counterfactual explanation tells me what to do."* It tells what other input the model would accept.
4. *"Independent latent variables are the causes."* Section 6.
5. *"The counterfactual was verified."* Rung 3 can be checked in a simulator; in the field one of the two values is never observed.

## 12. Summary

| Result | Statement | Needs |
|---|---|---|
| Back-door | $P(y \mid do(w)) = \sum_zP(y \mid w, z)P(z)$ | C1–C3 |
| Linear counterfactual | $\Delta\mathbf v = a(I - B)^{-1}\mathbf e_i$ | linear, additive noise |
| Darmois | $z_i = F_i(x_i \mid x_{<i})$ independent uniform, yet mixtures | D1–D3 |
| Nearest counterfactual | changes $\arg\max_j\lvert w_j\rvert m_j$ only | linear $f$, weighted $\ell_1$ |
| Case study | $\hat F = F + k(\delta)r$; adjust $Z$: total; $Z, r$: physiology | assumed graph, $\delta$ independent |

## 13. Cross-checks

- SCMs, back-door, mediation, abduction–action–prediction: Pearl, Glymour & Jewell, *Causal Inference in Statistics: A Primer*, chapters 3 and 4; Pearl, *Causality*, chapters 3 and 7.
- Darmois construction: Hyvärinen & Pajunen, *Nonlinear independent component analysis: existence and uniqueness results*, Neural Networks (1999). Identifiability: Comon, Signal Processing (1994); Hyvärinen, Sasaki & Turner (AISTATS 2019); Khemakhem et al. (AISTATS 2020); Zheng, Ng & Zhang (NeurIPS 2022); overview in Schölkopf et al. (arXiv:2102.11107).
- Counterfactual explanation and recourse: Wachter et al. (arXiv:1711.00399); Karimi et al. (arXiv:2002.06278).
- Numbers of this week: `tests/` in this folder. All data are synthetic.
