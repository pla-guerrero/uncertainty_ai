# Solutions — Week 4.8

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** *A descendant of $W$ on the way to $Y$* (a mediator, such as reflectance when the total effect on $\hat F$ is wanted). C2 forbids it. In the derivation, $Z \perp W \mid T$ fails: the mediator depends on $W$ given the parents of $W$, so $P(z \mid w, t) \ne P(z \mid t)$, and weighting by $P(z)$ compares stressed and unstressed patches with the mediator held equal, which cuts the path. *A collider*, for example a variable caused both by a hidden cause of $W$ and by a hidden cause of $Y$. It need not be a descendant of $W$, and looks like a harmless background variable. Conditioning on it opens a back-door path that was closed, so $Y \perp T \mid W, Z$ fails. The list of variables to adjust for follows from the graph and the question, not from what happens to be in the table.

**Section 6.** Result 3 says that independence of the learned variables is no evidence: for any distribution of images (with a positive density) there are infinitely many sets of independent variables that reproduce it, and they generally mix the causes. The correlation with leaf area does not single out one of them, because a mixture that contains structure also correlates with it: in the lab, outputs that are mixtures have rank correlations of 0.6 to 0.76 with the sources. Evidence would use what the theorem lacks: the variable changes when structure is changed by an intervention, and does *not* change when yield or illumination is changed; the map learned in one season or site still separates the variables in another; or the learning problem contained an auxiliary variable and met the conditions of an identifiability theorem.

---

## P1

(a) $U_R = 0.38 - 0.37 = 0.01$. Without noise $\hat F = 1.5 - 0.15 - 2.56 \times 0.38 = 0.3772$, so $U_F = 0.40 - 0.3772 = 0.0228$.

(b) $R' = 0.40 + 0.01 = 0.41$; $\hat F' = 1.5 - 2.56 \times 0.41 + 0.0228 = 0.4732$; effect $0.40 - 0.4732 = -0.0732$.

(c) The effect $-0.0732 = -0.15 + 2.56 \times 0.03$ is the same for all patches; the level 0.4732 is not. Assumption: linear equations with additive noise (no interaction between $W$ and the noises).

## P2

(a) For fixed $x_1$ the conditional density $p(x_2 \mid x_1) = p(x_1, x_2)/p(x_1)$ is positive, so $F_2(\cdot \mid x_1)$ increases strictly and continuously from 0 to 1, and so does $F_1$. Given $(z_1, z_2)$ in the open square there is exactly one $x_1$ with $F_1(x_1) = z_1$, and for it exactly one $x_2$ with $F_2(x_2 \mid x_1) = z_2$: one-to-one and onto. $F_1(X_1)$ is uniform by the probability integral transform. Given $X_1 = x_1$, $P(Z_2 \le q \mid x_1) = P\big(X_2 \le F_2^{-1}(q \mid x_1) \mid x_1\big) = q$. This does not depend on $x_1$, so $Z_2$ is uniform and independent of $X_1$, hence of $Z_1 = F_1(X_1)$.

(b) $\mathbf x = f(\mathbf s) = g^{-1}(\mathbf z)$: two models with independent components and an invertible mixing, one distribution of $\mathbf x$. If $x_1$ depends on two sources, so does $z_1$, a strictly increasing function of $x_1$; then $\mathbf z$ is not $\mathbf s$ reordered and transformed componentwise. Conditions: positive continuous density (with its marginals); an observed component that mixes at least two sources; a class of maps that contains $g$.

(c) $\xi_1 = x_1 = (s_1 + s_2)/\sqrt2$. $x_2 \mid x_1 \sim \mathcal N(x_1/\sqrt2, 1/2)$, so $\xi_2 = \sqrt2\,(x_2 - x_1/\sqrt2) = \sqrt2\,s_2 - (s_1 + s_2)/\sqrt2 = (s_2 - s_1)/\sqrt2$. A rotation of the sources by 45°. Each output has correlation $\pm0.707$ with each source.

(d) Linear, non-Gaussian: the class of maps no longer contains $g$ (D3). Label: the data are now several distributions of $\mathbf x$ with one common $f$; the construction makes the components independent for one distribution, and a single map has to do so for all. What fails is the premise that the one distribution of $\mathbf x$ is all the data can give.

## P3

(a) The noises cancel in the difference: $\hat F' = 0.45 + 0.0732 = 0.5232$, with no uncertainty, given the model.

(b) Residual $e = 0.45 - (1.5 - 0.15 - 2.56 \times 0.37) = 0.45 - 0.4028 = 0.0472 = -2.56U_R + U_F$. $\mathbb V[e] = 2.56^2 \times 0.0004 + 0.0025 = 0.005121$. $\mathbb E[U_R \mid e] = -2.56 \times 0.0004 \times 0.0472/0.005121 = -0.00944$; $\mathbb V[U_R \mid e] = 0.0004 \times 0.0025/0.005121 = 1.953 \times 10^{-4}$, standard deviation 0.0140. So $R = 0.3606 \pm 0.0140$. Setting $R$ to 0.40 changes $\hat F$ by $-2.56(0.40 - R)$: mean $0.45 - 2.56 \times 0.0394 = 0.349$, standard deviation $2.56 \times 0.0140 = 0.036$.

(c) In (a) every term that depends on the unknown noises is the same in both worlds. In (b) the action sets $R$ to an absolute value, and how large a change that is depends on the unrecorded $R$, which the single residual determines only in part.

## P4

(a) $P(Z = 1 \mid W = 1) = 0.28/(0.28 + 0.12) = 0.70$; $P(Z = 1 \mid W = 0) = 0.12/(0.12 + 0.48) = 0.20$. $\mathbb E[F \mid W = 1] = 0.3 \times 1.35 + 0.7 \times 0.95 = 1.07$; $\mathbb E[F \mid W = 0] = 0.8 \times 1.50 + 0.2 \times 1.20 = 1.44$. Contrast $-0.37$.

(b) $0.6 \times (-0.15) + 0.4 \times (-0.25) = -0.19$. Half of the naive contrast is soil.

(c) Weights $0.6 \times 0.2 \times 0.8 = 0.096$ and $0.4 \times 0.7 \times 0.3 = 0.084$, normalised 0.533 and 0.467: $-0.197$. It agrees with (b) if the effect is the same in all strata, or if the share of stressed plots is such that $P(w{=}1 \mid z)P(w{=}0 \mid z)$ is equal across strata (here it is not: 0.16 against 0.21). The lab's simulator has equal effects in all strata, so the two estimators agree there.

(d) The cell ($W = 0$, $Z = 1$) is empty: positivity fails. The effect is identified on moist soil only, $-0.15$. For dry plots, and for the average, the missing mean must come from an assumption, such as equal effects, or from an experiment.

## P5

(a) $|w_1|m_1 = 0.03$, $|w_2|m_2 = 0.18$: change $x_2$ alone by $0.23/0.6 = 0.383$; distance $0.23/0.18 = 1.28$.

(b) Fixed: $0.23/(-0.2) = -1.15$. Along the graph the rise per unit is $-0.2 + 0.6 \times 1.1 = 0.46$: $+0.50$. Even the sign differs.

(c) Setting $x_1$ does not move its cause $x_2$. The effect per unit is $-0.2$, and the action $+0.50$ *lowers* the prediction by 0.10.

## P6

(a) $L_\text{in} - \hat dL_\text{out} = F(1 - \hat d) + c(d - \hat d)$ with $c = rE_\text{out}/\pi$, $d - \hat d = -d\delta$ and $dE_\text{out} = E_\text{in}$. Divide by $1 - \hat d$: $k(\delta) = -\dfrac{E_\text{in}}{\pi}\dfrac{\delta}{1 - d(1 + \delta)}$. For 0.5 %: $-152.79 \times 0.005/0.598 = -1.2775$. Retrieved effect $-0.15 + 1.2775 \times 0.03 = -0.1117$; 25.5 % of the true effect is hidden.

(b) $k(\delta) \times (-0.03) = 0.15$ requires $k = -5$: $152.79\,\delta = 5(0.6 - 0.4\,\delta)$, $\delta = 3/154.79 = 1.94\,\%$.

(c) The contrast at fixed reflectance (and fixed $Z$, if the stress was not randomised). Weak assumptions: *structure affects $\hat F$ only through reflectance* (it also changes the absorbed light and the escape of photons): measure absorbed light or structure, or correct the depth with a reference and leave $r$ out. *No hidden common cause of structure and yield*: measure nitrogen supply, or randomise it along with the stress. Also acceptable: *$\delta$ is unrelated to the treatment*: a reference in every flight, or fly both treatments in the same strips.

## C1

Reliability $\lambda = 1/1.25 = 0.8$. The slope on the measured reflectance is $0.8k$. The contrast at fixed $Z$ is $\Delta F + k\Delta r$, and least squares splits it into the coefficient of $W$ plus $0.8k\Delta r$. So the coefficient converges to $\Delta F + 0.2\,k\Delta r = -0.15 + 0.2 \times 0.0769 = -0.135$: a fifth of the artefact remains. Adjustment for a noisy measurement of a variable is not adjustment for the variable (Week 1.6).

## C2

Artefact in the effect: $254.6\,\delta \times 0.03 = 7.64\,\delta \le 0.015$, so $\delta \le 0.196\,\%$. For one retrieval: $254.6\,\delta \times 0.40 \le 0.15$, $\delta \le 0.147\,\%$. In a difference the part of the error that both treatments share cancels; what remains is proportional to the *difference* of reflectance, 7.5 % of the level. But the quantity of interest is also smaller, a tenth of $F$, so the requirement is relaxed by a third only.

## C3

For the coalition $\{1\}$ the conditional value is $\mathbb E[f \mid X_1 = x_1] - \mathbb E f$. It equals $\mathbb E[f \mid do(X_1 = x_1)] - \mathbb Ef$ if nothing connects $X_1$ and $X_2$ except directed paths out of $X_1$: the graph $X_1 \to X_2$ without a common cause. The Shapley value averages this with $v(\{1,2\}) - v(\{2\})$, which is not the total effect, so even then $\phi_1$ is not the causal effect in general. The data cannot tell: a bivariate normal distribution factorises as $X_1 \to X_2$ and as $X_2 \to X_1$ equally well (Week 4.8, section 9). The graph has to come from time order, physics or an intervention.
