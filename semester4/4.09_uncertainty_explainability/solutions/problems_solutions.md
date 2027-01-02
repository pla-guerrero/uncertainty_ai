# Solutions — Week 4.9

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** First error: the interval covers coalition sampling only. Increasing $M$ makes it narrow around the value that the exact calculation gives for *this* model and *this* background. That value is almost never exactly zero, since a fitted model has some small coefficient for every input; with enough coalitions the interval excludes zero in any case. The posterior uncertainty of the attribution, which does not shrink with $M$, is the relevant one for "does the model know that wind matters". Second error: even an attribution that is firmly non-zero describes the model. That wind *affects* fluorescence is a causal statement and needs the assumptions of Week 4.8.

**Section 6.** No conflict. The first statement compares plots: the *value* of reflectance sets the gains, so it sets the size of the variance at a plot. The second divides the variance over the population among the input *uncertainties*: knowing reflectance better removes little of it, since reflectance multiplies errors and adds none. Shares of a variance do not show what sets its scale. Attributing the function $u^2(x)$ to the input values, as in the third row of section 8, puts reflectance first wherever the gains dominate. The total index (0.067) sees part of this, because it counts the products.

---

## P1

(a) $h = 1.5$; $p = 1/6$ each; $\phi = (\tfrac12, \tfrac12, 0)$.

(b) $r = (-\tfrac12, -\tfrac12, 0, 0, -\tfrac12, -\tfrac12)$ for $1, 2, 3, 12, 13, 23$. With $4h^2 = 9$: $\Omega_{11} = 9 \cdot \tfrac16 \cdot \tfrac14\big(\tfrac49 + \tfrac19 + \tfrac19 + \tfrac49\big) = \tfrac5{12} = 0.417$. For player 3 the four squares are all $\tfrac19$: $\Omega_{33} = 9 \cdot \tfrac16 \cdot \tfrac14 \cdot \tfrac49 = \tfrac16 = 0.167$. At $M = 100$: 0.065 and 0.041.

(c) The estimate of every coefficient absorbs part of the residuals of the sampled coalitions, including those caused by the interaction of 1 and 2. In a finite sample the presence of player 3 is correlated with them by chance. Only the population regression separates them exactly.

(d) $zv = (1, 1, 0)$ with probability $\tfrac16$, else 0: $\mathrm{Cov}(zv) = \tfrac5{36}(1,1,0)(1,1,0)^\top$. $P(1,1,0)^\top = (\tfrac13, \tfrac13, -\tfrac23)$. Variance of $\tilde\phi_1$: $9 \cdot \tfrac5{36} \cdot \tfrac19 = \tfrac5{36} = 0.139$, a third of 0.417. The known matrix is better here: the game has no additive part whose scatter the regression could remove, and $v = 0$ for most coalitions while $r \ne 0$. The retrieval in the lab is dominated by additive terms, which $\tilde\phi$ has to average and $\hat\phi$ fits exactly.

## P2

(a) Section 3 of the notes. Steps that must appear: elimination of the constraint; $v(z_m) - |z_m|\Delta/k = W_m^\top\eta + r(z_m)$; $\hat\eta - \eta = \hat A^{+}\tfrac1M\sum W_mr(z_m)$; zero mean of $Wr$ because $\phi$ solves the population normal equations; central limit theorem for independent bounded terms; $\hat A^{+} \to 2hP$ and Slutsky. Conditions: independent coalitions from the Shapley kernel, exact $v$, fixed $k$, large $M$.

(b) $\sum_iJ_i(\Sigma J^\top)_i = J\Sigma J^\top$ by definition of the product. $v_\text{on}(S) = \sum_{i \in S}J_i^2\Sigma_{ii} + \sum_{\{i,j\} \subseteq S}2J_iJ_j\Sigma_{ij}$; the Shapley value divides each dividend equally among its members, so $\phi_i = J_i^2\Sigma_{ii} + \sum_{j \ne i}J_iJ_j\Sigma_{ij}$.

## P3

(a) $\sigma^2 = 1.0625 \times 10^{-4}$, covariance $0.9375 \times 10^{-4}$, $\rho = 0.882$. $V = 0.2686$, $u(F) = 0.518$. Shares: $0.1508/0.2686 = 0.561$ and $0.1178/0.2686 = 0.439$.

(b) $s_\text{out} = B\,(B\sigma^2 - A\rho\sigma^2) = B\sigma^2(B - \rho A)$, negative if and only if $\rho > B/A = 0.9856$.

(c) $\rho = (1 - q)/(1 + q)$ with $q = u_d^2/(4u_c^2)$. Setting it to $B/A$ gives $q = (1 - B/A)/(1 + B/A) = 0.00724$, so $u_d = 2u_c\sqrt q = 0.34\,\%$. The differential mode then carries $(103.61 \times 0.0034)^2/\big[(103.61 \times 0.0034)^2 + (1.5 \times 0.02)^2\big] = 99.3\,\%$ of the variance. Nothing special happens to the measurement where the share changes sign.

## P4

(a) $K = \begin{pmatrix}0.04 & -0.015\\-0.015 & 0.01\end{pmatrix}$. $u(\phi_1) = 0.20$, $u(\phi_2) = 0.10$. Variance of the prediction $0.02$, standard uncertainty 0.141. Shares $0.025$ and $-0.005$, or 125 % and $-25\,\%$.

(b) $K_{22}/K_{11} = 0.25$ compares variances of *attributions*; they do not sum to the variance of the prediction ($0.05 \ne 0.02$), because the covariance $-0.015$ counts twice. At this point input 2 reduces the variance: its weight error compensates that of input 1.

(c) $\mathbf 1^\top K\mathbf 1 = 0.04 - 0.06\,\delta_2 + 0.04\,\delta_2^2$, smallest at $\delta_2 = 0.75$ with variance 0.0175. The posterior is most certain along directions in which the training inputs varied together; a negative posterior correlation of the weights is the trace of a positive correlation of the inputs. The input "closest to the training cloud" is not the one with $\delta_2 = 0$.

## P5

(a) $\phi = (\tfrac13, \tfrac13, \tfrac13)$; $r = -\tfrac13$ for singles and $-\tfrac23$ for pairs. $\Omega_{11} = 9 \cdot \tfrac16\big[\tfrac19 \cdot \tfrac69 + \tfrac49 \cdot \tfrac69\big] = \tfrac59 = 0.556$.

(b) $r(z) - r(\bar z) = \pm\tfrac13$ for every pair. $\Omega_{\text{pair},11} = 2h^2 \cdot \tfrac19 \cdot \mathbb E[W_1^2] = 4.5 \cdot \tfrac19 \cdot \tfrac29 = \tfrac19 = 0.111$. Factor 5 in variance, at the same number of evaluations.

(c) The dividend has three members. For it $v(z) - v(\bar z) = 0$ on all proper coalitions, while $(z - \bar z)^\top\phi = (2|z| - 3)/3 \ne 0$. In P1 the only dividend is a pair, and Result 3(b) applies.

## P6

(a) $\sqrt{0.0539^2/256 + 0.164^2/256} = 0.0108$. The background contributes 90 % of the variance.

(b) Equal terms: $M/n_b = (0.0539/0.164)^2 = 0.108$. With $Mn_b = 65\,536$: $M \approx 84$, $n_b \approx 780$, standard error 0.0083. A quarter less for the same runs.

(c) The formula is a limit: $M$ must be well above $k - 1 = 9$ so that the design has full rank and $\hat A$ is close to its mean. The lab has the formula 5 % too optimistic at $M = 64$. Paired coalitions change the balance entirely: their error is negligible at $M = 128$, and nearly all runs should go to the background.

---

## C1

$|\partial F/\partial\ln d| = G = 101.86$ at $r = 0.40$ (Week 1.7: $254.6 \times 0.40$). So $0.028/101.86 = 2.7 \times 10^{-4}$, or 0.027 %. The lab's 0.030 % is the median over a map with other reflectances and fluorescences, and with the relative change applied to the ratio of the signals. The tolerance of 0.147 % corresponds to an error of 0.15, which is 10 % of $F$: it is a *requirement*. 0.027 % is the level at which the hidden effect equals the visible uncertainty of a block mean. Averaging lowered the second and not the first.

## C2

$\lceil 20 \times 0.9\rceil = 18$: the 18th smallest of 19. Exact coverage $18/20 = 0.90$. With 8 plots, $\lceil 9 \times 0.9\rceil = 9 > 8$: the factor is infinite; no finite band has the guarantee.

## C3

$S_3 \le \mathrm{Sh}_3 \le T_3$: between 0 and 0.24. With pair interactions only, $\mathrm{Sh}_3 = \tfrac12(0 + 0.24) = 0.12$. The GUM budget reports zero, at the mean, by construction. (These are the indices of $x_3$ in the Ishigami function of Week 2.3.)
