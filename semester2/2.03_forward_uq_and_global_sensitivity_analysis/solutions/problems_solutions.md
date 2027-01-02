# Solutions — Week 2.3

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`; those quoted from the lab by `tests/test_lab.py`.

---

## W. The *Why?* prompts

**Section 4.** The reflectance. In the lab its first-order index is 0.001 and its total index 0.067. It adds no error of its own, so averaging over the other inputs leaves nothing that depends on it: $S_r \approx 0$. But it multiplies every error whose gain is the reflected radiance, and the standard deviation of the error of $F$ is 0.13 for a plot with $r = 0.2$ and 0.31 for one with $r = 0.6$. A budget with $r$ frozen at 0.4 states 0.22 for both and is wrong by a factor of 1.4 in one direction and 1.7 in the other. "Its uncertainty does not matter" would have followed from a negligible *total* index: by result (4) of section 4, freezing an input changes the output by $2VT_i$ in mean square, and that is zero only if $T_i$ is.

**Section 8.** The statement about additive models rests on H1. Here the two terms $A\,e_\text{in}$ and $-B\,e_\text{out}$ are not orthogonal: their covariance is $-\rho AB\sigma^2$, almost as large as either variance, and $V = \sigma^2(A^2 + B^2 - 2\rho AB)$ is what is left after a cancellation of 99.7 %. The conditional mean of $Y$ given $e_\text{in}$ is not $A\,e_\text{in}$ but $(A - \rho B)\,e_\text{in}$, because $e_\text{in}$ predicts $e_\text{out}$: what one radiance error reveals is the common mode, which nearly cancels. The other 93 % belongs to neither input alone. It is gained only when both are known, $c(\{\text{in}, \text{out}\}) - c(\text{in}) - c(\text{out}) = 0.93$: it is the variance of their difference. It is not an interaction of the function, which has none; it is a consequence of the dependence. The step of section 3 that fails is the orthogonality (and with it the variance sum).

---

## P1

(a) $f_0 = 0$, $f_1 = 2x_1$, $f_2 = x_2$, $f_{12} = x_1x_2$. Each has the zero-mean property, so this is the decomposition.

(b) $V_1 = 4$, $V_2 = 1$, $V_{12} = \mathbb E[X_1^2]\,\mathbb E[X_2^2] = 1$, $V = 6$.

(c) $S_1 = 4/6 = 0.667$, $S_2 = 1/6 = 0.167$, $T_1 = 5/6 = 0.833$, $T_2 = 2/6 = 0.333$; $\sum S_i = 0.833$, $\sum T_i = 1.167$. Shapley effects: $S_1 + S_{12}/2 = 0.750$ and $S_2 + S_{12}/2 = 0.250$.

(d) Write $X_1 = 1 + Z$. Then $Y = 2 + 2Z + X_2 + (1 + Z)X_2 = 2 + 2Z + 2X_2 + ZX_2$: $f_0 = 2$, $f_1 = 2(x_1 - 1)$, $f_2 = 2x_2$, $f_{12} = (x_1 - 1)x_2$; $V = 4 + 4 + 1 = 9$; $S_1 = S_2 = 4/9 = 0.444$, $S_{12} = 1/9 = 0.111$.

(e) The input distribution changed. The product $X_1X_2$ is pure interaction only when both factors are centred on zero; a non-zero mean of $X_1$ turns part of it into a main effect of $X_2$, whose index rose from 0.17 to 0.44. Indices are properties of the function *and* the input distributions together: the ranking of your retrieval's inputs is valid for the ranges you assumed and changes when they do (lab, Part B).

## P2

(a) $f_0 = \mathbb E[Y]$; $f_1(x_1) = \mathbb E[Y \mid x_1] - f_0$; $f_2(x_2) = \mathbb E[Y \mid x_2] - f_0$; $f_{12} = f - f_0 - f_1 - f_2$. By the tower property $\mathbb E[f_1(X_1)] = \mathbb E[Y] - f_0 = 0$, and the same for $f_2$. For $f_{12}$, integrate over $x_1$ at fixed $x_2$, using independence ($\int f\,p_1\,dx_1 = \mathbb E[Y \mid x_2]$):

$$\int f_{12}\,p_1\,dx_1 = \mathbb E[Y \mid x_2] - f_0 - \underbrace{\textstyle\int f_1p_1\,dx_1}_{0} - f_2(x_2) = \big(f_0 + f_2\big) - f_0 - f_2 = 0 ,$$

and symmetrically over $x_2$.

(b) $\mathbb E[f_1f_2] = \mathbb E[f_1]\,\mathbb E[f_2] = 0$ (independence: the expectation of a product of functions of different inputs factorises). $\mathbb E[f_1f_{12}] = \int f_1(x_1)\big[\int f_{12}\,p_2\,dx_2\big]p_1\,dx_1 = 0$ (independence: the joint density is the product $p_1p_2$, so the inner integral can be taken first); the same for $f_2$. All three have mean zero and are orthogonal to the constant. Then $V = \mathbb E[(f_1 + f_2 + f_{12})^2]$, and the cross terms vanish: $V = V_1 + V_2 + V_{12}$. Independence was used three times: in $\int f\,p_1\,dx_1 = \mathbb E[Y \mid x_2]$, in the factorisation, and in the order of integration.

(c) Condition $f = \sum_u f_u$ on $X_i$. A term with $u \ne \{i\}$, $u \ne \emptyset$ contains some $j \ne i$ and integrates to zero over $x_j$; so $\mathbb E[Y \mid X_i] = f_0 + f_i$ and its variance is $V_i$. Condition on $X_{\sim i}$: the terms with $i \in u$ integrate to zero over $x_i$, the others are unchanged, so $\mathbb E[Y \mid X_{\sim i}] = \sum_{u \not\ni i} f_u$ with variance $\sum_{u \not\ni i,\,u \ne \emptyset} V_u = V - VT_i$. By the law of total variance $\mathbb E[\mathbb V[Y \mid X_{\sim i}]] = V - (V - VT_i) = VT_i$. Finally $\sum_i S_i = \sum_{|u| = 1} V_u/V \le 1$, and $\sum_i T_i = \sum_u |u|\,V_u/V \ge \sum_u V_u/V = 1$.

(d) Given $X_{\sim i}$, $Y = f(X_{\sim i}, X_i)$ and $Y' = f(X_{\sim i}, X_i')$ are independent with the same conditional distribution, so $\mathbb E[(Y - Y')^2 \mid X_{\sim i}] = 2\,\mathbb V[Y \mid X_{\sim i}]$. Taking the expectation and using (c): $2VT_i$.

## P3

(a) The rows of $B$ and $A_B^{(i)}$ share $x_i$ only; given $x_i$ they are independent with mean $\mathbb E[Y \mid x_i]$. So $\mathbb E[f(B)f(A_B^{(i)})] = \mathbb E[\mathbb E[Y \mid X_i]^2] = V_i + f_0^2$. The rows of $B$ and $A$ are independent: $\mathbb E[f(B)f(A)] = f_0^2$. Subtract. The rows of $A$ and $A_B^{(i)}$ differ in $x_i$ only, so the second identity is P2(d) divided by two.

(b) If $f$ does not depend on $x_i$, then $f(A_B^{(i)})_j = f(A)_j$ in every row, and the estimator of (a) is exactly zero. The product form becomes $\tfrac1N\sum_j (f(B)_j - f_0)(f(A)_j - f_0)/V$: a mean of $N$ independent products of two independent centred variables of variance $V$. Each product has mean zero and variance $V^2$, so the estimate has standard deviation $1/\sqrt N$: 0.031 for $N = 1024$. (The lab finds 0.032.) An inert input is assigned a random index of three percent.

(c) $N(k + 2) = 8192 \times 12 = 98\,304$ runs; with second-order indices $N(2k + 2) = 180\,224$. At five minutes per run the first is 341 days: the reason for section 7.

(d) $N = (0.224/0.001)^2 = 50\,176$, about $5 \times 10^4$.

## P4

(a) $f_0 = a/2$. $\mathbb E[Y \mid x_1] - f_0 = \sin x_1\,(1 + b\,\pi^4/5)$, so $f_1 = (1 + b\pi^4/5)\sin x_1$ with $V_1 = \tfrac12(1 + b\pi^4/5)^2$. $f_2 = a(\sin^2x_2 - \tfrac12)$ with $V_2 = a^2(\tfrac38 - \tfrac14) = a^2/8$. $\mathbb E[Y \mid x_3] = f_0$ because $\mathbb E[\sin x_1] = 0$: $f_3 = 0$. The rest is $f_{13} = b\,\sin x_1\,(x_3^4 - \pi^4/5)$ with $V_{13} = b^2 \cdot \tfrac12 \cdot (\pi^8/9 - \pi^8/25) = 8b^2\pi^8/225$. All other terms vanish.

(b) $b\pi^4/5 = 1.948$; $V_1 = 4.346$, $V_2 = 6.125$, $V_{13} = 3.374$, $V = 13.845$. $S = (0.314, 0.442, 0)$ and $T = (0.558, 0.442, 0.244)$.

(c) $\mathrm{Sh}_1 = S_1 + S_{13}/2 = 0.436$, $\mathrm{Sh}_2 = 0.442$, $\mathrm{Sh}_3 = S_{13}/2 = 0.122$. They sum to one.

(d) Both are zero: $f$ is even in $x_3$, so $\mathbb E[Y X_3] = 0$, and $\partial f/\partial x_3 = 4b\,x_3^3\sin x_1 = 0$ at the origin. A linearised budget at the mean contains $x_1$ only ($\partial f/\partial x_1 = 1$, $\partial f/\partial x_2 = 0$ there) and gives $u = \pi/\sqrt3 = 1.81$ where the true standard deviation is 3.72. It misses $x_2$, which has the largest first-order index, because its response is even about the mean, and $x_3$, which acts only through $x_1$. The correct statement about $x_3$: learning it alone does not reduce the variance ($S_3 = 0$), and it cannot be fixed, because a quarter of the variance depends on it ($T_3 = 0.24$).

## P5

(a) $\partial Y/\partial\theta = 2aR\theta$ and $\partial Y/\partial R = a\theta^2$: both zero at $\theta = 0$. $\mathrm{Cov}(Y, \theta) = a\,\mathbb E[R]\,\mathbb E[\theta^3] = 0$. The linearised budget and the regression both return nothing.

(b) $\mathbb E[\theta^2] = h^2/3$ and $\mathbb V[\theta^2] = h^4/5 - h^4/9 = 4h^4/45$; $R = 1 + W$ with $\mathbb V[W] = 1/12$. With $q = \theta^2 - h^2/3$,

$$Y = \underbrace{\tfrac{ah^2}{3}}_{f_0} + \underbrace{a\,q}_{f_\theta} + \underbrace{\tfrac{ah^2}{3}W}_{f_R} + \underbrace{a\,qW}_{f_{\theta R}}, \qquad V_\theta = \tfrac{4}{45}a^2h^4,\quad V_R = \tfrac{1}{108}a^2h^4,\quad V_{\theta R} = \tfrac{1}{135}a^2h^4 .$$

$V = \tfrac{19}{180}a^2h^4$. $S_\theta = 48/57 = 0.842$, $S_R = 5/57 = 0.088$, $T_\theta = 52/57 = 0.912$, $T_R = 9/57 = 0.158$.

(c) Mean $-1.09 \times 0.25/3 = -0.091$. Standard deviation $1.09 \times 0.25 \times \sqrt{19/180} = 0.089$ (0.081 from $\theta$ alone). Six percent of $F$ each, and invisible to the budget.

(d) $\mathbb E[\theta^2] = 4.083$, $\mathbb E[\theta^4] = 18.01$, $\mathbb V[\theta^2] = 1.339$: standard deviation $1.09 \times 1.157 = 1.26$. Linearised: $|2a\bar\theta|\,u(\theta) = 4.36 \times 0.2887 = 1.26$, which is 99.6 % of the variance. Off axis the response has a slope, $-4.4$ per degree, and the curvature is a small correction to it over the range of the input; on axis the slope is zero at the centre of the range and the curvature is all there is. In general, for $\theta$ uniform on $(m - w, m + w)$, $\mathbb V[\theta^2] = \tfrac43m^2w^2 + \tfrac{4}{45}w^4$: the linearisation keeps the first term. The size of the result, 84 % of $F$, is the reason for the per-pixel band depth of Week 1.7.

## P6

(a) $\sigma^2 = u_c^2 + u_d^2/4 = 4.0056 \times 10^{-4}$ ($\sigma = 2.0014\,\%$); $\mathrm{Cov} = u_c^2 - u_d^2/4 = 3.9944 \times 10^{-4}$; $\rho = 0.99719$. $V = (A - B)^2u_c^2 + \big(\tfrac{A + B}{2}\big)^2u_d^2 = 0.00090 + 0.02415 = 0.02505$; standard deviation 0.1583.

(b) For jointly normal variables $\mathbb E[Y \mid e_\text{in}] = \dfrac{\mathrm{Cov}(Y, e_\text{in})}{\sigma^2}\,e_\text{in}$, and $\mathrm{Cov}(Y, e_\text{in}) = A\sigma^2 - B\rho\sigma^2$. Hence $\mathbb V[\mathbb E[Y \mid e_\text{in}]] = \sigma^2(A - \rho B)^2$ and $c(\text{in}) = \sigma^2(A - \rho B)^2/V$; likewise $c(\text{out}) = \sigma^2(B - \rho A)^2/V$. With $A - \rho B = 1.789$ and $B - \rho A = -1.207$: $c(\text{in}) = 0.051$, $c(\text{out}) = 0.023$. With two inputs the total index of one is $1 - c$ of the other: 0.977 and 0.949. Shapley: $\mathrm{Sh}_\text{in} = \tfrac12\big[c(\text{in}) + 1 - c(\text{out})\big] = 0.514$, $\mathrm{Sh}_\text{out} = 0.486$.

(c) $S_c = 0.00090/0.02505 = 0.036$ and $S_d = 0.964$; first-order and total indices coincide, and they sum to one. This is the description to report. It names the two independent causes, it is a decomposition, and it tells what to do: 96 % of the calibration variance is in the ratio of the two coefficients, so a better absolute standard buys nothing and a better relative calibration buys nearly everything. The radiance description needs three rows of numbers to say less.

(d) $\sigma\sqrt{A^2 + B^2} = 2.93$, eighteen times too large. As $\rho \to 1$ (with $A \ne B$), $V \to \sigma^2(A - B)^2$ and both $c(\text{in})$ and $c(\text{out})$ tend to one: each input determines the other and hence $Y$. Both totals tend to zero, the first-order indices sum to two, and the Shapley effects are one half each.

---

## C1

The squares of the contributions are 0.2723, 0.2645, 0.2594, 0.2594, with sum $1.0274^2$. To first order the model is linear and the indices are the shares: 25.8 %, 25.1 %, 24.6 % and 24.6 %. With fully correlated errors $u(F) = 0.0075$ (Week 1.1), and there is one random variable behind all four inputs: each input determines $Y$, $c(\{i\}) = 1$ for every $i$, every total index is zero, and the Shapley effects are one quarter each by symmetry (an input gains everything if it is learned first and nothing otherwise). No allocation to the four inputs means anything here. The useful description has one input, the common relative error, with gain $F$.

## C2

$1 - 0.95^{10} = 0.40$: four analyses in ten would keep at least one input that does nothing. The Bonferroni level $0.05/10 = 0.005$ per test holds the family-wise error at 5 % (Week 1.4). In screening the costly error is the other one, dropping an input that matters, so in practice the threshold is set on the size of $\hat T_i$ and its half-width, not on a test of zero.

## C3

No. For a calibrated emulator the number of covered runs is binomial with standard deviation $\sqrt{0.95 \times 0.05/2000} = 0.0049$ in the fraction; 0.844 is 22 standard deviations low (Week 1.2). The probability integral transform of the validation runs separates the two causes (Week 1.11): a U-shaped histogram means intervals that are too narrow, a sloped one a biased mean. Equivalently, the standardised residuals should have mean zero and unit variance. For a deterministic model fitted with few runs, the common finding is intervals that are too narrow, from length scales estimated too long.
