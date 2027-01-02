# Solutions — Week 4.6

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** In the antipodal solution the hidden unit is positive when feature 1 is active and negative when feature 2 is; with more features per unit, a given activation can have several causes. "Unit 17 detects water" is then at best true on the inputs on which the other features sharing the unit are silent. Looking at the inputs that activate the unit most shows the feature with the largest weight or frequency and hides the others. The statement needs a direction rather than a unit, a check on inputs where the other features occur, and an intervention. The sparser the other features are in the test set, the less likely the check is to find them.

**Section 6.** The $\pm 1\,\%$ supports: for this trained network, the average over the prompt distribution lies near 62 %. A reader takes it to mean: in models of this kind, a head like this explains about 62 %. That second statement needs several trained networks, a rule for finding the corresponding head in each that does not use the effect itself, and an interval with the number of networks as the sample size. In this week's lab the spread between networks is about ten times the bootstrap error within one.

---

## P1

(a) $(0.8, 0)$: $h = 0.8$, $\hat{\mathbf x} = (0.8, 0)$, no error. $(0.8, 0.5)$: $h = 0.3$, $\hat{\mathbf x} = (0.3, 0)$, both errors 0.5: the smaller value.

(b) $h = 0.8$, $\hat{\mathbf x} = (0.8, 0.8)$: the second output reports a feature that is absent, in every case in which feature 1 is active.

(c) $L_\text{ded} = 0.5\,(0.03333 - 0.0025) = 0.01542$; $L_\text{ant} = 0.01 \times 1.5/6 = 0.0025$, six times smaller; $p^\ast = 2/4.5 = 0.444$.

## P2

(a) $x_i - \hat x_i = \sum_j(\delta_{ij} - G_{ij})x_j - b_i$. The best $b_i$ equals the mean of the sum, leaving its variance, and independence gives $v\sum_j(\delta_{ij} - G_{ij})^2$. The term $j = i$ is $(1 - \lvert\mathbf w_i\rvert^2)^2$, the others are $(\mathbf w_i\cdot\mathbf w_j)^2$. Multiply by $I_i$ and sum.

(b) With $\Lambda = \mathrm{diag}(\sqrt{I_i})$ the sum is $\lVert\Lambda - \Lambda G\rVert_F^2$ and $\mathrm{rank}(\Lambda G) \le m$. The best approximation of $\Lambda$ of rank $m$ leaves the squares of its smallest singular values, $\sum_{i>m}I_i$ (Eckart–Young). The features' sparsity occurs only in $v$, a common factor of benefit and interference; it cannot shift the balance between them.

(c) No active feature: no loss. Exactly feature $j$, probability $p + O(p^2)$: $\hat x_i = (G_{ij})_+x_j$, so the loss is $x_j^2\big[I_j(1 - G_{jj})^2 + \sum_{i \ne j}I_i(G_{ij})_+^2\big]$, and $\mathbb E[x_j^2] = \tfrac13$. Two or more: $O(p^2)$. Hence $L = \tfrac p3\sum_j\big[I_j(1 - \lvert\mathbf w_j\rvert^2)^2 + \sum_{i \ne j}I_i(\mathbf w_i\cdot\mathbf w_j)_+^2\big] + O(p^2)$. Interference with negative sign is gone: it drives an output below zero, where the ReLU returns the right answer for an absent feature. It reappears at order $p^2$, when the suppressed feature is in fact present.

## P3

(a) One active (probability $2p(1-p)$): error $(1 - g)x$, mean square $(1-g)^2/3$. Both active: for the first output $\hat x_1 = g(x_1 - x_2)_+$, $\mathbb E[(x_1 - \hat x_1)^2] = \tfrac13 - 2g\cdot\tfrac18 + g^2\cdot\tfrac1{12}$, and the second output contributes the same. Derivative: $-\tfrac43p(1-p)(1-g) + 2p^2\big(\tfrac g6 - \tfrac14\big) = 0$. Dividing by $p$ and multiplying by 6: $8(1-p)(g - 1) + p(2g - 3) = 0$, so $g^\ast = (8 - 5p)/(8 - 6p)$.

(b) $g^\ast = 5.5/5 = 1.1$. $L(1) = 0.25 \times 2/6 = 0.0833$; $L(1.1) = 0.00167 + 0.07958 = 0.0813$; $L_\text{ded} = 0.1667 - 0.0625 = 0.1042$.

(c) When both are active the output of the larger feature is $x_1 - x_2$, too small. A larger gain repairs part of that. The single-feature error it introduces is quadratic in $g - 1$, so a small increase is free to first order.

## P4

(a) $m = 1$: among three non-zero numbers two have the same sign and a positive product, so at most two. Step: take one of the vectors, $\mathbf u$, and scale it to unit length. Every other vector is $\mathbf v = -s\mathbf u + \mathbf v_\perp$ with $s \ge 0$ and $\mathbf v_\perp \perp \mathbf u$. For two of them $\mathbf v\cdot\mathbf v' = ss' + \mathbf v_\perp\cdot\mathbf v'_\perp \le 0$, so $\mathbf v_\perp\cdot\mathbf v'_\perp \le 0$. At most one $\mathbf v_\perp$ is zero, because two such vectors would both be negative multiples of $\mathbf u$ with positive product. The remaining $\mathbf v_\perp$ are non-zero vectors in $m - 1$ dimensions with pairwise non-positive products: at most $2(m - 1)$. Total $1 + 1 + 2(m-1) = 2m$. The vectors $\pm\mathbf e_k$ attain it.

(b) Each feature has two neighbours at angle $2\pi/n$ and inner product $g\cos(2\pi/n)$. $\Phi = n\big[(1 - g)^2 + \kappa g^2\big]$, minimal at $g = 1/(1 + \kappa)$ with value $n\kappa/(1 + \kappa)$.

(c) $n = 5$: $\kappa = 2 \times 0.0955 = 0.191$, $\Phi = 0.802$, against 1 for four features and one dropped. $n = 6$: $\kappa = 2 \times 0.25 = 0.5$, $\Phi = 2.0$, against 2 for four features and two dropped: a tie. Without a bias, two dimensions take a fifth feature with a small gain and a sixth with none. A negative bias changes the count (section 3 of the notes).

## P5

(a) $\mathrm{TE} = 30$. A: noising $16 - 7 = 9$, or 0.30; denoising $0 + 14 = 14$, or 0.47. B: noising $16 - 0 = 16$, or 0.53; denoising $7 + 14 = 21$, or 0.70. Interaction $16 - 0 - 7 - 14 = -5$, equal to $9 - 14$. Identity: $14 + 16 = 30$. The two noising effects add to 0.83 and the two denoising effects to 1.17: redundancy.

(b) The average of 9 and 14: 11.5, or 0.38 of the total.

(c) Mean 0.372, standard deviation 0.136, half-width $2.776 \times 0.136/\sqrt5 = 0.169$: $[0.20, 0.54]$. Ten times more prompts would change almost nothing: the within-run variance $0.012^2$ is 0.8 % of the observed variance of the run estimates, so the half-width would fall by about 0.4 %.

(d) The labels are interchangeable between runs: what is head 0 in one run may play the part of head 1 in another. The mean over runs of "head 0" estimates the average share of a randomly chosen head, which for two heads is half of their summed noising effects whatever the network does. A meaningful quantity needs a role (for instance the head with the larger attention to the previous token, determined on other prompts) or a symmetric summary (the larger share, the joint effect).

## P6

(a) Patched output $\tfrac32(S_b + c_b) + \tfrac12(S_s - c_s)$; required $2S_b + c_s$. Equality needs $3(c_b - c_s) = S_b - S_s$, so $c_b = c_s$ and $S_b = S_s$: $\tfrac12 \times \tfrac38 = \tfrac3{16} = 0.19$.

(b) With $u = (h_1 + h_2)/2 = S$ and $t = (h_1 - h_2)/2 = c$: $y = 2u + t$, and the interchange gives $2S_b + c_s$: IIA $= 1$.

(c) $\mathrm{Cov}(S - c, S) = \tfrac12$, so the correlation is $0.5/\sqrt{0.5 \times 0.75} = 0.82$. The probe finds $S$ quite well in $h_2$, and $h_2$ is not where $S$ can be exchanged: it also carries $c$.

(d) The inputs $(1, 0, c)$ and $(0, 1, c)$ have the same $h_1$ and $h_2$ but different $X$. A map $\tau$ from values of the hidden layer, or of any part of it, to values of $X$ would have to assign both 1 and 0 to one state.

---

## C1

The reflected radiances rise by $\Delta r\,E/\pi$: $L_\text{in}$ from 62.62 to 68.73 ($+6.112$) and $L_\text{out}$ from 154.29 to 169.57 ($+15.279$). $F$ is the same in both scenes: the total effect is zero. Patching the corrupted $L_\text{in}$ alone raises the retrieved $F$ by $6.112/0.6 = 10.19$, patching $L_\text{out}$ alone lowers it by $0.4 \times 15.279/0.6 = 10.19$ (as noising effects: $-10.19$ and $+10.19$). The two paths cancel. A normalised effect is undefined here, and near such a cancellation it is unstable. "The output does not depend on the reflectance" is true of the whole retrieval and false of both paths. It is the common mode of Week 1.6: the result depends on the two channels staying matched. A network can hide a strong dependence in the same way, and a zero total effect is no evidence that no component carries the variable.

## C2

Bonferroni level $0.05/40 = 0.00125$, two-sided critical value 3.23. With $t = 3.1$ (p-value 0.0019 per test, 0.077 after multiplication by 40) it is not significant. And an effect selected because it is the largest of 40 estimates is biased upwards, since the selection favours positive errors, also when the true effect is real. Choose the head on one half of the prompts and estimate on the other (Weeks 1.3 and 1.4).

## C3

The weight on the network's own estimate is $0.136^2/(0.136^2 + 0.012^2) = 0.992$: shrink by less than 1 %. Each network is measured precisely, and the networks really differ; partial pooling then leaves the estimates alone. The mean of the five is the answer to another question, the effect to expect in a sixth network.
