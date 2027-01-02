# Solutions — Week 4.3

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`; numbers from the lab are marked as such and checked in `tests/test_lab.py`.

---

## W. The *Why?* prompts

**Section 3.** Completeness is the fundamental theorem of calculus along the path, and it holds for every baseline and every model. The rows differ because the quantity being decomposed, $f(\mathbf x) - f(\mathbf b)$, differs. It can reveal a numerical error: too few integration steps, or a wrong gradient, break the sum. It cannot reveal a poor baseline, a wrong division of the total among the features, or a model that uses the wrong evidence, because in each of these cases the sum is still right.

**Section 5.** Right: the theorem is a worst case over a rich class, and a particular network need not be anywhere near the worst case. It excludes a guarantee, not a good record. But the reply names a restriction of the class without stating what it implies. A justification would (i) state the question, for instance the sign of $f(\mathbf x + \delta\mathbf e_j) - f(\mathbf x - \delta\mathbf e_j)$; (ii) answer it by direct queries on a sample of inputs and features; (iii) report how often the map agrees, with an interval and for several networks trained in this way. That is an empirical statement about a population of networks and inputs, and it holds for that population. Once direct queries are available, the map is no longer needed for this question; it may still be wanted because it is cheaper over many features.

---

## P1

(a) $z_2(\alpha) = b_2 + \alpha(x_2 - b_2)$, average $(x_2 + b_2)/2$. So $\phi_1 = (x_1 - b_1)(x_2 + b_2)/2$ and likewise $\phi_2 = (x_2 - b_2)(x_1 + b_1)/2$.

(b) $\mathbf b = (0,0)$: $(2 \times 1.5,\ 3 \times 1) = (3, 3)$. $\mathbf b = (1, 0)$: $(1 \times 1.5,\ 3 \times 1.5) = (1.5, 4.5)$.

(c) $f(\mathbf b) = 0$ for both baselines, so the total to be distributed is 6 in both cases. Completeness fixes one number, the sum; the division between two features is a second number, which the baseline decides.

## P2

(a) $h(0.5) = 0.5 - 0.1a$, and $h(0) = h(0.5) - 0.5s = 0.5 - 0.1a - 0.5s$. Linearity reduces the attribution of $j$ to the one-dimensional function $h$, and completeness gives $h(0.6) - h(0) = 0.1a + 0.5s$.

(b) $a = 1$: $s = (0.2 - 0.1)/0.5 = 0.2$. $a = -1$: $s = (0.2 + 0.1)/0.5 = 0.6$.

(c) Assumptions: the baseline has mass outside the window (and a finite first moment); the class contains functions of $x'_j$ that are as prescribed inside the window with linear continuations; the method is complete and linear. Statement: for any two behaviours $g_0, g_1$ on the window and any rule $T$ based on the attribution, $\mathrm{Spec} \le 1 - \mathrm{Sens}$, both being infima over the models with the respective behaviour. Proof: by the construction of (a) and (b), with the slope outside as the free parameter, there are $f_0$ and $f_1$ with behaviours $g_0$ and $g_1$ and the same attribution vector $\Phi^\ast$ (the other features do not enter $f_k$ and have attribution 0). Hence $\mathrm{Sens} \le T(\Phi^\ast)$, $\mathrm{Spec} \le 1 - T(\Phi^\ast)$, and the sum is at most 1. For a baseline distribution, the distance 0.5 is replaced by the mean overshoot $m = \mathbb E(0.5 - X_j)_+$, positive when there is mass to the left.

(d) (i) No: the attribution is right about the contrast with the baseline, and the theorem does not single out any network. (ii) Yes: this is its content. (iii) No: two evaluations give the change between these two points exactly; the theorem concerns rules that see only the attribution.

## P3

(a) Marginal: $(0.5, 0)$. Conditional: $\phi_2 = \tfrac12 \times 0.95 \times 1.5 = 0.7125$, $\phi_1 = 0.5 - 0.7125 = -0.2125$.

(b) The conditional values describe what the features tell us about the output. Knowing $x_2 = 1.5$ raises the expected output to 1.425; learning then that $x_1$ is only 0.5 lowers it. On average over the two orders the news from $x_1$ is negative. As a description of what the function does with $x_1$ it would be misleading.

(c) $D^2 = (0.25 + 1.425 + 2.25)/0.0975 = 40.3$. A real row has 2 on average, a composite row 20.5. No real row in a data set of ordinary size looks like this one.

## P4

(a) $v_e(S) = v_\psi(S)$ for $S \ne \varnothing, N$; $v_e(N) = v_\psi(N) + \Delta_N$; $v_e(\varnothing) = v_\psi(\varnothing) + \Delta_\varnothing$. In $\phi_j = \sum_{S \not\ni j}\omega_{|S|}[v(S \cup \{j\}) - v(S)]$ the full coalition occurs only for $S = N \setminus \{j\}$, with weight $(p-1)!\,0!/p! = 1/p$; the empty one only for $S = \varnothing$, with weight $-1/p$. Both are the same for every $j$.

(b) $\phi^\psi$: decoy $0 - 0.5 = -0.5$, others 0. $\Delta_N = 1$, $\Delta_\varnothing = 0$. So the decoy has $-0.5 + 1/6 = -0.33$ and the other five, the hidden feature among them, $1/6 = 0.17$. Sum: $-0.5 + 6/6 = 0.5 = f(\mathbf x) - 0.5$.

(c) $2^3 = 8$ unions of blocks, including $\varnothing$ and $N$. For such a coalition the kept and the replaced features are independent in the population, so the composite of two independent rows has exactly the population's distribution. A rule that looks at single points has nothing to go by.

## P5

(a) $\phi = f(1) - \mathbb E f(X) = (a - 1) - am = a(1 - m) - 1$. $f'(1) = 2a - 1$. The zeros are $a = 1/(1 - m) > 2$ and $a = \tfrac12$. Between them $f'(1) > 0$ and $\phi < 0$; outside they have the same sign.

(b) $1/(1 - 0.6) = 2.5$: $\Phi_\mathcal N(2.5) - \Phi_\mathcal N(0.5) = 0.9938 - 0.6915 = 0.302$.

(c) Disagreement between attribution and local behaviour is not confined to worst cases. It is not an instance of the theorem because the class has one parameter: $\phi$ determines $a$, hence $f'(1)$. With knowledge of the class, a rule could infer the slope without error. Reading the *sign* of $\phi$ as the sign of the slope is a bad rule here; the theorem says that in a rich class there is no good one.

## P6

(a) $f(\mathbf x) = 0.6$. IG with baseline 0: $(0.8, -0.2)$, deletes $x_1$ first. IG with baseline 0.45: $(0.35, 0.70)$, deletes $x_2$ first.

| | fill 0 | fill 0.45 |
|---|---|---|
| IG baseline 0 (deletes $x_1$) | $-0.20$ | $0.25$ |
| IG baseline 0.45 (deletes $x_2$) | $0.80$ | $-0.10$ |

Lower is better: each method wins under its own fill.

(b) $0.02\sqrt{120}/0.15 = 1.461$; $\Phi_\mathcal N(-1.461) = 0.072$. For 5 %: $(1.645 \times 0.15/0.02)^2 = 152.2$, so 153 tiles.

(c) 21 pairs; $21 \times 0.05 = 1.05$.

---

## C1

Paired: $\sigma_D^2 = 0.04 + 0.04 - 2 \times 0.9 \times 0.04 = 0.008$, $\sigma_D = 0.089$. Independent sets: $0.08$, standard deviation 0.283. The required number of tiles per method is proportional to the variance: a factor of 10 (Week 1.1, correlation in a difference; Week 1.11, paired score differences).

## C2

$104.36 \times 0.005 = 0.522$ and $102.86 \times 0.005 = 0.514$: the contributions of the two radiances to $u(F)$ at 0.5 % (Weeks 1.1 and 1.3). For a model linear in the radiances the attribution with zero baseline is $c_ix_i$, and $c_ix_i \times u(x_i)/x_i = |c_i|\,u(x_i)$ up to sign. With the non-fluorescent reference the attribution is $c_i(x_i - b_i)$, 1.5 and 0, and times 0.5 % it gives 0.0075 and 0. That is not a contribution of an independent error of the radiance. It would be appropriate if input and reference shared their relative error completely: this is the fully correlated case of Week 1.1, $u(F) = 0.0075$. An attribution is a budget for a contrast, and the baseline says which errors cancel.

## C3

Bonferroni: threshold $0.05/21 = 0.00238$; two rejections. Holm: $0.0004 \le 0.00238$, $0.0021 \le 0.0025$, $0.0030 > 0.00263$; two. Benjamini–Hochberg: thresholds $0.0024, 0.0048, 0.0071, 0.0095, 0.0119$; the third passes ($0.0030 \le 0.0071$), the fourth ($0.011$) and the fifth do not, nor do the rest, which exceed 0.06; three. The first two control the probability of any false rejection, under any dependence. Benjamini–Hochberg controls the expected share of false rejections, under independence or positive dependence; the 21 comparisons share methods and tiles, so that condition is not assured.
