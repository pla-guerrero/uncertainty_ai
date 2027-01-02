# Solutions — Week 2.12

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** The three groups have positive probability. The claim concerns inputs of probability zero, and Result 2 promises coverage averaged over a group, not at each $e$ inside it; the coverage at the darkest end of the dark group is lower than at its bright end. For the noise model the escape is different: nearly 90 % at each $e$ holds because the model is close to the truth *for this distribution*. The claim excludes a procedure that achieves it for every distribution, including one in which the fluorescence near $e = 0.437$ behaves unlike anything in the calibration set. The guarantee that holds for all distributions is still the marginal one; conditional coverage is a consequence of a correct model and is as reliable as the model.

**Section 4.** That the calibration set holds too little evidence about conditions like those of this patch. The patch's weight exceeds a fraction $\alpha$ of the total: inputs of this kind are common in the test flight and so rare in the calibration set that the observed scores cannot account for $1 - \alpha$ of the probability. The other patch has a smaller weight, and for it they can. The infinite interval is a statement about the calibration data, not about the prediction, and it tells what to do: label patches of this kind. It concerns the amount of evidence only; a finite interval is no proof that the weights are right.

---

## P1

(a) $1, 2, 3, 6, 9$. $n_\text{eff} = 81/(1 + 1 + 1 + 9 + 9) = 81/21 = 3.86$.

(b) Total $9 + 1 = 10$; $0.6 \times 10 = 6$, reached exactly at the fourth score: $\hat q = 0.4$.

(c) Total 12; $0.6 \times 12 = 7.2$, reached at the fifth: $\hat q = 0.6$. The same calibration set gives a wider interval to a test patch of the kind that is under-represented in it.

(d) $0.8 \times 12 = 9.6 > 9$: $\hat q = +\infty$. $p_{n+1} = 3/12 = 0.25 > 0.2$.

## P2

(a) $Z_1, \dots, Z_{n+1}$ are weighted exchangeable if their joint density with respect to a permutation-invariant measure $M$ is $\prod_j w_j(z_j)$. Here the joint law is $P^n \times \tilde P$, which has density $w(z_{n+1})$ with respect to $M = P^{n+1}$: $w_1 = \dots = w_n = 1$, $w_{n+1} = w$.

(b) *The test point given the set of values.* Let $\varphi(z_i; z)$ depend on $z_i$ and on the unordered set of all values. Write $m = n + 1$ and $\bar w = \tfrac1m\sum_j w(z_j)$. Exchanging positions $m$ and $i$ leaves $P^m$ unchanged, so for each $i$

$$\mathbb E[\varphi(Z_m; Z)] = \int\varphi(z_m; z)\,w(z_m)\,\mathrm dP^m = \int\varphi(z_i; z)\,w(z_i)\,\mathrm dP^m .$$

Averaging over $i$ and with $p_i = w(z_i)/\sum_j w(z_j)$: $\mathbb E[\varphi(Z_m; Z)] = \int\big[\sum_i p_i\,\varphi(z_i; z)\big]\,\bar w\,\mathrm dP^m$. The bracket is symmetric, and for a symmetric function $f$ the same exchange argument gives $\int f\,\bar w\,\mathrm dP^m = \int f\,w(z_m)\,\mathrm dP^m = \mathbb E[f(Z)]$. Hence $\mathbb E[\varphi(Z_m; Z)] = \mathbb E\big[\sum_i p_i\,\varphi(Z_i; Z)\big]$. This is the general argument of the notes with only the $m$ exchanges that matter.

*The quantile.* Let $Q$ be the $(1-\alpha)$ quantile of $\sum_{i \le m} p_i\delta_{S_i}$, a symmetric function, and $\varphi(z_i; z) = \mathbf 1\{s(z_i) \le Q\}$. Then $P(S_m \le Q) = \mathbb E\big[\sum_i p_i\mathbf 1\{S_i \le Q\}\big] \ge 1 - \alpha$ by the definition of a quantile.

*Replacing the test score.* Let $\hat q$ be the quantile after moving the mass $p_m$ to $+\infty$. Mass moved upwards cannot lower a quantile: $\hat q \ge Q$, so $S_m \le Q$ implies $S_m \le \hat q$. If $S_m > Q$, the mass at or below $Q$ comes from calibration scores and is still at least $1 - \alpha$ after the move, so $\hat q \le Q < S_m$. The two events are the same.

(c) Without ties the mass strictly below $Q$ is less than $1 - \alpha$, and one score sits at $Q$: $\sum_i p_i\mathbf 1\{S_i \le Q\} \le 1 - \alpha + \max_i p_i$. Taking expectations, coverage $\le 1 - \alpha + \mathbb E\max_i p_i$.

(d) $w(x, y) = \dfrac{\tilde p(x)\,p(y \mid x)}{p(x)\,p(y \mid x)} = \dfrac{\tilde p(x)}{p(x)}$. The density is used in the first line, when $\tilde P$ is written as $w\,\mathrm dP$. Conditions that occur in the test and have probability zero in calibration contribute nothing to any integral with respect to $P$, and the argument never sees them.

## P3

(a) $2\Phi(2.00) - 1 = 0.954$ and $2\Phi(1.00) - 1 = 0.682$ (values for $q = 1.999$); $0.8 \times 0.954 + 0.2 \times 0.682 = 0.900$. Barley is covered at 95.4 %, beet at 68.2 %, flight 2 at their mean, 81.8 %.

(b) Barley: $\lceil 401 \times 0.9\rceil = \lceil 360.9\rceil = 361$. Beet: $\lceil 101 \times 0.9\rceil = \lceil 90.9\rceil = 91$. Valid on flight 2: the guarantee is conditional on the crop, and within a crop nothing has changed. The mix of crops does not enter the derivation.

(c) $w = 0.5/0.8 = 0.625$ for barley and $0.5/0.2 = 2.5$ for beet. $n_\text{eff} = (400 \times 0.625 + 100 \times 2.5)^2/(400 \times 0.625^2 + 100 \times 2.5^2) = 500^2/781.25 = 320$. Weighting promises 90 % on average over flight 2, still with more than 90 % in barley and less in beet; Mondrian promises 90 % in each.

(d) Mondrian: rank $\lceil 9 \times 0.9\rceil = \lceil 8.1\rceil = 9 > 8$, the whole line. Weighting returns a finite interval as long as the weight of a patch of this crop stays below 10 % of the total; the promise does not single out the crop, whose own coverage may be anything.

## P4

(a) Let $P'$ agree with $P$ except that for $x \in B$ the label is uniform on $A$. Samples of 500 from $P$ and $P'$ coincide unless a point falls in $B$, which has probability at most $500 \times 10^{-4} = 0.05$. Validity under $P'$ gives $\mathbb E_{P'}[\lambda(C(x) \cap A)/\lambda(A)] \ge 0.9$ for almost every $x \in B$. The fraction lies in $[0, 1]$ and depends on the sample only, so its expectation under $P$ is at least $0.9 - 0.05 = 0.85$. $A$ was arbitrary, a million units wide if one likes.

(b) Take $A = [0, 5]$ and let the probability of $B$ shrink to zero: the expected length of $C(x)$ within $[0, 5]$ is at least $0.9 \times 5 = 4.5$ at almost every non-atom. The sets are finite and nearly useless.

(c) Mondrian by crop gives up the single $x$ and keeps groups of positive probability. The normalised score keeps a marginal guarantee for all distributions, and is close to conditionally valid when $u(x)$ is proportional to the true scale and the shape of the error is the same everywhere. Kernel weights assume that the distribution of the score changes slowly with $x$.

## P5

(a) Conventions: the set is everything for $\alpha_t \le 0$ ($\mathrm{err}_t = 0$) and empty for $\alpha_t \ge 1$ ($\mathrm{err}_t = 1$). *Bounded:* each step moves the level by $+\gamma\alpha$ or $-\gamma(1 - \alpha)$, less than $\gamma$ in size. From $(0, 1)$ one step cannot leave $[-\gamma, 1 + \gamma]$; at or below 0 the step is upwards; at or above 1 it is downwards. So $\alpha_t \in [-\gamma, 1 + \gamma]$ for all $t$. *Telescoping:* $\alpha_{T+1} - \alpha_1 = T\gamma\,(\alpha - \overline{\mathrm{err}})$, hence $|\overline{\mathrm{err}} - \alpha| = |\alpha_{T+1} - \alpha_1|/(T\gamma) \le \max(1 + \gamma - \alpha_1,\ \gamma + \alpha_1)/(T\gamma)$, which is the claim.

(b) $(0.9 + 0.01)/(0.01\,T) \le 0.01$: $T \ge 9100$. $(0.9 + 0.05)/(0.05\,T) \le 0.01$: $T \ge 1900$.

(c) The whole line in nine steps of ten and the empty set in the tenth. The share of infinite sets (90 %) and the coverage of the finite ones (0) expose it.

## P6

(a) For a fixed calibration set $D$ the covered test points form a set $A(D)$, and $\tilde P(A(D)) \ge \hat P(A(D)) - d_\text{TV}(\hat P, \tilde P)$. Averaged over $D$ the first term on the right is the coverage for a test point from $\hat P$, whose likelihood ratio is $\hat w$ up to a constant; it is at least $1 - \alpha$ by the weighted result. The weights must not depend on $D$, or $\hat P$ would vary with $D$ and the weighted result would not apply.

(b) $\Phi(0.122/0.26) - \Phi(-0.734/0.26) = \Phi(0.47) - \Phi(-2.82) = 0.68$: a loss of 0.22. Allowed: $2\Phi(0.306/0.52) - 1 = 2\Phi(0.588) - 1 = 0.44$. The bound is for the worst event; this interval is not it.

(c) $\hat w(x)$ changes how often each input counts. The calibration errors at a given $x$ are centred on zero whatever their weight, and the test errors at the same $x$ are centred on 0.306. The exact ratio contains $\tilde p(y \mid x)/p(y \mid x)$, which depends on $y$.

---

## C1

$\delta = -2 \times 0.54\,\% = -1.08\,\%$ for the true depth relative to the one used. Bias $rE_\text{out}\,d\,\delta/(\pi(1 - d))$: for $r = 0.40$, $101.86 \times (-0.0108) = -1.10$; for $r = 0.20$, half of it, $-0.55$. ($101.86$ is the gain of Week 1.7 at reflectance 0.40; it is proportional to $r$.) Both exceed the half-width of 0.30. If that half-width is 1.645 standard deviations of a normal error, 9 % of the intervals cover at $r = 0.20$ and practically none at $r = 0.40$. Weighting by reflectance would shift the emphasis to darker or brighter patches of flight 1, where the error is still centred on zero. The change is in $P_{Y \mid X}$: measure the depth with a reference in flight 2.

## C2

Observed $354/400 = 0.885$. The scatter has two parts: $\sqrt{0.09\,(1/400 + 1/124)} = 0.031$. The deviation of $-0.015$ is half a standard deviation: no evidence. The effective sample size of the calibration, not the number of test patches, limits what this check can show; the binomial test of Week 1.2 alone would use 0.015 as the standard deviation.

## C3

Rank $\lceil 9 \times 0.9\rceil = 9 > 8$ for every field, hence the whole line. A hierarchical model (Week 1.10) estimates each field's error scale by shrinking its own estimate towards the common one. Used in the score, $|y - \hat\mu|/u_\text{field}$, with the scales fitted on separate patches, it allows one common quantile from all remaining patches: finite intervals, with a width that varies by field, and a marginal guarantee for patches drawn like the calibration patches. What is lost is the promise for each field; coverage within a field is then as good as the hierarchical model. If the patches of a field are correlated, or the next flight has new fields, the exchangeable unit is the field and not the patch.
