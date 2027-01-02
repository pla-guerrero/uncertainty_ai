# Week 4.13 — Evaluation uncertainty

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $s^A_{gi}$ score of method $A$ on case $i$ of cluster $g$ (low is good); $D_{gi} = s^A_{gi} - s^B_{gi}$ the paired difference, $\Delta = \mathbb E D_{gi}$; $G$ clusters of $m_g$ cases, $n = \sum_gm_g$; $T_g = \sum_iD_{gi}$, $v_g = \mathbb V[T_g]$; $\sigma_b^2$, $\sigma_w^2$ variances of $D$ between and within clusters, $\sigma_D^2 = \sigma_b^2 + \sigma_w^2$; $\rho_I = \sigma_b^2/\sigma_D^2$ **intraclass correlation**; $\kappa = \sum_gm_g^2/n^2$; $R$ training sets, $S$ seeds per set; $v_\text{data}$, $v_\text{init}$ variances due to training set and seed (Week 3.5), here of a difference of scores; $z_q$, $t_{q,\nu}$ quantiles of the normal and Student distributions.

## 1. The problem

A table says that method A has an error of 0.112 and method B of 0.119. The claim drawn from it is about other fields, other flights and other training runs. Whether the table supports it depends on what was repeated: cases, clusters of cases, training sets, seeds. This week derives the error bar of a difference for a stated unit of repetition, its failure when the units are few, the size of experiment that a question needs, and what changes when many methods are compared. The lab then returns to tables of Semesters 3 and 4.

## 2. Result 1: the variance of a paired difference under clustering

**Assumptions.** **C1** Differences in different clusters are independent. **C2** $\mathbb E D_{gi} = \Delta$ for every case, and the sizes $m_g$ are fixed. Nothing is assumed about the dependence inside a cluster. For part (b): **C3** all $D_{gi}$ have variance $\sigma_D^2$ and any two in one cluster have correlation $\rho_I$.

**Claim.** With $\bar D = \frac1n\sum_{g,i}D_{gi}$,
$$\text{(a)}\quad \mathbb V[\bar D] = \frac1{n^2}\sum_gv_g, \qquad \text{(b)}\quad \mathbb V[\bar D] = \frac{\sigma_D^2}n\big[1 + (n\kappa - 1)\rho_I\big],$$
and for equal sizes $m$ the bracket is the **design effect** $1 + (m - 1)\rho_I$. (c) If the scores are $s^M_{gi} = \mu_M + c_g + t_{gi} + a^M_g + e^M_{gi}$ with independent terms, then $c_g$ and $t_{gi}$ do not enter: $\sigma_b^2 = \mathbb V[a^A] + \mathbb V[a^B]$ and $\sigma_w^2 = \mathbb V[e^A] + \mathbb V[e^B]$.

*Derivation.* (a) $n\bar D = \sum_gT_g$ is a sum of independent terms by C1. (b) $v_g = \sum_i\mathbb V[D_{gi}] + \sum_{i \ne j}\mathrm{Cov}(D_{gi}, D_{gj}) = \sigma_D^2\big[m_g + m_g(m_g - 1)\rho_I\big]$. Sum over $g$: $\sigma_D^2\big[n + \rho_I(\sum_gm_g^2 - n)\big]$, and $\sum_gm_g^2 = n^2\kappa$. Divide by $n^2$. (c) Subtract: $D_{gi} = (\mu_A - \mu_B) + (a^A_g - a^B_g) + (e^A_{gi} - e^B_{gi})$. Two cases of one cluster share the second bracket only. $\qquad\blacksquare$

**What it means.**

- **Pairing and clustering act on different variances.** Pairing removes the difficulty of the cluster ($c_g$) and of the case ($t_{gi}$), which both methods meet. Clustering counts what is left: the **interaction** $a^A_g - a^B_g$, the part of the difference that is the same for all cases of a flight.
- **The intraclass correlation of the scores is the wrong one.** In the lab's example (assumed variances) it is 0.65 for one score and 0.20 for the difference. Only the second enters.
- This is the effective sample size of Week 2.2, $N/[1 + (N - 1)\bar r]$, with the mean correlation $\bar r$ made of blocks, and the design effect of Week 2.14. $n_\text{eff} = n/[1 + (m - 1)\rho_I]$ tends to $G/\rho_I$ as $m \to \infty$.
- The mean over cases weights a cluster by its size. If $\Delta$ differs systematically with size, the mean over cases and the mean over clusters estimate different things (C2 fails). Say which one is meant.

> **Why?** A colleague finds an intraclass correlation of 0.7 in the errors of each method and concludes that the paired comparison has hardly more than one independent value per flight. What did he overlook, and in which situation would he be right after all?

## 3. Result 2: estimating it, and the bias with few clusters

Replace $v_g$ by the squared sum of residuals, $\hat V_0 = \frac1{n^2}\sum_g\big(\sum_i(D_{gi} - \bar D)\big)^2$: the **cluster-robust** estimator (CR0). Multiplying out the square gives the sum over single cases plus all products of pairs within a cluster, which is the form in Miller's paper.

**Claim.** Under C1 and C2,
$$\mathbb E\hat V_0 = \frac1{n^2}\Big[\sum_gv_g\Big(1 - \frac{2m_g}n\Big) + \kappa\sum_hv_h\Big] .$$
For equal sizes, $\mathbb E\hat V_0 = \big(1 - \tfrac1G\big)\mathbb V[\bar D]$, whatever the $v_g$. If $v_g$ is proportional to $m_g$ (no correlation), $\mathbb E\hat V_0 = (1 - \kappa)\mathbb V[\bar D]$.

*Derivation.* The sum of residuals of cluster $g$ is $T_g - m_g\bar D$, with mean $m_g\Delta - m_g\Delta = 0$. So its expected square is its variance, $v_g - 2m_g\mathrm{Cov}(T_g, \bar D) + m_g^2\mathbb V[\bar D]$. By C1, $\mathrm{Cov}(T_g, \bar D) = v_g/n$; and $\mathbb V[\bar D] = \sum_hv_h/n^2$. Sum over $g$: $\sum_gv_g(1 - 2m_g/n) + \sum_gm_g^2\,\sum_hv_h/n^2$. For equal sizes $m_g/n = 1/G = \kappa$ and the bracket is $(1 - 1/G)\sum v_g$. For $v_g = cm_g$: $\sum_gv_gm_g/n = cn\kappa = \kappa\sum_gv_g$. $\qquad\blacksquare$

The reason is that of "divide by $n - 1$": each cluster pulls the mean towards itself and so shrinks its own residual. Hence the **correction** $\hat V_1 = \frac G{G - 1}\hat V_0$ (CR1).

- **Equal sizes.** $\hat V_1$ is $s^2/G$ with $s^2$ the sample variance of the $G$ cluster means: a paired comparison with equal clusters *is* a $t$ test on the cluster means. If these are normal, $\bar D \pm t_{0.975,\,G-1}\hat V_1^{1/2}$ covers exactly 95 %.
- **Unbiased is not enough.** $\hat V_1$ has a relative standard deviation of $\sqrt{2/(G - 1)}$: 71 % for five clusters. With 1.96 in place of the $t$ quantile the coverage is $P(\lvert t_{G-1}\rvert < 1.96)$: 0.81, 0.88, 0.92, 0.94 for $G = 3, 5, 10, 50$. CR0 with 1.96 gives 0.75 for three.
- **Unequal sizes.** The large clusters carry the mean; $1/\kappa \le G$ is a rough count of those that do. In the cases computed here $G/(G - 1)$ corrects too little. With sizes 10, 10, 10 and 70 and $\rho_I = 0.2$, $\mathbb E\hat V_1$ is 28 % of the variance. In the lab, $G = 5$ with sizes in the ratio 1 to 16 covers 0.87 even with the $t$ quantile. Plan equal clusters, or analyse cluster means with equal weights.
- **The cluster bootstrap** (Week 1.3) resamples whole clusters. For equal sizes the variance of its mean is exactly $\hat V_0$, so its percentile interval has the same defect: 0.84 for five clusters in the lab. Resampling cases instead reproduces the naive error.
- **Ignoring clusters** is no better with more of them: for $m = 40$ and $\rho_I = 0.2$ the interval is too narrow by $\sqrt{8.8}$ and covers under one half at every $G$.

## 4. Result 3: size and power

**Assumptions.** **P1** Equal clusters with C1–C3. **P2** $\bar D$ normal with known variance. The test is two-sided at level $\alpha$ against $\Delta \ne 0$.

**Claim.** The power at $\Delta$ is at least $1 - \beta$ if
$$G \ \ge\ \frac{(z_{1-\alpha/2} + z_{1-\beta})^2}{\Delta^2}\Big(\sigma_b^2 + \frac{\sigma_w^2}m\Big), \qquad\text{or}\qquad n \ \ge\ \frac{(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma_D^2}{\Delta^2}\,\big[1 + (m - 1)\rho_I\big] .$$

*Derivation.* By Result 1, $\mathbb V[\bar D] = (\sigma_b^2 + \sigma_w^2/m)/G =: V$. For $\Delta > 0$ the test rejects if $\bar D/\sqrt V > z_{1-\alpha/2}$, or in the other tail, which only adds power. $\bar D/\sqrt V \sim \mathcal N(\Delta/\sqrt V, 1)$, so the first event has probability $\Phi(\Delta/\sqrt V - z_{1-\alpha/2})$. This is at least $1 - \beta$ if $\Delta/\sqrt V \ge z_{1-\alpha/2} + z_{1-\beta}$. Solve for $G$; multiply by $m$ for the second form. $\qquad\blacksquare$

- For 5 % and 80 % the factor is $(1.960 + 0.842)^2 = 7.85$.
- **Cases do not replace clusters.** As $m \to \infty$, $G$ tends to $7.85\,\sigma_b^2/\Delta^2$, not to zero.
- **How many cases per cluster?** If a cluster costs $c_g$ and a case $c_i$, minimise $G(c_g + mc_i) \propto (\sigma_b^2 + \sigma_w^2/m)(c_g + mc_i)$. The terms in $m$ are $\sigma_b^2c_im + \sigma_w^2c_g/m$, smallest at $m^\ast = \sqrt{(c_g/c_i)\,\sigma_w^2/\sigma_b^2}$.
- **Few clusters.** P2 fails when the variance is estimated. Use the noncentral $t$ distribution with $G - 1$ degrees of freedom; near ten clusters it asks for two more.
- **Read a null result through it.** The **minimum detectable difference** is about $(t_{0.975,\nu} + t_{0.80,\nu})\,\mathrm{SE}$. "No significant difference" from an experiment that could not have detected the difference of interest is a statement about the experiment.

## 5. Result 4: four sources, and why seeds are not enough

| Source | Redraw it by | If it is held fixed, the conclusion is about |
|---|---|---|
| Test cases | new plots, in new flights | this test set |
| Training sample | a new training set | the networks that this training set gives |
| Seed | new initialisation and order | this run |
| Hyperparameter search | a new search on each training set | this configuration |

**Assumptions.** **S1** $D_{rs} = \Delta + h + a_r + b_{rs} + \tau$, for training set $r = 1, \dots, R$ and seed $s = 1, \dots, S$: all terms independent with mean zero and variances $v_\text{hpo}$ ($h$, one search reused for all runs), $v_\text{data}$ ($a_r$), $v_\text{init}$ ($b_{rs}$) and $v_\text{test}$ ($\tau$, the error of the one test sample on which all networks are scored). **S2** for (c): all normal.

**Claim.** (a) $\mathbb V[\bar D] = v_\text{hpo} + v_\text{test} + \dfrac{v_\text{data}}R + \dfrac{v_\text{init}}{RS}$. (b) With one training set, the squared standard error computed from the $S$ seeds has expectation $v_\text{init}/S$ and misses $v_\text{hpo} + v_\text{test} + v_\text{data}$. (c) The 95 % $t$ interval over seeds then covers $\Delta$ with probability
$$P\Big(\lvert t_{S-1}\rvert < t_{0.975,\,S-1}\Big/\sqrt{1 + S\,\lambda}\Big), \qquad \lambda = \frac{v_\text{hpo} + v_\text{test} + v_\text{data}}{v_\text{init}} .$$

*Derivation.* (a) Average: $\bar D = \Delta + h + \tau + \frac1R\sum_ra_r + \frac1{RS}\sum_{rs}b_{rs}$, independent terms. (b) Given the training set, the search and the test sample, the $D_{1s}$ are $\Delta + h + a_1 + \tau$ plus independent $b_{1s}$. A constant does not change a sample variance, so $\mathbb Es^2 = v_\text{init}$: the same step as $\mathbb Es^2 = v_\text{init}$ for the spread of an ensemble in Week 3.5. (c) $\bar D - \Delta$ is normal with variance $(v_\text{init}/S)(1 + S\lambda)$ and independent of $s^2$, so $(\bar D - \Delta)/(s/\sqrt S)$ is $\sqrt{1 + S\lambda}$ times a $t_{S-1}$ variable. $\qquad\blacksquare$

- **More seeds make it worse.** The coverage for $\lambda = 1$ is 0.84, 0.68, 0.49 and 0.28 for 3, 5, 10 and 30 seeds. The interval closes in on the result of one training set.
- **Spend trainings on training sets.** For a fixed number $RS$ of trainings, (a) is smallest at $S = 1$. Two seeds per set are the price of estimating the two components separately.
- **$v_\text{test}$ is invisible in the scatter between runs too**, since all runs share the test sample. Estimate it from the cases, by Result 2, and add it. In the lab it is the larger part for one comparison of Week 4.4: 0.0038 against 0.0018 from eight training sets.
- Bouthillier et al. report for five deep-learning tasks that resampling the data is the largest of these sources, and recommend varying as many of them as possible, even when the search is run only once.
- **Resampled splits of one data set are not new data sets.** Training sets that overlap give correlated scores. If two splits have correlation $\rho$, $\mathbb Es^2 = \sigma^2(1 - \rho)$ and $\mathbb V[\bar D] = \sigma^2[\rho + (1 - \rho)/J]$ for $J$ splits, so $s^2$ must be multiplied by $\frac1J + \frac\rho{1 - \rho}$. Nadeau & Bengio propose $\rho = n_\text{test}/(n_\text{test} + n_\text{train})$, a heuristic: $\frac1J + \frac{n_\text{test}}{n_\text{train}}$. For four folds the standard error is 1.53 times $s/\sqrt4$.

> **Why?** Two groups compare the same methods with 20 trainings each. One uses one training set and 20 seeds, the other 20 training sets and one seed. Which group reports the smaller error bar, and which has the smaller error?

## 6. Result 5: many comparisons, and ranks

$K$ methods give $K(K - 1)/2$ pairs, times the number of benchmarks. For seven methods without any difference, a table with 21 uncorrected tests contains some $p < 0.05$ in 47 % of the lab's studies (66 % if the tests were independent).

**Holm's procedure.** Sort $p_{(1)} \le \dots \le p_{(M)}$; reject in this order as long as $p_{(k)} \le \alpha/(M - k + 1)$; stop at the first failure.

**Claim.** If every true null has $P(p \le u) \le u$, the probability of rejecting any true null is at most $\alpha$, under any dependence.

*Derivation.* Let $M_0 \ge 1$ nulls be true and let the first true null to be rejected be the $k$-th rejection. The $k - 1$ earlier ones were false nulls, so $k - 1 \le M - M_0$, and its p-value is at most $\alpha/(M - k + 1) \le \alpha/M_0$. Hence a false rejection implies that one of the $M_0$ true nulls has $p \le \alpha/M_0$, with probability at most $M_0\,\alpha/M_0$. $\qquad\blacksquare$

**Rank sets.** Take simultaneous $1 - \alpha$ intervals for all differences (Bonferroni over the pairs). For method $j$ let $B_j$ count the methods significantly better and $W_j$ those significantly worse. **Claim.** With probability at least $1 - \alpha$, all true ranks $1 + \#\{k: \theta_k < \theta_j\}$ lie in $[1 + B_j,\ K - W_j]$ at once.

*Derivation.* When all intervals cover, every significant sign is right. Then at least $B_j$ methods are truly better and at least $W_j$ truly worse, which leaves at most $K - 1 - W_j$ that are better. $\qquad\blacksquare$

- **The winner is flattered.** Among $K = 7$ equal methods with independent errors the best score lies on average 1.35 standard errors below the truth. Estimate the winner's score again on data that did not choose it.
- **A bootstrap share is not a confidence.** Among seven equal methods the winner of the lab's studies stays first in 51 % of resamples on average (Week 4.3: near ties the bootstrap distribution of a rank does not converge to the right one).
- **The family** is the set of comparisons from which you would have quoted any. Week 1.4's false discovery rate suits a screening; the family-wise rate suits a table whose every line will be cited.
- **Across benchmarks.** "A is better on tasks of this kind" makes the benchmark the cluster: one difference per benchmark, and the $t$ test of Result 2 with $G$ the number of benchmarks. Five benchmarks are five values.

## 7. What the tables of Semesters 3 and 4 support

Recomputed in the lab in small form with the unit the conclusion needs. Synthetic tasks throughout; differences are of the quantity in the table, ± one standard error over the unit (4.1: 95 % half-width).

| Conclusion | Unit | Number | Verdict |
|---|---|---|---|
| 4.1: boosting beats linear regression on random folds | 12 fields | $-17.1 \pm 3.2$ ($10^{-3}$, squared error) | survives |
| 4.1: the order is reversed on blocked folds (its table, one field) | 12 fields | $-2.5 \pm 5.1$; one field gave $+6.0$ | not resolved |
| 4.4: joint training better with a hidden cause, worse without | 8 training sets | $+0.050 \pm 0.002$, $-0.011 \pm 0.002$ | survives |
| 3.5: $5 \times 12$ epochs worse than $1 \times 60$, in distribution | 12 training sets | $+0.118 \pm 0.010$ nats | survives |
| 3.5: five times the cost improves the ensemble, in distribution | 12 training sets | $-0.046 \pm 0.014$; Holm 0.11 in a family of 24 | not resolved |
| 3.15: two coefficients beat the hybrid network | 12 campaigns | $-0.0076 \pm 0.0013$ (panels), $-0.0072 \pm 0.0025$ (field) | survives |
| 3.15: direct network against FLD | 12 campaigns | $+0.0097 \pm 0.0038$ (panels), $-0.0081 \pm 0.0045$ (field) | not resolved |
| 3.13: integrated variance reduction beats random choice | 12 problems | Holm at most 0.025 | survives |

The large differences were real. What failed were small differences read from a pooled number, and one sign taken from a single field.

## 8. Worked example

Two retrievals on six flights of 200 plots; $\sigma_b = 0.02$, $\sigma_w = 0.10$ (assumed), observed $\bar D = -0.020$.

1. $\sigma_D^2 = 0.0104$, $\rho_I = 0.038$, design effect $1 + 199 \times 0.0385 = 8.65$: a correlation that looks negligible. $n_\text{eff} = 139$ of 1200.
2. Standard error by plots 0.0029, by flights $\sqrt{(0.0004 + 0.00005)/6} = 0.0087$.
3. By plots $\lvert\bar D\rvert/\mathrm{SE} = 6.8$. By flights 2.31 against $t_{0.975,5} = 2.57$: $p = 0.069$, interval $-0.020 \pm 0.022$.
4. Six flights detect 0.030 with 80 % power. To detect 0.020: nine flights by the formula, eleven with the $t$ distribution. With 10 000 plots each, still ten.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| C1, independent clusters | Flights of one day share a calibration: the day is the cluster. Blocks of one field share the field |
| C2, one $\Delta$ | The mean over cases depends on the mix of clusters; report by stratum |
| Equal sizes | CR1 is too small when large clusters carry the mean; fewer effective clusters than $G$ |
| Normal cluster means | The $t$ interval is approximate; skewed scores under strong shift (Week 3.5) are the bad case. A sign-flip test needs only symmetry, and with $G$ clusters its two-sided p-value cannot be below $2/2^G$ |
| S1, independent sources | A method whose variance depends on the training set: report components per set |
| Family fixed in advance | Corrections cover what you counted, not what you tried |

## 10. Common misconceptions

1. *"We have 1200 plots, the error bars are tiny."* The plots measure six flights.
2. *"The error bars overlap, so there is no difference."* Bars of single scores contain the shared difficulty. Look at the paired difference.
3. *"Averaged over ten seeds"* is not "repeated ten times". It is one experiment with a quieter last step.
4. *"Use cluster-robust errors and the problem is solved."* With five clusters they are biased and noisy; use the $t$ quantile and say that there are five.
5. *"Not significant, so equal."* Give the interval and the detectable difference.

## 11. A reporting rule

State the population, the unit, and the number of units; the paired difference with its interval over that unit; which sources were redrawn and which were held fixed; the family and its correction. If there are fewer than about six units, list them.

## 12. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Clustered paired variance | $n^{-2}\sum v_g = \frac{\sigma_D^2}n[1 + (m - 1)\rho_I]$ | independent clusters; equal correlation for the second form |
| Bias of CR0 | factor $1 - 1/G$ for equal sizes; $1 - \kappa$ if $v_g \propto m_g$ | common mean |
| Size | $G \ge (z_{1-\alpha/2} + z_{1-\beta})^2(\sigma_b^2 + \sigma_w^2/m)/\Delta^2$ | equal clusters, large $G$ |
| Sources | $v_\text{hpo} + v_\text{test} + v_\text{data}/R + v_\text{init}/RS$ | additive, independent |
| Holm; rank sets | family-wise error at most $\alpha$; all ranks covered | valid p-values; simultaneous intervals |

- Clustered errors, paired differences and sample size for model evaluations: Miller (arXiv:2411.00640). Sources of variance: Bouthillier et al. (arXiv:2103.03098).
- Resampled splits: Nadeau & Bengio, *Inference for the generalization error*, Machine Learning (2003). Holm, *A simple sequentially rejective multiple test procedure*, Scandinavian Journal of Statistics (1979). Few clusters: Cameron & Miller, *A practitioner's guide to cluster-robust inference*, Journal of Human Resources (2015). Design effect: Kish, *Survey Sampling* (1965).
- Library: `statsmodels` OLS on a constant with `cov_type="cluster"` gives CR1 (checked in the lab).
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (lab results).
