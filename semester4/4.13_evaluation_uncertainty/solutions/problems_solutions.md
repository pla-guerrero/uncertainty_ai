# Solutions — Week 4.13

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** He computed the correlation of the wrong quantity. The errors of each method are correlated within a flight mainly because the flight is hard or easy for both; that common part leaves the difference. What counts is the correlation of $D$ within flights, which measures whether the *advantage* of one method is a property of the flight. He would be right if the methods react differently to what distinguishes flights: one of them corrects for haze, say, or was trained on some of the flights. Then the interaction is large, and the difference has about one independent value per flight. The data decide: compute the intraclass correlation of the differences.

**Section 5.** The group with one training set and 20 seeds. Its error bar is $\sqrt{v_\text{init}/20}$ on average and the other group's $\sqrt{(v_\text{data} + v_\text{init})/20}$. The true errors are in the opposite order: $\sqrt{v_\text{data} + v_\text{init}/20}$ against $\sqrt{(v_\text{data} + v_\text{init})/20}$, test sample and search left aside. The smaller bar belongs to the larger error, and a reader who compares the two papers will trust the wrong one.

---

## P1

(a) $\sigma_D^2 = 0.0009 + 0.0144 = 0.0153$; $\rho_I = 0.0009/0.0153 = 0.0588$; design effect $1 + 49 \times 0.0588 = 3.88$.

(b) By plots $\sqrt{0.0153/300} = 0.0071$; with flights $0.0071 \times \sqrt{3.88} = 0.0141$, which is also $\sqrt{(0.0009 + 0.0144/50)/6}$. Effective number $300/3.88 = 77$.

(c) $1.96 \times 0.00714 = 0.014$ and $2.571 \times 0.01407 = 0.036$: a factor of 2.6, of which 1.97 is the design effect and 1.31 the small number of flights.

(d) $n_\text{eff} \to G/\rho_I = 6/0.0588 = 102$.

## P2

(a) $n\bar D = \sum_gT_g$ with independent $T_g$, so $\mathbb V[\bar D] = n^{-2}\sum_gv_g$. With common variance and correlation, $v_g = m_g\sigma_D^2 + m_g(m_g - 1)\rho_I\sigma_D^2$; the sum is $\sigma_D^2\big[n + \rho_I(\sum_gm_g^2 - n)\big]$. For equal sizes $\sum_gm_g^2 = nm$ and $\mathbb V[\bar D] = \frac{\sigma_D^2}n[1 + (m - 1)\rho_I]$.

(b) $E_g = T_g - m_g\bar D$ has mean $m_g\Delta - m_g\Delta = 0$. Its variance is $v_g - 2m_g\mathrm{Cov}(T_g, \bar D) + m_g^2\mathbb V[\bar D]$, with $\mathrm{Cov}(T_g, \bar D) = v_g/n$ by independence. Therefore
$$\mathbb E\hat V_0 = \frac1{n^2}\Big[\sum_gv_g\Big(1 - \frac{2m_g}n\Big) + \frac{\sum_gm_g^2}{n^2}\sum_hv_h\Big] .$$
Equal sizes: $m_g/n = 1/G$ and $\sum_gm_g^2/n^2 = 1/G$, so the bracket is $(1 - \frac2G + \frac1G)\sum v_g$. The factor is $G/(G - 1)$.

(c) $v_g \propto 28, 28, 28, 1036$, sum 1120. $\sum_gv_g(1 - 2m_g/n) = 84 \times 0.8 - 1036 \times 0.4 = -347.2$; $\kappa = 5200/10\,000 = 0.52$ gives $+582.4$. Ratio $235.2/1120 = 0.21$; with the factor $4/3$: 0.28. The large cluster has 70 % of the cases, pulls the mean to itself, and hides the deviation that carries nearly all the variance.

(d) A resample draws $G$ cluster means independently from the observed $\bar D_1, \dots, \bar D_G$. Given the data, one draw has variance $\frac1G\sum_g(\bar D_g - \bar D)^2$ and the mean of $G$ draws $\frac1{G^2}\sum_g(\bar D_g - \bar D)^2$. With $n = Gm$ and $E_g = m(\bar D_g - \bar D)$ this is $n^{-2}\sum_gE_g^2 = \hat V_0$.

## P3

(a) $G = 7.85(0.0004 + 0.01/m)/0.0004$: 27.5, 12.8 and 8.8, hence 28, 13 and 9 flights. Costs $28 \times 70 = 1960$, $13 \times 100 = 1300$, $9 \times 260 = 2340$ plots. The $t$ distribution adds two flights to each.

(b) The cost is proportional to $(\sigma_b^2 + \sigma_w^2/m)(60 + m) = 60\sigma_b^2 + \sigma_w^2 + \sigma_b^2m + 60\sigma_w^2/m$. The derivative $\sigma_b^2 - 60\sigma_w^2/m^2$ vanishes at $m^\ast = \sqrt{60 \times 0.01/0.0004} = 38.7$.

(c) $\Delta$ multiplies the number of flights and so the whole cost by a constant. It decides how many flights, not how each is best used.

## P4

(a) Stated $0.046/\sqrt{10} = 0.0145$; true $\sqrt{0.050^2 + 0.046^2/10} = 0.052$, 3.6 times as much. $\lambda = (0.050/0.046)^2 = 1.18$ and the coverage is $P(\lvert t_9\rvert < 2.262/\sqrt{12.8}) = 0.46$.

(b) $1 \times 20$: 0.051; $10 \times 2$: 0.019; $20 \times 1$: 0.015. The second is the one that also estimates both components.

(c) None. The test sample alone contributes 0.012. The test set has to grow first, or change with the training set.

## P5

(a) $0.004 \times 6 = 0.024$; $0.011 \times 5 = 0.055$; $0.019 \times 4 = 0.076$; $0.030 \times 3 = 0.090$; 0.48; 0.62. Only the first survives.

(b) Let $M_0 \ge 1$ of the $M$ nulls be true. If a true null is rejected, let the first such rejection be the $k$-th. The $k - 1$ before it were false nulls, so $k - 1 \le M - M_0$, and its p-value is at most $\alpha/(M - k + 1) \le \alpha/M_0$. The probability that any of the $M_0$ true nulls has such a p-value is at most $M_0 \cdot \alpha/M_0 = \alpha$ by the union bound. No independence was used.

(c) The threshold is $0.05/6 = 0.0083$; only A against D passes. A: $[1, 3]$; B and C: $[1, 4]$; D: $[2, 4]$.

(d) If the plan was written before the data were seen: that the planned difference is significant at 5 %, $p = 0.011$, uncorrected. The other five are then exploratory and are reported as such, corrected among themselves. If the plan cannot be shown, the reader is entitled to the family of six.

## P6

(a) Mean $-0.0170$, standard deviation 0.0138, standard error 0.0062; $t = -2.75$, $p = 0.052$; interval $-0.017 \pm 0.017$, from $-0.034$ to $+0.000$.

(b) The observed mean is $-0.085/5$. Patterns at least as extreme: the observed one and its mirror, and those with the sign of the 0.004 changed, which are more extreme. Four of 32: $p = 0.125$. The smallest possible value is $2/32 = 0.0625$: with five flights this test cannot reject at 5 %, whatever the data.

(c) For example: "Over five flights chain A had the smaller error in four; the mean difference was $-0.017$ (95 % $t$ interval $-0.034$ to $0.000$, flight as the unit; values per flight in Table 2)." No word "significant", and no number of plots next to the interval.

## C1

$u^2 = 0.10^2(1 + 1 - 2 \times 0.95) = 0.001$, $u = 0.032$. Without the correlation 0.141, 4.5 times as much. Pairing is the same cancellation as the common mode in the FLD's two bands (Weeks 1.1 and 1.6).

## C2

Thresholds $0.0083, 0.0167, 0.025, 0.033, 0.042, 0.05$. The first four pass ($0.030 \le 0.033$), 0.24 does not: four are rejected. Promised is that the expected share of false rejections is at most 5 %, if the p-values are independent or positively dependent in the sense of Week 1.4. Nothing is promised about each of them. Pairwise comparisons of common methods have statistics with correlations of both signs, so the condition is not automatic here; Holm needs none.

## C3

It is the uncertainty of the mean of five networks as an estimate of the mean over infinitely many seeds *on this data set*: $\mathbb Es^2 = v_\text{init}$. It omits $v_\text{data}$, the variance from the sample of training pixels, and the bias $b$. The mean squared error is $b^2 + v_\text{data} + v_\text{init}/5$ (Week 3.5). The same omission as in an error bar over seeds.
