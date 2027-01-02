# Solutions — Week 2.9

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** In DSC: 0.077 against 0.063. Both forecasts are calibrated given their own value, so for both MCB is only the noise that the isotonic fit absorbs (0.0042 and 0.0038, with null means near 0.003), and the order of two such numbers means nothing. The base rate is the same, so UNC is the same. What the group labels add is the ability to separate low plots from healthy ones that share the same $\hat F$: that is discrimination. A forecaster can therefore have a faultless calibration term and still leave information unused, and the group errors of the globally calibrated forecaster appear here as missing discrimination, not as miscalibration.

**Section 4.** Every update, whichever group it serves and whatever it spoils elsewhere, lowers the mean squared error by at least $\varepsilon$, and the mean squared error cannot fall below that of $p^\ast$. Undoing a repair would require the potential to return to an earlier value, which it cannot. The sum of all group errors is not a potential: the update for maize removes one term and changes those of the illumination and view groups and of every intersection, and their sum can grow by more than the maize term fell. Example: four cells of share 0.25 with forecast 0.50 and $p^\ast = 0.1$ (wheat, sun), $0.8$ (wheat, shade), $0.9$ (maize, sun), $0.2$ (maize, shade). Sun and shade are in order, because their errors cancel within one level; wheat and maize are each off by 0.05, a sum of 0.10. Raising maize to 0.55 repairs maize and separates the levels: sun now has an error of 0.375 and shade of 0.325, and the sum is 0.75. The mean squared error has fallen all the same. A proof needs a quantity that *every* step moves in the same direction.

---

## P1

(a) $0.16 + 0.12 + 0.15 + 0.07 = 0.50$: $f_0$ is calibrated. Excess: $0.4 \times 0.01 + 0.2 \times 0.01 + 0 + 0.1 \times 0.04 = 0.010$.

(b) Group means: beet $0.28/0.6 = 0.4667$, wheat $0.22/0.4 = 0.55$, nadir $0.31/0.7 = 0.4429$, oblique $0.19/0.3 = 0.6333$. Residuals $-0.0333, +0.0500, -0.0571, +0.1333$. Gains $0.00067, 0.00100, 0.00229, 0.00533$.

(c) Oblique first: $0.01000 - 0.00533 = 0.00467$; the oblique cells now have 0.633. At level 0.50 only the two nadir cells are left. Beet there is one cell: $0.4 \times 0.10^2 = 0.00400$. Wheat: 0, its cell is right. Nadir: 0.00229 as before. The second update is on beet at level 0.50, not on nadir: $0.00467 - 0.00400 = 0.00067$.

(d) At most $0.010/0.001 = 10$. Two are made: an excess of 0.00067 leaves no gain of 0.001 to be had.

## P2

(a) For a shift $c$ on $S$: $\Phi(f) - \Phi(f') = \mathbb E[(2c(Y - f) - c^2)\mathbb 1_S] = \mu_S(2c\Delta_S - c^2)$, which equals $\mu_S\Delta_S^2 \ge \varepsilon$ for $c = \Delta_S$. Clipping moves $f'$ to the nearest point of $[0, 1]$; because $Y \in [0, 1]$, this does not increase $\lvert Y - f'\rvert$ for any case, so $\Phi$ does not rise.

(b) $\mathbb E[(Y - p^\ast)(p^\ast - f)] = \mathbb E\big[(p^\ast - f)\,\mathbb E[Y - p^\ast \mid x]\big] = 0$, so $\Phi(f) = \mathbb E(Y - p^\ast)^2 + \mathbb E(f - p^\ast)^2 \ge \mathbb E(Y - p^\ast)^2$. The total decrease is at most $\Phi(f_0) - \mathbb E(Y - p^\ast)^2 = \mathbb E(f_0 - p^\ast)^2$; with at least $\varepsilon$ per round, the number of rounds is at most $\mathbb E(f_0 - p^\ast)^2/\varepsilon$. If $f_0$ is calibrated, $f_0 = \mathbb E[Y \mid f_0] = \mathbb E[p^\ast \mid f_0]$ and $\mathbb E(f_0 - p^\ast)^2 = \mathbb E\,\mathbb V[p^\ast \mid f_0] \le \tfrac14$.

(c) At termination $\mu_{g,v}\Delta_{g,v}^2 < \varepsilon$. The sum is $\frac{1}{\mu_g}\sum_v\mu_{g,v}\lvert\Delta_{g,v}\rvert \le \frac{1}{\mu_g}\sum_v\sqrt{\mu_{g,v}\varepsilon} \le \frac{1}{\mu_g}\sqrt{m}\,\sqrt{\varepsilon\textstyle\sum_v\mu_{g,v}} = \sqrt{m\varepsilon/\mu_g}$.

(d) The same statements for the empirical distribution of that sample: termination, and small group errors *on the calibration cases*. For new cases a further argument is needed, a uniform bound over all forecasts the algorithm could have produced, or a held-out set.

## P3

(a) $\mathbb E[2c\Delta_S - c^2] = 2\Delta_S^2 - (\Delta_S^2 + s^2/n_S) = \Delta_S^2 - s^2/n_S$; multiply by $\mu_S$.

(b) Worth making: $n_S > 0.17/0.01 = 17$, so from 18 cases on. Three standard errors: $n_S \ge 9 \times 17 = 153$.

(c) A set holds $0.01/4 = 0.0025$ of the plots. The break-even needs $17/0.0025 = 6800$ plots, three standard errors $153/0.0025 = 61\,200$. A correction estimated from the set alone is out of reach for small intersections in most campaigns; only information borrowed from other groups or from a physical model can help there.

(d) The derivation used $\mathbb E\hat\Delta_S = \Delta_S$ for a set fixed in advance. The algorithm takes the set with the largest apparent gain among many, and the largest of many noisy values is, on average, one whose noise pointed outwards. The estimate of the selected set is biased away from zero, and the true gain is smaller than the formula says.

## P4

(a) $Z^2 = 200 \times 0.04^2/0.09 = 3.56$, $200 \times 0.03^2/0.21 = 0.86$, $200 \times 0.06^2/0.21 = 3.43$. $Q = 7.84$, just above 7.81: rejected at 5 %, $p = 0.049$.

(b) Numerator $200 \times (0.04 - 0.03 + 0.06) = 14$; variance $200 \times (0.09 + 0.21 + 0.21) = 102$. $Q = 196/102 = 1.92$, $p = 0.17$: not rejected. The single bin tests calibration in the large. The negative gap of the middle bin cancels part of the others, and the variance of all three bins is charged against what is left.

(c) $Q$ is linear in $n$ at fixed gaps: 15.69, $p = 0.0013$.

(d) $2\Phi(z) - 1 = 0.95^{1/174}$ gives $z = 3.62$. The lab's resampled value for its 174 overlapping sets, which are neither independent nor exactly normal, is 3.69.

## P5

(a) $\hat g = 0, \tfrac13, \tfrac13, \tfrac13, 1, 1$. $\bar S(p) = (0.01 + 0.64 + 0.09 + 0.25 + 0.16 + 0.01)/6 = 0.1933$. $\bar S(\hat g) = (\tfrac49 + \tfrac19 + \tfrac19)/6 = 0.1111$. $\mathrm{UNC} = 0.25$. Hence $\mathrm{MCB} = 0.0822$, $\mathrm{DSC} = 0.1389$, and $0.0822 - 0.1389 + 0.2500 = 0.1933$.

(b) $\hat g$ minimises $\sum_i(y_i - g_i)^2$ over all non-decreasing functions of $p$. The identity $g_i = p_i$ and the constant $g_i = \bar y$ are both such functions, so neither has a smaller mean Brier score.

(c) Six plots cannot say. Drawing outcomes from the forecasts themselves and recomputing gives a mean MCB of 0.11 for a calibrated forecaster with these six forecasts: the observed value is below it.

## P6

(a) Announced: $0.7 \times 20 \times 0.10 + 0.3 \times 5 = 1.4 + 1.5 = 2.9$ minutes. Realised: $0.7 \times 20 \times 0.35 + 1.5 = 4.9 + 1.5 = 6.4$ minutes. Reflying every shaded plot costs 5.0. Following the forecast is worse than ignoring it, and the forecast announces the opposite.

(b) Realised minus announced is $\mathbb E\big[20\,(Y - f)\,\mathbb 1\{f < 0.25\}\big] + \mathbb E\big[(5 - 5)\,\mathbb 1\{f \ge 0.25\}\big]$. The cost of reflying does not depend on $Y$, so an error of $f$ among reflown plots changes nothing that is paid.

(c) The mean residual is $0.35 - 0.10 = 0.25$. Every forecast in the region was at least 0, so every one is now at least 0.25: all shaded plots are reflown, at 5.0 minutes. The region "accept" is empty and the region "refly" has new members, with forecasts averaging 0.35 and frequency 0.35, next to the old ones with 0.45 and 0.70. The algorithm must recompute the residuals with the new regions: refly now has mean residual $0.3 \times 0.25 = 0.075$. Its correction leaves the announced and the realised cost as they are, and the question whether some of these plots could be accepted after all needs finer levels than two regions.

(d) Let $a(f)$ be the recommended action and $\pi$ any map of actions. In region $a$ the realised loss of action $\pi(a)$ differs from the announced one by $D_{\pi(a)}\,\mathbb E[(Y - f)\mathbb 1\{a(f) = a\}] = 0$. So the mean realised cost of $\pi(a(f))$ is $\mathbb E\,\ell(f, \pi(a(f))) \ge \mathbb E\,\ell(f, a(f))$, which is the realised cost of following the recommendation.

---

## C1

$37 \times 0.05 = 1.85$ rejections are expected if nothing is wrong; three are no evidence. Bonferroni: $0.05/37 = 0.00135$ per group. The bound adds the probabilities of the individual false rejections, which is valid for dependent events; overlap only makes it conservative. The resampled maximum of section 2 uses the dependence and is sharper.

## C2

Posterior mean of $\Delta$ under $\mathcal N(0, \tau^2)$ and $\hat\Delta \mid \Delta \sim \mathcal N(\Delta, s^2/n_S)$: factor $b = \tau^2/(\tau^2 + s^2/n_S) = 0.01/(0.01 + 0.01) = 0.5$. Averaged over groups, $\mathbb E[2b\hat\Delta\Delta - b^2\hat\Delta^2] = 2b\tau^2 - b^2(\tau^2 + s^2/n_S)$, which at the best $b$ is $\tau^4/(\tau^2 + s^2/n_S) \ge 0$: here 0.005, where the full shift ($b = 1$) gains $\tau^2 - s^2/n_S = 0$. The sign is guaranteed on average over the groups and for the right $\tau$, not for each group.

## C3

$\delta d = 0.001 \times 0.40 = 0.0004$, so $\delta F = -254.6 \times 0.0004 = -0.10$. The factor holds for reflectance 0.40 only. The data weight is $0.1225/(0.1225 + 0.0625) = 0.662$, so the posterior mean moves by $-0.067$; the posterior standard deviation is $0.35 \times 0.25/\sqrt{0.185} = 0.203$. The probability rises by about $0.399 \times 0.067/0.203 = 0.13$ (exactly: $\Phi(0.331) - 0.5 = 0.13$). One tenth of a per cent of band depth turns an even chance into 0.63.
