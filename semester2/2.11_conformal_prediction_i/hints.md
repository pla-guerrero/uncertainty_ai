# Hints — Week 2.11

## P1
1. The rank is taken among $n + 1$ scores: $k = \lceil (n+1)(1-\alpha) \rceil$.
2. $20 \times 0.9 = 18$; $21 \times 0.9 = 18.9$; $20 \times 0.95 = 19$; $20 \times 0.99 = 19.8$.
3. If $k > n$ no calibration score qualifies. A finite interval needs $(n+1)(1-\alpha) \le n$, that is $n + 1 \ge 1/\alpha$.

## P2
1. Let $T_{(k)}$ be the $k$-th smallest of all $n + 1$ scores. Show that $S_{n+1} \le S_{(k)}$ and $S_{n+1} \le T_{(k)}$ are the same event, by treating $S_{n+1} > S_{(k)}$ and $S_{n+1} \le S_{(k)}$ in turn.
2. $T_{(k)}$ does not change when the scores are permuted, so $P(S_i \le T_{(k)})$ is the same for every $i$. How many of the $n + 1$ scores are at or below $T_{(k)}$?
3. For (b): $Y_{n+1} \in C(X_{n+1})$ is the event $S_{n+1} \le \hat q$; then $k \ge (n+1)(1-\alpha)$ and $\lceil t \rceil < t + 1$.

## P3
1. Given the calibration set, $\hat q$ is fixed and the test score is independent of it.
2. $G(S_i)$ is uniform. The $k$-th smallest of $n$ uniform variables has density proportional to $u^{k-1}(1-u)^{n-k}$.
3. Variance of $\text{Beta}(a, b)$: $ab/\big((a+b)^2(a+b+1)\big)$, here close to $\alpha(1-\alpha)/(n+2)$. For (c) add the binomial variance $\alpha(1-\alpha)/m$.

## P4
1. For large $n$, $\hat q$ is the 0.9 quantile of the score in the mixed population.
2. (a): $\tfrac12\big(2\Phi(q) - 1\big) + \tfrac12\big(2\Phi(q/3) - 1\big) = 0.9$, that is $\Phi(q) + \Phi(q/3) = 1.9$. Try $q$ near 3.8: the dark group is then covered almost surely, so $\Phi(q/3) \approx 0.9$.
3. (b): the normalised score is $|\mathcal N(0, 1)|$ in both groups.

## P5
1. Score of each point: the larger of $\hat q_\text{lo} - y$ and $y - \hat q_\text{hi}$; negative when $y$ is inside the band.
2. $n = 9$: $k = 8$ for $\alpha = 0.2$ and $k = 9$ for $\alpha = 0.1$.
3. LAC keeps the labels with $\hat\pi \ge 1 - \hat q$. APS: order the labels by decreasing probability; the score of a label is the mass before it plus $U$ times its own.

## P6
1. The mean of the augmented sample is $(7 + y)/4$.
2. $k = \lceil 4 \times 0.75 \rceil = 3$: $y$ is in the set unless its score is strictly the largest of the four.
3. Solve $|3y - 7| \le \max\{|y + 3|, |y - 1|, |9 - y|\}$ separately for $y > 7/3$ and $y < 7/3$.

## C1
1. Week 1.2: Clopper–Pearson interval for 340 of 400.
2. What is the hypothesis "coverage 0.90" about: this calibration, or the procedure?
3. The coverage of one calibration with $n = 100$ is $\text{Beta}(91, 10)$; add the binomial variance of 400 test points.

## C2
1. Week 1.11: the interval score is width plus $2/\alpha$ times the distance by which the interval is missed.
2. Constant half-width 3.85 for both groups, against $1.645\sigma$ for each.
3. At $h = z\sigma$ with $z$ the 0.95 quantile the formula reduces to $(4/\alpha)\,\varphi(z)\,\sigma$.

## C3
1. Week 1.5: variance per pixel in DN$^2$ is $0.5 \times (\text{signal above dark}) + 4^2$; divide by 16 for the mean, and convert with 225 DN per unit radiance.
2. Weeks 1.1 and 1.7: $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$, so $u_F^2 = \big(u^2(L_\text{in}) + d^2u^2(L_\text{out})\big)/(1-d)^2$.
3. If the total is $2.04/1.645$ times the budget, the missing part is $u_F\sqrt{(2.04/1.645)^2 - 1}$; divide by $|\partial F/\partial d| = 254.6$.
