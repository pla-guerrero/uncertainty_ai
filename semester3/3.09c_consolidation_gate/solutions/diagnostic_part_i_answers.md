# Diagnostic for Part I — answers

1. $x = 1$ belongs to $u = 0$, where $dx/du = 0.5$. The density is $\varphi(0)/0.5 = 0.798$.
2. $-(x - \mu)/\sigma^2 = -1/0.25 = -4$.
3. Conditioning: $1 + \dfrac{0.36}{0.36 + 0.64}\,(2 - 1) = 1.36$. From the score: $x \sim \mathcal N(1, 1)$, its score at 2 is $-1$, and $2 + 0.64 \times (-1) = 1.36$.
4. Mean $2e^{-1} = 0.736$. The stationary variance is $0.6^2/2 = 0.18$, and at $t = 1$ it is $0.18\,(1 - e^{-2}) = 0.156$.
5. Expected 100 with standard deviation $\sqrt{1000 \times 0.1 \times 0.9} = 9.5$: both bins are 6.3 standard deviations high. Not compatible. The true value lies too often in the tails of the posterior: it is too narrow.
6. One measurement: $\sqrt{0.03^2 + 0.04^2}/2 = 0.025$. A hundred: $\sqrt{0.03^2/100 + 0.04^2}/2 = 0.020$. The error of the emulator is the same in all of them and does not average.
7. $1 - 0.8^2/(1 + 0.25) = 0.488$.
8. $\log 2 = 0.693$; each member has entropy 0.325; the difference is 0.368 nats. It is the mutual information between the label and the choice of the member.
9. $\tfrac12\log(1 + 0.04/0.01) = 0.80$ nats.
10. Mean 3, $s_n^2 = 16/5 = 3.2$. Ordinary bootstrap: $\sqrt{3.2/5} = 0.80$. Dirichlet weights: $\sqrt{3.2/6} = 0.73$.

**Prerequisite pointers.** Items 2, 3: Week 3.2, Result 2 (Tweedie's formula). Item 4: Week 3.3, Result 3 (Langevin dynamics). Item 5: Week 2.6 (simulation-based calibration). Item 6: Week 2.4, the measurement and the model-parameter error. Item 7: Week 2.1. Items 8, 9: Week 1.11, entropy and mutual information; Week 3.8, Result 3, for item 8. Item 10, first half: Week 1.3, bootstrap. Item 1 is the start of Week 3.10 and the second half of item 10 a result of Week 3.14; a wrong answer there costs nothing beyond the point.
