# Solutions — Week 5.7

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** Continuity. The larger of two means changes by no more than the means do, so a small error stays small. Which *action* attains the maximum is a discontinuous function of the means: at a tie an arbitrarily small change replaces one law by another, and the laws may differ in everything but their mean. The mean does not notice, because at the tie both candidates have the same one. A user who only needs the mean is not affected. A user who reads a quantile, a risk of failure or a variance off the distribution is: near a tie between a safe and a risky action those numbers can jump between iterations. If they matter for the decision, they belong into the criterion by which the action is chosen.

**Section 5.** In the model the path can be simulated, so $\mathcal E(\pi)$ can be computed for a policy that was never executed. The errors along the path in the world would need the world. It is safe because the identity is exact: it writes the full difference of the two values as a sum over the model's own occupancy. If the model is wrong about where the policy goes, it is wrong at some first state on its own path, and there $u$ is charged, with the largest consequence that one wrong transition can have, $\varrho\gamma/(1 - \gamma)$. What happens in the world afterwards is contained in $V^\pi$, the true value, which stands in the identity. All of this needs P2: if $u$ is too small at the state where the model goes wrong, nothing is charged.

---

## P1

(a) $m = 0.5 + 0.8\,m$, so $m = 2.5$.

(b) $v = 0.25 + 0.64\,v$, so $v = 0.25/0.36 = 0.694$; standard deviation 0.833.

(c) $W_1(\delta_0, \eta^\pi) = \mathbb E\,G = 2.5$, since the return is never negative and the only coupling with a point mass pairs every value with 0. After $k$ backups at most $2.5 \times 0.8^k$. Below 0.01 for $k > \ln 250/\ln 1.25 = 24.7$: 25 backups.

(d) None. They describe the return in one given world. The ignorance after 20 steps is the distribution over the reward probability, and with it over $m$ itself. It would be a second distribution, *of* the numbers above.

## P2

(a) Notes, section 2. The steps that must appear: one draw of $(R, S', A')$ for both sides; given $(S', A')$ an optimal coupling $(X, Y)$; the pair $(R + \gamma X, R + \gamma Y)$ has the right marginals, so its cost bounds $W_p^p$ from above; the reward cancels and $\gamma^p$ comes out; the average over $(S', A')$ is at most the maximum; root and supremum.

(b) The return satisfies $G(s, a) \overset d= R + \gamma G(S', A')$, so its law is a fixed point. Two fixed points $\eta, \nu$ with bounded moments have a finite distance $\delta = \bar d_p(\eta, \nu) = \bar d_p(\mathcal T^\pi\eta, \mathcal T^\pi\nu) \le \gamma\delta$, hence $\delta = 0$.

(c) The common draw of $A'$. The greedy action depends on the input, so the two sides may use different actions, and then $X$ and $Y$ come from laws that were never compared. Example: after a step without reward, action $a$ pays 0 and $b$ pays $\epsilon \pm 1$; in the second input $b$ pays $-\epsilon \pm 1$. Distance $2\epsilon$ (a shift). Greedy backups: $\gamma(\epsilon \pm 1)$ and a point mass at 0, at $W_1$ distance $\gamma\,\tfrac12[(1 + \epsilon) + (1 - \epsilon)] = \gamma$.

(d) One state, reward 0, inputs $\delta_0$ and $\delta_1$. After $k$ backups they are $\delta_0$ and $\delta_{\gamma^k}$: disjoint for every $k$ (if $\gamma > 0$), total variation 1. Total variation asks whether values coincide, not how far apart they are.

## P3

(a) Beta(46, 6), mean $46/52 = 0.885$. Total variance $0.885 \times 0.115 = 0.1021$; epistemic $0.1021/53 = 0.0019$; aleatoric 0.1002.

(b) $\sqrt{0.1002/100 + 0.0019} = 0.054$; independent: $\sqrt{0.1021/100} = 0.032$. The 100 landings are made by the same controller, whose success probability is unknown once, not 100 times.

(c) $H^2\tau^2 > H\sigma^2$ for $H > (0.2/0.05)^2 = 16$. At 40 steps: TS∞ $\sqrt{1600 \times 0.0025 + 40 \times 0.04} = \sqrt{5.6} = 2.37$; TS1 $\sqrt{40 \times 0.0025 + 1.6} = \sqrt{1.7} = 1.30$.

## P4

(a) $J(\pi; \hat P, r - \lambda u) = J(\pi; \hat P, r) - \lambda\mathcal E(\pi) \le J(\pi; P, r)$: the lower bound, for all $\pi$ at once. For the maximiser $\hat\pi$ of the left side and any $\pi$:
$$J(\hat\pi; P, r) \ge J(\hat\pi; \hat P, r - \lambda u) \ge J(\pi; \hat P, r - \lambda u) = J(\pi; \hat P, r) - \lambda\mathcal E(\pi) \ge J(\pi; P, r) - 2\lambda\mathcal E(\pi) .$$

(b) $\lambda = 9$. For the driver $\mathcal E = 0.02/0.1 = 0.2$: at most $2 \times 9 \times 0.2 = 3.6$ worse than the driver. For the other policy $\mathcal E = 1$: at most 18 worse. Values lie in $[0, 10]$, so the second statement is empty. The first says something only if the driver's own value is above 3.6. Against the driver there is a stronger and simpler competitor: imitate him.

(c) The maximiser was selected among many policies because its estimated value is high, which happens where the model errs in its favour. For a policy fixed beforehand the error of a model fitted to independent data has no preferred sign by selection; for the selected one it has. The penalised value avoids the problem because its inequality holds for all policies simultaneously, hence also for whichever is selected.

## P5

(a) First action: $-(0.6/0.9 - 1) = +0.333$. Second: $-(0.4/0.1 - 1) = -3$.

(b) $0.6 \times 0.333 - 0.4 \times 3 = -1.0$. Check: $0.3^2/0.9 + 0.3^2/0.1 = 0.1 + 0.9 = 1.0$.

(c) $+0.333$ at every step: $0.333/(1 - 0.95) = +6.67$. The stated value is too high.

(d) None. Their bound is for the value of the policy $\pi = \mu$, and (b) confirms it. The greedy policy is a different policy. An implementation that acts greedily and quotes the bound uses a theorem outside its conditions. In the lab this happens in all 24 runs on the mixed and narrow data.

## P6

(a) $0.4 + 1 > 0.5 + 0$: it plays B for ever and loses 0.1 per play. Its bonus does not shrink, because noise does not shrink with data.

(b) $2/\sqrt n < 0.1$ for $n > 400$. It stops after 400 plays of B, having lost about 40. (The estimated mean fluctuates by $1/\sqrt n$, so the actual number varies.)

(c) The first: the spread of the return in one world. The second is the uncertainty of a mean, which needs a posterior, counts, or an ensemble.

---

## C1

SE $= 3.79/2.776 = 1.365$; standard deviation of one difference $1.365\sqrt5 = 3.05$. $n \ge 7.85 \times 3.05^2/2^2 = 18.3$: 19 seeds (Week 4.13, Result 3). The normal formula is slightly optimistic for so few.

## C2

Expected score of $\mathcal N(0, k^2\sigma^2)$: $\tfrac12\ln2\pi\sigma^2 + \ln k + 1/2k^2$. Minus that of the right forecast: $\ln 3 + \tfrac1{18} - \tfrac12 = 0.654$ nats (Week 1.11). The 90 % interval is $\pm4.93$ true standard deviations: it covers practically everything. High coverage of an interval is not a merit; sharpness is missing.

## C3

Fixed part stays: $\sqrt{(0.556/10)^2 + 1^2} = 1.0015\,\%$. Treated as redrawn: $\sqrt{0.556^2 + 1^2}/10 = 0.114\,\%$, nine times too small (Week 1.5). TS1 makes the same mistake with a dynamics error that is constant in time.
