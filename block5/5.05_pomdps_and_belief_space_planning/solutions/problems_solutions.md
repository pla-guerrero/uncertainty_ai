# Solutions — Week 5.5

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 4.** Fix a plan: what to do now and after every possible reading. If the plot is healthy, this plan has some expected return; if it is stressed, another. These two numbers do not depend on what anybody believes. Before the plan starts, its expected return is the average of the two numbers with the probabilities of the two states, which is linear in the belief. The non-linear posterior is needed to *choose* the best continuation after a reading, not to *evaluate* a plan that is already fixed. Choosing is the maximum over plans, and that is where the curvature, here the kinks, comes from.

**Section 6.** He compared what each planner says it will obtain, not what it obtains. QMDP's number is an upper bound on the optimal value, so it must be at least as high as the true return of every policy, its own included. A high number means that the bound is loose, or that the problem is easy. In the worked example QMDP states $-0.5$ and obtains $-8$, less than deciding at once. The comparison has to be made on simulated or flown returns, under the same model, on the same episodes.

---

## P1

(a) $0.25 \times 0.9 + 0.75 \times 0.1 = 0.30$, leading to $0.225/0.30 = 0.75$; "healthy" $0.70$, leading to $0.025/0.70 = 0.036$.

(b) Healthy plot: $-1 + 0.1 \times (-10) = -2$. Stressed plot: $-1 + 0.1 \times (-30) = -4$. The vector is $(-2, -4)$.

(c) $2 + 2b < 30b$ for $b > 2/28 = 0.071$; $2 + 2b < 10 - 10b$ for $b < 8/12 = 0.667$. At $b = 0.25$: $V_1 = -2.5$ (with the 0.8 sensor: $-4$).

(d) $-0.5$; hover; $-0.5 - 7.5 = -8$. **None of the three changed.** The optimal value did, from $-4$ to $-2.5$, and so did the range in which looking is optimal, from $(0.115, 0.5)$ to $(0.071, 0.667)$.

## P2

(a) $P(s', o \mid h, a) = \sum_s P(s \mid h, a)\,T(s' \mid s, a)\,O(o \mid s', a)$ by the Markov assumptions. The action is a function of $h$ (and of independent randomisation), so given $h$ it says nothing about $s$: $P(s \mid h, a) = P(s \mid h) = b(s)$. If the action had been chosen by somebody with other information about the state, this step would fail and the action itself would be evidence. Divide by the sum over $s'$:

$$\tau(b, a, o)(s') = \frac{O(o \mid s', a)\sum_s T(s' \mid s, a)b(s)}{P(o \mid b, a)} .$$

(b) $n = 0$: $V_0(b) = \max_{\alpha \in \Gamma_0}\alpha \cdot b$ is given. Step: $P(o \mid b, a)V_{n-1}(\tau) = \max_{\alpha \in \Gamma_{n-1}}\sum_{s'}\alpha(s')O(o \mid s', a)\sum_sT(s' \mid s, a)b(s)$, because the normaliser cancels and is positive, so that it can be taken inside the maximum. This is $\max_\alpha\sum_s b(s)g^\alpha_{a,o}(s)$ with $g^\alpha_{a,o}(s) = \sum_{s'}T(s' \mid s, a)O(o \mid s', a)\alpha(s')$. Summing over $o$ and exchanging sum and maxima,

$$V_n(b) = \max_{a, \kappa}\sum_s b(s)\Big[r(s, a) + \gamma\sum_o g^{\kappa(o)}_{a,o}(s)\Big], \qquad \kappa: \mathcal O \to \Gamma_{n-1} .$$

The bracket is a vector that does not depend on $b$; there are at most $\lvert\mathcal A\rvert\,\lvert\Gamma_{n-1}\rvert^{\lvert\mathcal O\rvert}$ of them, a finite number. The maximum of finitely many linear functions is piecewise linear and convex.

(c) The expected return of one complete conditional plan, as a function of the true state.

## P3

(a) $\sum_oP(o \mid b, a)\tau(b, a, o) = \bar b$, and $V_{n-1}$ is convex: Jensen gives $\sum_oP\,V_{n-1}(\tau) \ge V_{n-1}(\bar b)$. With $\alpha$ optimal at $\bar b$, the gap is $\sum_oP(o \mid b, a)[V_{n-1}(\tau) - \alpha \cdot \tau]$, a sum of non-negative terms. It is zero if and only if $\alpha$ is optimal at every posterior that can occur: no reading changes the plan.

(b) The final decision flips at odds $0.25/0.75 = 1/3$. A reading multiplies the odds by 4 or $1/4$. The reading "stressed" flips "leave" if the prior odds exceed $1/12$, that is $b > 1/13 = 0.077$. The reading "healthy" flips "treat" if the prior odds are below $4/3$, that is $b < 4/7 = 0.571$. The gross value is positive for $0.077 < b < 0.571$. Looking is optimal only for $0.115 < b < 0.5$: in the two strips between, a reading can change the decision but not by enough to pay for itself.

## P4

(a) Assume $V_{n-1}(b) \le \sum_sb(s)V^\text{MDP}_{n-1}(s)$; for $n - 1 = 0$ it is "a maximum of averages is at most the average of maxima". Then $\sum_oP(o \mid b, a)V_{n-1}(\tau) \le \sum_o\sum_{s'}P(o \mid b, a)\tau(s')V^\text{MDP}_{n-1}(s') = \sum_{s'}\bar b(s')V^\text{MDP}_{n-1}(s')$, so each bracket of the Bellman equation is at most $\sum_sb(s)Q^\text{MDP}_n(s, a)$. Maximising over $a$ gives the claim, and $\max_a\sum_sb(s)Q^\text{MDP}_n(s, a) \le \sum_sb(s)V^\text{MDP}_n(s)$ closes the induction.

(b) It rates leave and treat at $-7.5$ and look at $-1$: it looks, and then decides correctly at 0.571 and 0.077. It obtains $-4$, the optimum, without having valued the reading.

(c) After the first reading it rates treat at $-4.29$ (at 0.571) or leave at $-2.31$ (at 0.077) against $-1$ for another look, so it always looks twice. Pairs of readings, joint probabilities (stressed, healthy): two "stressed" $(0.16, 0.03)$, treat, cost 0.3; mixed $(0.08, 0.24)$, back at $b = 0.25$, cost 2.4; two "healthy" $(0.01, 0.48)$, leave, cost 0.3. Sum 3.0, plus 2 for the looks: $-5$. The optimal planner also may look twice and does not: one look and the decision give $-4$. The beliefs after one reading, $4/7$ and $1/13$, are the end points found in P3(b), where a further look has gross value exactly zero; QMDP pays 1 for it.

## P5

(a) Deciding at once: leave, cost $10 \times 0.1 = 1$. After "stressed" (probability $0.08 + 0.18 = 0.26$) the belief is $0.08/0.26 = 0.308 < 0.5$: still leave. After "healthy" it is lower still. No reading changes the action, so the gross value is 0.

(b) Two "stressed" readings have joint probabilities $0.1 \times 0.64 = 0.064$ and $0.9 \times 0.04 = 0.036$; the belief is 0.64, so the action changes to treat. The gain is $10 \times (0.064 - 0.036) = 0.28$. No other outcome changes the action. Gross value 0.28. The values of two looks, 0 and 0, do not add up to the value of both.

(c) Look once. If the reading is "healthy", leave: a second look could bring the belief back to 0.1 at most and not change the action. If it is "stressed", look again and treat only if it says "stressed" again. Expected price $p(1 + 0.26)$; the plan beats deciding at once for $p < 0.28/1.26 = 0.222$. A planner that looks one step ahead sees value 0 and never starts.

## P6

(a) Hold $\to -1$ and down $\to -3$. Below a node that holds one state the best action is the one that is right for this state, with cost 0; the root average therefore contains only the price of the action. The noise decides which states would be compatible with a reading. A node that is not allowed to hold several states has no use for it. These are the QMDP values.

(b) Holding has the better value as long as neither final action is rated above $-1$, that is as long as $100b > 1$ and $30(1 - b) > 1$. The vehicle stays at 40 m and looks until its exact belief, updated outside the tree, leaves the range $0.01 < b < 0.967$, or until it has used the twelve looks. In the lab it takes 11.6 looks on average and returns about 15 less than the optimum.

(c) The insertion of every arriving state into existing children with weight $O(o \mid s', a)$, followed by drawing the state to continue from out of the weighted list.

---

## C1

Variance of the mean of three readings. (a) Planner: $0.0625/3 = 0.0208$, $D = 0.25/0.0208 = 12$, error $\Phi(-\sqrt{12}/2) = 4.2\,\%$. (b) Truth: $0.04 + 0.0208 = 0.0608$, $D = 4.11$, error $\Phi(-1.014) = 15.5\,\%$. (c) $D = 0.25/0.04 = 6.25$, error $\Phi(-1.25) = 10.6\,\%$. Infinitely many looks with this calibration are worse than what the planner believes to have after three. The remedy is a look at a reference, not at the plot.

## C2

Deciding now costs 7.5, and with the state known 0: $\mathrm{EVPI} = 7.5$. QMDP's rating of a look is $V_0 + \mathrm{EVPI} - 1 = -7.5 + 7.5 - 1 = -1$. It credits every step, hovering included, with the full value of perfect information. The reading is worth 4.5 (gross), 60 % of that.

## C3

Variance ratio $(1.54/0.80)^2 = 3.7$. With $m = 25$, $1 + 24\rho = 3.7$ gives $\rho = 0.11$. Equivalent number of independent plots: $2000/3.7 = 540$. A small correlation, a factor of nearly four in the variance: the plots of a flight share one draw of the calibration error. (The two half-widths use slightly different $t$ quantiles, which does not matter at this precision.)
