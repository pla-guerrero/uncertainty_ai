# Solutions — Week 5.8

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** Sound: if the wrong commands were independent, a row would contain at least one with probability $1 - 0.999^{100} = 0.095$, as long as the drone is still in the states of the recordings; a wrong command that comes first does come in one of them. Left out is what happens after it. From there the drone is in states that were not recorded, where the 99.9 % was not measured. If it cannot return, one wrong command costs all remaining decisions: 4.9 decisions per row on average instead of 0.1. "One row in ten contains an error" and "on average a tenth of one decision is lost" are different statements, and only the first was supported.

**Section 3.** A very good expert stays on the path, so his recordings contain no deviations, and no example of how a deviation is corrected. The *task* is recoverable (small $u$: the expert, placed off the path, comes back to it), but the *clone* does not know how. In the steering task the offsets of millimetres are far below the scatter of the recorded commands, so the regression cannot determine the feedback gains. Remedy without an interactive expert: disturb the recording. Start flights off the line, or add noise to the executed commands while recording the commands the expert *intended*. The expert's corrections are then in the data. The price is worse flights during recording, and the disturbances must be of the size of the learner's later errors.

---

## P1

(a) $1 - (1 - 0.002)^t$. The blank in the cost is $0.998\,(1 - 0.998^{100})$, the sum of the survival probabilities times $\epsilon$. With $0.998^{100} = 0.8186$ the sum is $0.998 \times 0.1814/0.002 = 90.54$, and the cost is $100 - 90.54 = 9.46$.

(b) $0.002 \times 100 \times 101/2 = 10.1$; $T^2\epsilon = 20$. The cruder bound is reached by a learner that errs only at the first step, with probability $T\epsilon = 0.2$: its average error is 0.002, and its cost is $0.2 \times 100 = 20$.

(c) 0.002 after every step, whatever the state before: from *on* it leaves with probability $\epsilon$, from *off* it fails to return with probability $\epsilon$. Expected cost $T\epsilon = 0.2$. The wrong action costs one step, after which the expert is back: $u = 1$, and the bound $uT\epsilon = 0.2$ is attained.

(d) $T - t + 1$: all remaining steps. Hence $u = T$, and the bound of DAgger is $T^2\epsilon$ again. DAgger gains nothing: its additional data come from states in which no action helps.

## P2

(a) Assumptions I1 to I3 and the derivation of notes section 2. Needed: the coupling with common random numbers; equality of the runs before the first disagreement $\tau$; $P(\tau = t) \le \epsilon_t$, because the learner's state at $\tau$ is a state of the expert; at most $T - t + 1$ extra cost.

(b) $\sum_{t=1}^T\big[V_{t+1}^\ast(s_{t+1}) - V_t^\ast(s_t)\big] = -V_1^\ast(s_1)$ with $V_{T+1}^\ast = 0$, and $\mathbb E V_1^\ast(s_1) = J(\pi^\ast)$. Adding the learner's costs, $J(\hat\pi) - J(\pi^\ast) = \mathbb E_{\hat\pi}\sum_t\big[c(s_t, a_t) + V_{t+1}^\ast(s_{t+1}) - V_t^\ast(s_t)\big]$, and conditioning on $(s_t, a_t)$ turns the first two terms into $Q_t^\ast(s_t, a_t)$.

(c) The bracket $Q_t^\ast - V_t^\ast$ is 0 if $a_t = \pi^\ast(s_t)$ and at most $u$ otherwise. **Recoverability enters here:** without it the bracket is bounded only by the remaining horizon. So $J(\pi_i) - J(\pi^\ast) \le u\sum_tP_{d_t^{\pi_i}}(\pi_i \ne \pi^\ast) \le uT\,\ell_i(\pi_i)$. **Own states enter here:** the loss is taken under $d^{\pi_i}$, which is the distribution DAgger collects in round $i$; cloning controls the loss under $d^{\pi^\ast}$ only. Finally $\min_i\ell_i(\pi_i) \le \frac1N\sum_i\ell_i(\pi_i) \le \epsilon_N + \gamma_N$ by the no-regret property.

## P3

(a) The mean, $(0.7 - 0.3) \times 0.24 = 0.096$: too little to either side. Residual loss $4 \times 0.7 \times 0.3 \times 0.24^2 = 0.0484$, a root mean square of 0.22. The absolute loss gives the median, $+0.24$, which is a demonstrated action. For one action dimension that is a repair of a kind. It always takes the more frequent side, and for vectors a componentwise median can again be an action nobody took.

(b) Given $a$, $a_t \sim \mathcal N(ta, (1 - t)^2)$. Log-odds $2tma_t/(1 - t)^2$, probability of $+m$ equal to the logistic function of it, and $\mathbb E[a \mid a_t] = m\big(2P(+m \mid a_t) - 1\big) = m\tanh\big(tma_t/(1 - t)^2\big)$. The centre repels once $tm^2 > (1 - t)^2$. For $m = 1$: $t^2 - 3t + 1 = 0$, $t = 0.382$. For $m = 0.5$: $t^2 - 2.25t + 1 = 0$, $t = 0.610$. Modes that are closer together separate later.

(c) $\sqrt9 \times 0.24 = 0.72$ against $9 \times 0.24 = 2.16$: a third, with a mean of zero.

## P4

(a) $k = \lceil 20 \times 0.9\rceil = 18$, the second largest score. The false-alarm probability is $1 - 18/20 = 0.10$ exactly, within the general limits $0.05$ and $0.10$. For $\alpha = 0.01$: $k \le n$ needs $n + 1 \ge 100$, $n = 99$ episodes.

(b) $1 - 0.9^8 = 0.57$.

(c) $P(\text{alarm}) = 0.2 \times 0.6 + 0.8 \times 0.1 = 0.20$; $P(\text{failure} \mid \text{alarm}) = 0.12/0.20 = 0.60$; $P(\text{failure} \mid \text{no alarm}) = 0.08/0.80 = 0.10$. None of the three is guaranteed. The 10 % false alarms were guaranteed for the nominal conditions, and the conditions are new.

(d) Failed episodes of that kind, exchangeable with future ones, at least $n' + 1 \ge 1/0.1$, so 9. The threshold is the $\lfloor0.1(n' + 1)\rfloor$-th smallest of their maxima; a new failure of this kind falls below it with probability at most 0.1. The false-alarm rate is then whatever it is. One threshold can guarantee one of the two rates, and whether both are acceptable depends on how well the score separates.

## P5

(a) $\mathbb E(Qy - D)^2 = y^2\,\mathbb E[Q^2] - 2yD\bar Q + D^2$ is smallest at $y = w^2 = D\bar Q/\mathbb E[Q^2] = D/\big(\bar Q(1 + v^2)\big)$, with minimum $D^2\big(1 - \bar Q^2/\mathbb E[Q^2]\big) = D^2v^2/(1 + v^2)$. The mean distance is $D/(1 + v^2)$: on average the block stops *short*. Long pushes miss by more when $Q$ is large, and the quadratic loss shies away from them.

(b) $0.645/\sqrt{1.416} = 0.54$ m and $0.067$ m.

(c) $v^2 = 4 \times 0.042^2 + 0.064^2 - 4 \times 0.84 \times 0.042 \times 0.064 = 0.00212$: $v = 0.046$. Without the correlation $\sqrt{0.01115} = 0.106$. The distances determine $\kappa^2/\mu$ better than either parameter, and that is what the push needs. (The lab finds 0.045 from the posterior draws. The 5 % variation of the floor comes on top for the next push.)

## P6

(a) $s = \int_0^v\dfrac{v'\,dv'}{\mu g + c_dv'} = \dfrac{v}{c_d} - \dfrac{\mu g}{c_d^2}\ln\Big(1 + \dfrac{c_dv}{\mu g}\Big) = \dfrac{v^2}{\mu g}\,\dfrac{z - \ln(1 + z)}{z^2}$. Without drag $s = v^2/(2\mu_\text{eff}g)$, so $\mu_\text{eff} = \mu z^2/\big(2(z - \ln(1 + z))\big)$. With $z - \ln(1 + z) = \tfrac12z^2(1 - \tfrac23z + \dots)$: $\mu_\text{eff} \approx \mu(1 + \tfrac23z)$.

(b) $z = 0.136$ and $0.272$; $\mu_\text{eff} = 0.327$ and $0.353$. Two noise-free distances at different speeds reveal it, because no single $\mu$ reproduces both: one unknown, two numbers, one free direction. One distance cannot. With an unknown gain $\kappa$, two distances still do: without drag their ratio is the squared ratio of the commanded speeds, whatever $\mu$ and $\kappa$ are. With the floor's variation of 5 % per push, a change of 8 % between the speeds is easily overlooked.

(c) $\mu_\text{eff} = 0.353$ gives $\sqrt{2 \times 0.353 \times 9.81 \times 1} = 2.63$ m/s, where $z = 0.895$; the block slides 0.75 m.

(d) Its data are drawn from the simulator without drag. It tests whether the algorithm inverts that simulator. The real block does not occur in the test.

---

## C1

$(1 - \epsilon)^{3000} = 0.05$ gives $\epsilon \le 1 - 0.05^{1/3000} = 0.0010$ (the "rule of three"). Cost bound $0.0010 \times 5050 = 5.0$ steps of 100: perfect agreement on 3000 states still allows a policy that is off for 5 % of the time. With 30 complete flights the independent unit is the flight. What the data bound is the probability that a flight of the expert contains a disagreement: at most $1 - 0.05^{1/30} = 0.095$. By the coupling argument this is also a bound on the probability that the learner ever departs, so the cost is at most $0.095 \times 100 = 9.5$ steps.

## C2

Only $Q \propto \kappa^2/\mu$. The likelihood is constant along the curves $\kappa^2/\mu = \text{const}$; on them the posterior is the prior, cut off by the prior box, and it does not shrink with more pushes. This is the confounding of Week 2.6 with a parameter in the place of the discrepancy. The 1 m push does not suffer, because without drag it needs $Q$ and nothing else. A task that depends on $\mu$ separately, such as holding the block on a slope, would.

## C3

$P(\mathrm{Bin}(40, 0.1) \ge 9) = 0.015$ if the false-alarm probability were exactly 0.1. For a threshold from a finite calibration set it is itself a random variable (Week 2.11): with $n = 99$ it is a $\mathrm{Beta}(10, 90)$ variable, and the probability of 9 or more alarms rises to 0.036. Evidence, not proof, and only if the flights count as independent. To look after every flight, bet against the hypothesis "rate at most 0.1" with a test martingale (Week 1.4; used for monitoring in Week 4.11), and allow for the uncertainty of the threshold by testing against a somewhat larger rate.
