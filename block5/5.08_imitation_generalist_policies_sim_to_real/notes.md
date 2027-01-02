# Week 5.8 — Imitation, generalist policies, sim-to-real

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 12. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $T$ horizon (number of steps); $s_t$, $a_t$ state and action at step $t$; $c(s, a) \in [0, 1]$ step cost; $J(\pi) = \mathbb E_\pi\sum_{t=1}^Tc(s_t, a_t)$; $\pi^\ast$ the **expert**, $\hat\pi$ the **learner**; $d_t^\pi$ the distribution of $s_t$ under $\pi$; $V_t^\ast$, $Q_t^\ast$ the expected cost from step $t$ to $T$ when the *expert* acts from $t$ on, or after action $a$ at $t$; $u$ recoverability constant; $\Pi$ policy class; $m$ distance of a mode from the middle; $S$ score of an episode, $\hat q$ alarm threshold; $\theta$ simulator parameters; $\mu$, $\kappa$, $c_d$ friction coefficient, pusher gain, drag coefficient.

## 1. The problem

A policy can be learned from recordings of an expert, which is regression from states to actions. The difference to the regressions of earlier weeks is that the predictions choose the next inputs. The data are drawn from the expert's states and the policy is used in its own: a covariate shift (Week 3.7) that the learner causes itself. This week measures what it costs (section 2), what removes it (section 3), what happens when the expert has several good actions (section 4), how a policy can report that it is in trouble (sections 5 and 6), and how a simulator is tied to the real world (section 7).

Numbers marked "lab" come from small networks and scripted demonstrations. No pretrained policy and no robot was used.

## 2. Result 1: cloning compounds its errors

**Behaviour cloning** fits $\hat\pi$ to the expert's actions in the expert's states. Its error at step $t$ is $\epsilon_t = P_{s \sim d_t^{\pi^\ast}}\big(\hat\pi(s) \ne \pi^\ast(s)\big)$, and $\epsilon = \frac1T\sum_t\epsilon_t$.

**Assumptions.** **I1** Learner and expert act in the same Markov decision process with step costs in $[0, 1]$. **I2** The expert is deterministic; the learner may randomise, independently at each step given the state. **I3** $\epsilon_t$ is the error in the *population* of the expert's states, not on the training set.

**Claim.**

$$J(\hat\pi) - J(\pi^\ast) \le \sum_{t=1}^T(T - t + 1)\,\epsilon_t \le T^2\epsilon, \qquad\text{and if all } \epsilon_t = \epsilon: \quad J(\hat\pi) - J(\pi^\ast) \le \epsilon\,\frac{T(T + 1)}{2} .$$

*Derivation.* *Step 1: one source of randomness.* Write the dynamics as $s_{t+1} = f(s_t, a_t, \omega_t)$. Run expert and learner from the same $s_1$ with the same $\omega_t$. Each run has its own law, and the difference of the expected costs can be computed on the pair.

*Step 2: nothing differs before the first disagreement.* Let $\tau$ be the first step at which the learner's action differs from the expert's action in the same state. Up to $\tau$ the two state sequences coincide, so the costs before $\tau$ cancel. From $\tau$ on, each of the remaining $T - \tau + 1$ steps costs the learner at most 1 more.

*Step 3: the first disagreement happens in the expert's states.* The learner's state at step $\tau$ is the expert's state $s_t^\ast \sim d_t^{\pi^\ast}$. Therefore $\{\tau = t\}$ is contained in the event that the learner disagrees at $s_t^\ast$, which has probability $\epsilon_t$. So

$$J(\hat\pi) - J(\pi^\ast) \le \sum_{t=1}^TP(\tau = t)\,(T - t + 1) \le \sum_{t=1}^T(T - t + 1)\,\epsilon_t .$$

*Step 4.* $T - t + 1 \le T$ gives $T\sum_t\epsilon_t = T^2\epsilon$. For equal $\epsilon_t$, $\sum_t(T - t + 1) = T(T + 1)/2$. $\qquad\blacksquare$

**The order is attained.** States *on* and *off* the track, start on it, cost 1 for a step that ends off it. The expert stays on. The learner leaves with probability $\epsilon$ at every step from *on* and, having seen no example, stays *off*. Then $\epsilon_t = \epsilon$ for every $t$ and

$$J(\hat\pi) = \sum_{t=1}^T\big[1 - (1 - \epsilon)^t\big] = T - \frac{(1 - \epsilon)\big(1 - (1 - \epsilon)^T\big)}{\epsilon} \ge \epsilon\,\frac{T(T + 1)}{2}\Big(1 - \frac{\epsilon(T - 1)}{3}\Big),$$

by $1 - (1 - \epsilon)^t \ge t\epsilon - \tfrac12t(t - 1)\epsilon^2$ and $\sum_tt(t - 1)/2 = (T - 1)T(T + 1)/6$. For $\epsilon T \le 1$ at least two thirds of the bound are reached. The form $T^2\epsilon$ is reached exactly if the whole error sits in the first step ($\epsilon_1 = T\epsilon \le 1$, the others 0).

**Reading it.** A supervised error of 0.001 costs 4.9 steps out of 100, not 0.1. Once $\epsilon T$ exceeds 1 the learner is off for most of the time and the cost grows like $T$ again: the quadratic law belongs to small $\epsilon T$. And it is a worst case: in 300 random problems the gap reached at most 21 % of the bound (lab).

> **Why?** A colleague reports 99.9 % agreement with the expert on held-out recordings and concludes that one row in ten, 100 decisions each, will contain a wrong command. Which part of the conclusion is sound, and what does it leave out?

## 3. Result 2: recoverability, and how DAgger removes the square

**Lemma (performance difference).** For any learner,

$$J(\hat\pi) - J(\pi^\ast) = \sum_{t=1}^T\mathbb E_{s_t \sim d_t^{\hat\pi},\,a_t \sim \hat\pi}\big[Q_t^\ast(s_t, a_t) - V_t^\ast(s_t)\big] .$$

*Derivation.* With $V_{T+1}^\ast = 0$ the sum $\sum_t\big[V_{t+1}^\ast(s_{t+1}) - V_t^\ast(s_t)\big]$ telescopes to $-V_1^\ast(s_1)$, whose expectation is $-J(\pi^\ast)$. Add it to the learner's costs: $J(\hat\pi) - J(\pi^\ast) = \mathbb E_{\hat\pi}\sum_t\big[c(s_t, a_t) + V_{t+1}^\ast(s_{t+1}) - V_t^\ast(s_t)\big]$. Given $(s_t, a_t)$, the first two terms have expectation $Q_t^\ast(s_t, a_t)$. $\qquad\blacksquare$

The states are now the *learner's*, and the price of an action is what it costs if the expert takes over afterwards.

**Assumptions.** I1, I2, and: **R1 (recoverability)** $Q_t^\ast(s, a) - V_t^\ast(s) \le u$ for all $t$, all $a$ and all states the learner can reach. **D1** The expert can be asked for his action in any state that a learned policy visits. **D2 (no regret)** With the loss of round $i$ measured in the states of the current policy,

$$\ell_i(\pi) = \frac1T\sum_t\mathbb E_{s \sim d_t^{\pi_i}}\big[\ell(s, \pi)\big], \qquad \ell(s, \pi) \ge P\big(\pi(s) \ne \pi^\ast(s)\big),$$

the learner produces $\pi_1, \dots, \pi_N \in \Pi$ with $\frac1N\sum_i\ell_i(\pi_i) - \min_{\pi \in \Pi}\frac1N\sum_i\ell_i(\pi) \le \gamma_N$ and $\gamma_N \to 0$.

**DAgger** (dataset aggregation): let $\pi_i$ act, ask the expert for the right action in every state visited, add these pairs to *all* earlier data, and fit $\pi_{i+1}$ to the whole set. This is "follow the leader": $\pi_{i+1}$ minimises $\sum_{j \le i}\ell_j$. For strongly convex losses that is a no-regret rule with $\gamma_N = O(\log N/N)$ (quoted, not proved).

**Claim.** With $\epsilon_N = \min_{\pi \in \Pi}\frac1N\sum_i\ell_i(\pi)$, the smallest loss attainable on the aggregated data,

$$\min_{i \le N}J(\pi_i) - J(\pi^\ast) \le u\,T\,(\epsilon_N + \gamma_N) .$$

*Derivation.* In the lemma, $Q_t^\ast(s, a) - V_t^\ast(s)$ is zero for $a = \pi^\ast(s)$ and at most $u$ otherwise. So $J(\pi_i) - J(\pi^\ast) \le u\sum_tP_{s \sim d_t^{\pi_i}}(\pi_i(s) \ne \pi^\ast(s)) \le u\,T\,\ell_i(\pi_i)$. The best of the $N$ policies is not worse than their average, and D2 bounds the average of $\ell_i(\pi_i)$ by $\epsilon_N + \gamma_N$. $\qquad\blacksquare$

The losses $\ell_i$ are expectations; with finitely many runs per round a concentration term (Week 1.2) is added.

**Both ingredients are needed.** In the two-state example:

| | the expert can return ($u = 1$) | cliff: nobody can return ($u = T$) |
|---|---|---|
| clone, never shown *off* | $\approx \epsilon T^2/2$ | $\approx \epsilon T^2/2$ |
| DAgger, error $\epsilon$ in both states | $\epsilon T$, equal to $uT\epsilon$ | $\approx \epsilon T^2/2$ |

- R1 always holds with $u = T$, and then the claim is as bad as Result 1. Data from one's own states do not help where one mistake is final. There the error must not happen: constraints and safety filters are the tool.
- $\epsilon_N$ is not the $\epsilon$ of cloning. The class has to fit the expert in more states, and the error in the *expert's* states may rise. In the lab it does, from 0.033 to 0.052, while the cost falls from 21 steps in 100 to none.
- D1 has a price: an expert who labels states he would never have entered, without feeling the consequences of his commands.

**Continuous actions.** A learned real number never equals the expert's, so $\epsilon_t = 1$ and Result 1 says nothing. Use the deviation $e_t$ from the expert's path. If $\lvert e_{t+1}\rvert \le \rho\lvert e_t\rvert + \delta$, with $\delta$ a bound on the effect of the command error *in the states the learner visits*, then $\lvert e_T\rvert \le \delta(1 - \rho^T)/(1 - \rho)$ from $e_0 = 0$: bounded for $\rho < 1$, $T\delta$ for $\rho = 1$, exponential for $\rho > 1$. A stabilising closed loop is the continuous form of recoverability. In the lab the clone does not reliably learn the expert's feedback, because a good expert shows deviations far below the command scatter: half of its runs leave the road within 100 steps.

> **Why?** An expert who is too good is a bad teacher for cloning. Explain this with R1 and the steering task, and propose a change of the recording session that needs no interactive expert.

## 4. Result 3: several good actions

Expert recordings are often **multimodal**: an obstacle is passed left or right. I2 then fails, and the loss function decides what is learned.

**Assumptions.** **M1** In the state considered, $a = \pm m$ with probability ½ each ($a$ scalar). **M2** Training reaches the minimiser of the population loss in an unrestricted class. **M3** The sampler integrates the flow of Week 3.10, $a_t = t\,a + (1 - t)\,\varepsilon$ with $\varepsilon \sim \mathcal N(0, 1)$ (here $t$ is flow time, not the step), without discretisation error.

**Claim.** (a) Squared-error cloning returns $\mathbb E[a \mid s]$; here 0, an action no expert took, at a loss of $m^2$. With weights $p$, $1 - p$: $(2p - 1)m$ and $4p(1 - p)m^2$. (b) The velocity of the flow is

$$v(a_t, t) = \frac{m\tanh\!\big(t\,m\,a_t/(1 - t)^2\big) - a_t}{1 - t} .$$

Its samples are $\operatorname{sign}(\varepsilon)\,m$: both modes, with probability ½, and nothing between. The centre attracts for $t\,m^2 < (1 - t)^2$ and repels afterwards; for $m = 1$ the change is at $t^\ast = (3 - \sqrt5)/2 = 0.382$.

*Derivation.* (a) $\mathbb E[(\pi - a)^2 \mid s] = (\pi - \mathbb E[a \mid s])^2 + \mathbb V[a \mid s]$, and $\mathbb V[a \mid s] = m^2 - (2p - 1)^2m^2$.

(b) By Result 5 of Week 3.10 the regression on $a - \varepsilon$ learns $\mathbb E[a - \varepsilon \mid a_t]$. Insert $\varepsilon = (a_t - ta)/(1 - t)$: this is $(\mathbb E[a \mid a_t] - a_t)/(1 - t)$. Given $a$, $a_t \sim \mathcal N(ta, (1 - t)^2)$, so the log-odds of $+m$ against $-m$ are $\big[(a_t + tm)^2 - (a_t - tm)^2\big]/2(1 - t)^2 = 2tma_t/(1 - t)^2$, and $\mathbb E[a \mid a_t] = m\tanh(\text{half the log-odds})$. Since $v(0, t) = 0$, a path cannot cross zero, and it keeps the sign of $\varepsilon$. The flow ends in the distribution of $a$ (Week 3.10), so it ends at $\pm m$. Linearise at $a_t = 0$: $v \approx \big(t\,m^2/(1 - t)^2 - 1\big)\,a_t/(1 - t)$, which changes sign as stated. $\qquad\blacksquare$

**Why one squared loss averages and the other does not.** Both are regressions and both learn a conditional mean. Cloning conditions on $s$ alone. The flow conditions also on $a_t$, which increasingly reveals which mode it came from, and the noise $\varepsilon$ makes the choice that the state does not make.

- **Leak.** A network is smooth, so a share of the noise ends between the modes (Week 3.10, section 9). In the lab 5 % of the first chunks from the centre move less than a third of the demonstrated distance sideways. Of the collisions 98 % begin with a chunk that is clearly too short (less than three quarters), of the successes 8 %. Success is 94 % for the diffusion policy and 14 % for regression.
- **Chunks.** Those values hold when 8 steps are executed per decision. Regression reaches 78 % with 4 steps and 97 % with 1, more than the diffusion policy. The mean is fatal only as long as the state stays ambiguous, and frequent replanning lets the robot fall off the dividing line. Without that help, a sampler that draws a side anew at each of $K$ decisions moves $m\sqrt K$ (root mean square) instead of $mK$. Executing a chunk commits to one draw and pays with $H$ steps of blindness.
- *Diffusion Policy* (Chi et al.) combines action diffusion with receding-horizon control, conditioning on images and a transformer; its abstract reports an average improvement of 46.9 % over earlier methods on 12 tasks.

## 5. Uncertainty signals of a generalist policy

A vision-language-action model (VLA) maps images and an instruction to motor commands, often with a flow-matching head as above. Three questions are easily confused.

1. **Which action?** The *spread* of sampled actions. With unlimited data it tends to $\mathrm{Cov}(a \mid s)$, which is $m^2$ in Result 3: two good ways are not a danger.
2. **Has this been learned?** The *disagreement* of an ensemble. Under M2 all members reach the same minimiser, so it tends to zero with data where there are data. Römer et al. (2026) compare the velocity fields of a small ensemble; according to the abstract this detects failures with 8 percentage points higher accuracy than existing methods and guides the choice of further demonstrations. In the lab (four networks) a two-mode state has large spread (0.26) and small disagreement (0.013), a state far outside the data the reverse (0.009 and 0.28).
3. **Will the task succeed?** A *confidence* $p$ is calibrated if episodes with confidence $p$ succeed in a share $p$ of cases (Week 2.8). Zollo and Zemel (2025) present what they describe as the first study of this for VLAs: how success and calibration error relate, how calibration evolves over time, and two inexpensive repairs, prompt ensembles and action-wise Platt scaling. Calibration is relative to the mixture of tasks and conditions on which it was measured.

**Asking for help.** KnowNo (Ren et al.) lets a language model score a list of options and builds a conformal set (Week 2.11); the robot asks when the set contains more than one option. Over several steps the exchangeable unit must be the whole episode: with the score of an episode set by its worst step, as in Week 4.11, section 8, one threshold covers all steps together. What is covered is the option labelled correct, in scenarios like those of the calibration.

## 6. Result 4: an alarm calibrated on episodes

A monitor gives a score $m_k$ at each decision $k$ of an episode. Let $S = \max_km_k$ up to the end of the episode.

**Assumptions.** **A1** The $n$ calibration episodes and the new one are exchangeable *as whole episodes*, all nominal and successful (for independent nominal episodes: keep the successful ones). **A2** Policy and monitor were fixed without them. **A3** The alarm changes nothing before it is raised.

**Claim.** With $k_\alpha = \lceil(n + 1)(1 - \alpha)\rceil \le n$ and $\hat q = S_{(k_\alpha)}$, the rule "alarm as soon as $m_k > \hat q$" raises a false alarm in a successful nominal episode with probability at most $\alpha$, and more than $\alpha - 1/(n + 1)$ if scores have no ties. If the new episode comes from another distribution and the calibration episodes are independent, the bound is $\alpha + d_\text{TV}$, with the distance between the two laws of $S$.

*Derivation.* By A3 an alarm is raised at some decision if and only if $S > \hat q$. By A1 and A2, $S_1, \dots, S_{n+1}$ are exchangeable, and the quantile lemma (Week 2.11) gives $P(S_{n+1} \le S_{(k_\alpha)}) \ge k_\alpha/(n + 1) \ge 1 - \alpha$, with equality on the left without ties; then $1 - k_\alpha/(n + 1) > \alpha - 1/(n + 1)$. For the last statement, condition on $\hat q$: the probabilities of $\{S > \hat q\}$ under the two laws differ by at most $d_\text{TV}$. $\qquad\blacksquare$

**Where it stops.**

- **It is a statement about false alarms.** Nothing is said about the share of failures that are flagged. That needs failed episodes: with $n'$ exchangeable failures *of one kind*, $\hat q = S_{(k)}$, $k = \lfloor\beta(n' + 1)\rfloor \ge 1$ misses at most a share $\beta$ of that kind.
- **It is an average over calibration sets.** With $n = 199$ the rate of a single set lay between 7 % and 14 % in 90 % of the draws (lab; the Beta law of Week 2.11).
- **Decisions are not the unit.** The 90 % quantile of all pooled decisions alarms in 60 % of the good episodes (lab), because each has about 8 chances.
- **Shift.** The second bound is empty once the laws separate. In the lab, starts to the side of all demonstrations gave 97 % false alarms and no failure: novelty is not failure.
- **What the input does not contain.** If a cause acts on the outcome and not on the observations, the scores keep their nominal law. With an obstacle that is larger than it looks, failures rise from 7 % to 17 %, and 4 % of them are flagged.

Detection in the lab (disagreement): 67 % and 95 % of the failures caused by two steady drifts, 6 % of the failures under nominal conditions. At that base rate an alarm is *less* often followed by failure (4 %) than no alarm is.

## 7. Result 5: sim-to-real as inference

A policy trained in a simulator meets a world with unknown parameters $\theta$. **Domain randomisation** trains it on a distribution of simulators. The Bayesian reading, as in BayesSim (Ramos et al.), is to train on the posterior $p(\theta \mid x) \propto p(\theta)\,p(x \mid \theta)$ given a few real trajectories $x$, obtained without a likelihood (Week 2.6).

**Assumptions.** **W1** The real world is a draw from the prior, and its data a draw from the simulator, $x \sim p(x \mid \theta)$. **W2** The posterior is exact. **W3** The policy attains the minimum of the expected cost $C(\pi, \theta)$ over the distribution it is trained on.

**Claim.** (a) $\mathbb E_x\big[\min_\pi\mathbb E[C(\pi, \theta) \mid x]\big] \le \min_\pi\mathbb E[C(\pi, \theta)]$. (b) A block is pushed with commanded speed $w$ and slides $s = Qw^2$, $Q = \kappa^2/(2\mu g)$; the target is $D$. Then $w^2 = D\,\mathbb E[Q]/\mathbb E[Q^2]$, and the root mean square miss is $D\,v/\sqrt{1 + v^2}$, with $v$ the coefficient of variation (standard deviation over mean) of $Q$.

*Derivation.* (a) For every fixed $\pi$, $\mathbb E[C(\pi, \theta) \mid x] \ge \min_{\pi'}\mathbb E[C(\pi', \theta) \mid x]$; average over $x$, then minimise over $\pi$. This is the value of information of Week 1.12. (b) $\mathbb E(Qw^2 - D)^2$ is a parabola in $w^2$ with the stated minimiser and minimum $D^2\big(1 - \mathbb E[Q]^2/\mathbb E[Q^2]\big)$; insert $\mathbb E[Q^2] = (1 + v^2)\,\mathbb E[Q]^2$. $\qquad\blacksquare$

(a) is an average: a single posterior may mislead. In the lab, four pushes reduce the miss on a 1 m slide from 0.54 m (uniform prior) to 0.075 m; the floor's own variation sets 0.05 m.

**When the simulator is wrong.** W1 fails, and Week 2.6, section 6 applies: the posterior concentrates on the best imitation and simulation-based calibration does not change, since the real world does not enter it. Let the real block also feel drag, $\dot v = -\mu g - c_dv$. Integrating $ds = v\,dv/\dot v$,

$$s = \frac{v^2}{\mu g}\,\frac{z - \ln(1 + z)}{z^2}, \qquad z = \frac{c_dv}{\mu g}, \qquad \mu_\text{eff}(v) = \frac{v^2}{2gs} = \mu\,\frac{z^2}{2\,(z - \ln(1 + z))} \approx \mu\Big(1 + \frac{2z}{3}\Big) \ (z \ll 1).$$

The friction coefficient that explains the data depends on the speed at which they were taken. In the lab ($c_d = 1$ s⁻¹, pushes at 0.4 and 0.8 m/s):

- the 90 % intervals of $\mu$ cover in 69 % of the worlds, those of $\kappa^2/\mu$ in 29 %; calibration on the simulator had shown 90 % and 91 %;
- a posterior predictive check, which could use six free directions of the data, objects in 15 % of the worlds;
- the 1 m push falls short by 0.27 m on average.

Two repairs bring the miss from 0.27 to 0.13 m. *Put the doubt into the simulator:* with $c_d$ as a third unknown, $\mu$ is covered again (92 %), but slow pushes say almost nothing about drag. *Calibrate where the task is:* the wrong simulator, fitted at 1.6 and 2.4 m/s, does as well, although its $\mu$ is covered in 9 % of the worlds. A wrong parameter can be fit for a purpose, and only for that one.

## 8. Worked example

1. *Cloning.* $\epsilon = 0.001$, $T = 100$: bound $0.001 \times 100 \times 101/2 = 5.05$; the two-state example costs 4.89. With recovery: 0.10.
2. *Modes.* Sideways displacement $\pm 0.24$ per chunk, half each: regression commands 0 with a residual of 0.24, as large as the signal.
3. *Alarm.* $n = 199$, $\alpha = 0.10$: $k_\alpha = 180$. Nominal failures are 7.2 % of episodes, 5.6 % of them flagged, false alarms 10.7 %: $P(\text{failure} \mid \text{alarm}) = 0.072 \times 0.056/(0.072 \times 0.056 + 0.928 \times 0.107) = 0.039$.
4. *Simulator.* $\mu = 0.30$, $c_d = 1$ s⁻¹, $\kappa = 1$ known, no noise. At 0.8 m/s: $z = 0.272$, the block slides 0.092 m instead of 0.109 m, and $\mu_\text{eff} = 0.353$. The push computed for 1 m is 2.63 m/s, and it slides 0.75 m.

## 9. What breaks

| Assumption | If it fails |
|---|---|
| I2, one right action | Disagreement counts harmless choices; use the distance between action distributions, and Result 3 |
| I3, population error | A validation split by *frames* shares episodes between the halves and understates $\epsilon$ |
| R1 with small $u$ | DAgger's bound returns to $T^2\epsilon$ |
| D1, expert available | Noise injected into the expert's actuators while recording his corrections widens the recorded states |
| M2, unrestricted class | Mass between the modes |
| A1, nominal and exchangeable | False-alarm rate without guarantee; 97 % in the lab |
| W1, simulator contains the world | Intervals around an effective parameter; valid near the calibration regime at best |

## 10. Common misconceptions

1. *"Agreement of 99.9 % on held-out recordings means 99.9 % good flight."* It is measured in the expert's states.
2. *"DAgger works because it has more data."* In the lab both learners had 1000 labelled states. Where they lie is the difference.
3. *"A diffusion policy is better because its loss is not a squared error."* It is a squared error, with a different condition.
4. *"The alarm has a 90 % guarantee, so it catches 90 % of the failures."* Section 6.
5. *"Randomise everything widely to be safe."* One action chosen for every friction misses by 0.54 m in the example. (A policy that can sense the friction while acting is a different case.)
6. *"The simulator was calibrated on real data, so it is validated."* At the speeds, loads and surfaces of the calibration.

## 11. Summary

| Result | Statement | Needs |
|---|---|---|
| Cloning | gap $\le \sum(T - t + 1)\,\epsilon_t \le T^2\epsilon$; order attained | I1–I3 |
| Performance difference | gap $= \sum_t\mathbb E_{d_t^{\hat\pi}}[Q_t^\ast - V_t^\ast]$ | I1 |
| DAgger | best of $N$: gap $\le uT(\epsilon_N + \gamma_N)$ | R1, D1, D2 |
| Modes | regression: the mean; flow: $m\tanh(t\,m\,a_t/(1 - t)^2)$ and both modes | M1–M3 |
| Alarm | false alarms $\le \alpha$ per nominal successful episode | A1–A3 |
| Posterior randomisation | better than the prior on average; miss $D\,v/\sqrt{1 + v^2}$ | W1–W3 |
| Missing drag | $\mu_\text{eff}/\mu = z^2/\big(2(z - \ln(1 + z))\big)$ | the stated block model |

## 12. Cross-checks

- Quadratic bound: Ross & Bagnell, *Efficient reductions for imitation learning* (AISTATS 2010). DAgger and the no-regret reduction: Ross, Gordon & Bagnell (arXiv:1011.0686). Performance difference: Kakade & Langford (ICML 2002).
- Diffusion Policy: Chi et al. (arXiv:2303.04137). KnowNo: Ren et al. (arXiv:2307.01928). Calibration of VLAs: Zollo & Zemel (arXiv:2507.17383). Velocity-field disagreement: Römer et al. (arXiv:2606.18043). BayesSim: Ramos, Possas & Fox (arXiv:1906.01728). A guide to the forms of uncertainty in robot learning: Senanayake (arXiv:2405.03164). What the notes say about these six rests on their abstracts; the option sets of KnowNo are described from memory of the paper.
- Results 3(b), 4 and 5(b) are derived here; no source is claimed for them in this form.
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (simulated) in this folder.
