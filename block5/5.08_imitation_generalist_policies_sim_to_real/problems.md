# Problems — Week 5.8

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=5.8`.

**Core: P1 and P2, 1 h** (15 and 45 minutes). This is what the time budget covers; P2 is the closed-book derivation. P3 to P6 are optional, 10 to 15 minutes each, and so is the cumulative section, 20 minutes.

---

## Section A — this week

### P1. On and off the track (completion)

Horizon $T = 100$, cost 1 for every step that ends off the track, start on it. The expert stays on. The learner leaves with probability $\epsilon = 0.002$ at each step that starts on the track.

(a) Complete: the clone cannot return. After step $t$ it is off with probability $1 - (1 - \underline{\quad})^{\underline{\quad}}$, so its expected cost is $T - \underline{\quad}/\epsilon = \underline{\quad}$.
(b) Complete: the bound for equal errors is $\epsilon \times \underline{\quad}/2 = \underline{\quad}$; the cruder bound is $T^2\epsilon = \underline{\quad}$. Describe a learner with the same average error $\epsilon$ that reaches the cruder one.
(c) Complete: a learner that returns from off with probability $1 - \epsilon$ is off after *every* step with probability $\underline{\quad}$; expected cost $\underline{\quad}$. Its recoverability constant is $u = \underline{\quad}$.
(d) On a cliff nobody can return. What is $Q_t^\ast(\text{on, leave}) - V_t^\ast(\text{on})$, and what does DAgger gain?

### P2. The two bounds (goal and hint)

(a) State the assumptions and derive $J(\hat\pi) - J(\pi^\ast) \le \sum_t(T - t + 1)\,\epsilon_t \le T^2\epsilon$ for behaviour cloning.
(b) Derive the performance-difference lemma.
(c) With recoverability constant $u$ and a no-regret learner, derive the bound of DAgger. Say at which line each of the two ingredients, own states and recoverability, enters.

*Hint.* (a) Run expert and learner with the same random numbers and look at the first disagreement. (b) Telescope $V_t^\ast$ along the learner's trajectory. (c) The minimum of $N$ numbers is at most their mean.

### P3. Left or right (bare)

Demonstrations pass an obstacle with a sideways displacement of $+0.24$ (70 %) or $-0.24$ (30 %) per chunk.

(a) What does squared-error cloning command, and what is its residual loss? Which command does the absolute loss give?
(b) For equal weights and modes $\pm m$, derive $\mathbb E[a \mid a_t]$ on the path $a_t = ta + (1 - t)\varepsilon$. At which $t$ does the centre begin to repel for $m = 1$ and for $m = 0.5$?
(c) A sampler draws the side anew at each of 9 decisions, with equal weights and independently of its position. Give the root mean square displacement, and compare it with one committed choice.

### P4. An alarm (bare)

(a) Nineteen successful nominal episodes have been recorded, $\alpha = 0.1$. Which order statistic is the threshold, and between which limits does the false-alarm probability lie (no ties)? How many episodes does $\alpha = 0.01$ need?
(b) A colleague takes the 90 % quantile of all single decisions. If the 8 decisions of an episode were independent, how often would a good episode raise an alarm?
(c) Under new conditions 20 % of the episodes fail. The alarm flags 60 % of the failures and 10 % of the successes. Compute $P(\text{failure} \mid \text{alarm})$ and $P(\text{failure} \mid \text{no alarm})$. Which of the three input numbers was guaranteed by the calibration?
(d) You want to miss at most 10 % of one kind of failure. What do you need, and how is the threshold set?

### P5. A push from a posterior (bare)

The distance of a push is $s = Qw^2$; $Q$ has mean $\bar Q$ and coefficient of variation $v$.

(a) Derive the $w$ that minimises the mean squared miss of the target $D$, and the minimum. Does the block land on the target on average?
(b) Evaluate the root mean square miss for $D = 1$ m, $v = 0.645$ and $v = 0.067$.
(c) $Q \propto \kappa^2/\mu$. A posterior has relative standard deviations 0.064 for $\mu$ and 0.042 for $\kappa$ with correlation 0.84. Compute the first-order coefficient of variation of $Q$, with and without the correlation.

### P6. The simulator without drag (bare)

(a) For $\dot v = -\mu g - c_dv$ derive the sliding distance, and the friction coefficient $\mu_\text{eff}$ that a simulator without drag needs to reproduce it. Expand for small $z = c_dv/(\mu g)$.
(b) $\mu = 0.30$, $c_d = 1$ s⁻¹, $g = 9.81$ m s⁻². Compute $\mu_\text{eff}$ at 0.4 and 0.8 m/s. Would two noise-free distances reveal the drag? Would one?
(c) The simulator is fitted at 0.8 m/s and used to slide the block 1 m. How far does it slide?
(d) Simulation-based calibration passes. Why is that no contradiction?

---

## Section C — cumulative (unlabelled)

### C1.

A clone agreed with the expert in all of 3000 independently drawn states of the expert. Give a 95 % upper confidence bound for $\epsilon$ and the resulting bound on the expected cost for $T = 100$ with equal errors per step. The 3000 states were in fact 30 complete flights. What changes?

### C2.

You only record the distances of the slides, not their durations. Which combination of $\mu$ and $\kappa$ do many pushes determine, what is the posterior of $\mu$ alone, and does the 1 m push suffer?

### C3.

An alarm threshold was set for a false-alarm probability of 0.1 per episode, and 40 good flights in a new region raised 9 alarms. Is this evidence that the calibration no longer applies? Name a method that would allow you to check after every flight.
