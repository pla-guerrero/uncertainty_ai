# Problems — Week 5.7

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=5.7`. Budget 1 h. **Core: P1, P2, P4** (about 10, 30 and 20 minutes; P2 is the derivation of the week). P3, P5, P6 and section C are optional.

---

## Section A — this week

### P1. One state (completion) — core

One state that returns to itself. The reward is 0 or 1 with probability one half each, $\gamma = 0.8$.

(a) Complete: the mean of the return satisfies $m = \underline{\quad} + \underline{\quad}\,m$, so $m = \underline{\quad}$.
(b) Complete: its variance satisfies $v = \underline{\quad} + \underline{\quad}\,v$, so $v = \underline{\quad}$, a standard deviation of $\underline{\quad}$.
(c) Start from a point mass at 0. Its $W_1$ distance to the law of the return is $\underline{\quad}$, and after $k$ backups at most $\underline{\quad}$. How many backups guarantee a distance below 0.01?
(d) The transitions and rewards are now estimated from 20 steps and not known. Which of the numbers above describe the agent's ignorance?

### P2. The contraction (goal and hint) — core

(a) Define $\mathcal T^\pi$ and $\bar d_p$, and prove $\bar d_p(\mathcal T^\pi\eta, \mathcal T^\pi\nu) \le \gamma\bar d_p(\eta, \nu)$.
(b) Conclude that the law of the return is the only fixed point with bounded moments.
(c) Say which step fails for the greedy operator, and give an example in which two inputs at distance $2\epsilon$ have outputs at distance $\gamma$.
(d) Show with two point masses that the same operator is not a contraction in total variation.

*Hint.* A distance that is an infimum over couplings is bounded by any coupling. Let both sides receive the same reward and the same next state.

### P3. Runs that share a cause (bare)

A landing controller was tested 50 times and succeeded 45 times. Prior for the success probability: uniform.

(a) Give the posterior and split the variance of the next outcome into its aleatoric and epistemic parts.
(b) Standard deviation of the success rate over the next 100 landings, and what it would be if the 100 outcomes were independent with the posterior mean.
(c) A dynamics model has a constant unknown drift of standard deviation 0.05 per step and noise of 0.2 per step. After how many steps does the drift dominate the variance of the forecast? Compare the standard deviations of TS∞ and TS1 at 40 steps.

### P4. The price of pessimism (bare) — core

$\hat P$ satisfies $\mathrm{TV}(\hat P, P) \le u(s, a)$ everywhere; rewards lie in $[0, 1]$ and are known.

(a) Given $\lvert J(\pi; \hat P, r) - J(\pi; P, r)\rvert \le \lambda\mathcal E(\pi)$ for all $\pi$, derive the lower bound and the guarantee for the maximiser of the penalised value.
(b) $\gamma = 0.9$. The data come from a good driver: along the driver's policy $u = 0.02$, elsewhere $u = 0.10$. Evaluate the guarantee against the driver and against a policy that lives elsewhere. Compare with the largest possible value.
(c) Why is $J(\hat\pi; \hat P, r)$, without the penalty, not a safe statement for the policy that maximises it?

### P5. A conservative value that is too high (bare)

One state with two actions; the behaviour is $\beta = (0.9, 0.1)$, the penalty policy $\mu = (0.6, 0.4)$, $\alpha = 1$.

(a) Compute the term $-\alpha(\mu/\beta - 1)$ for both actions.
(b) Average it over $\pi = \mu$ and check with $\sum(\mu - \beta)^2/\beta$.
(c) The policy is greedy and always takes the first action, in every state alike. By how much does the stated value differ from the true one for $\gamma = 0.95$?
(d) Which statement of Kumar et al. is contradicted?

### P6. The noisy screen (bare)

Arm A pays 0.5 always, and this is known. Arm B pays 0.4 on average with noise of standard deviation 1, which is known.

(a) An agent maximises the estimated mean plus the predictive standard deviation of the next reward. Once the mean of B is known well, what does it do, and what does it lose per play?
(b) Another agent uses the mean plus $2/\sqrt n$ for B after $n$ plays of B. Taking the estimated mean at its true value, after how many plays does it stop choosing B?
(c) Which of the two quantities would distributional RL supply?

---

## Section C — cumulative (unlabelled)

### C1.

Five paired seeds gave a difference of $-1.75$ with a 95 % half-width of 3.79 ($t_{0.975,4} = 2.776$). How many seeds would detect a difference of 2 with 80 % power at the 5 % level (normal formula, factor 7.85)?

### C2.

A normal forecast has the right mean and a standard deviation three times too large. How many nats does it lose against the right forecast on average, and what does its 90 % interval cover?

### C3.

A camera pixel has 0.556 % random noise per frame and a response that differs from its neighbours by 1 % (one standard deviation). Give the uncertainty of the mean of 100 frames, and the value obtained by someone who treats the response error as redrawn in every frame. Which of the two planners of this week makes that mistake?
