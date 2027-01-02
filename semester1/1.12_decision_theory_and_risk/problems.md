# Problems — Week 1.12

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.12`. Suggested time 2.5 h.

All costs are illustrative. The pinball loss at level $\tau$ is $\ell_\tau(f, a) = \tau\,(f - a)_+ + (1 - \tau)\,(a - f)_+$ for a true value $f$ and a report $a$.

---

## Section A — this week

### P1. Three reports from one posterior (completion)

For a pixel in deep shade the posterior of $F$ is exponential with mean $m = 0.8$: density $e^{-f/m}/m$ on $f \ge 0$, distribution function $P(f) = 1 - e^{-f/m}$, variance $m^2$.

(a) Complete: under quadratic loss the report is $\underline{\quad}$ and the minimal expected loss is $\underline{\quad}$.
(b) Complete: under absolute loss the report solves $P(a) = \underline{\quad}$, so $a = m\ln\underline{\quad} = \underline{\quad}$.
(c) Complete: a user loses 4 per unit when the report is too low and 1 per unit when it is too high. The level is $\tau = \underline{\quad}$ and the report is $m\ln\underline{\quad} = \underline{\quad}$.
(d) For this posterior $\mathbb E\lvert F - m\rvert = 2m/e$ and $\mathbb E\lvert F - m\ln 2\rvert = m\ln 2$. Complete: under absolute loss, reporting the mean costs $\underline{\quad}$ against $\underline{\quad}$ for the median, $\underline{\quad}\,\%$ more. Under quadratic loss, reporting the median costs $m^2 + \underline{\quad}^2 = \underline{\quad}$, $\underline{\quad}\,\%$ more than the mean.
(e) Which report does a retrieval that maximises this posterior density give, and for which loss is it the Bayes estimate?

### P2. Quantiles and CVaR (goal and hint)

(a) Derive that the posterior expected pinball loss $L(a) = \mathbb E[\ell_\tau(F, a)]$ has derivative $P(a) - \tau$, and conclude which report minimises it.
(b) For a loss $X$ and a level $\alpha$, let $g(c) = c + \mathbb E[(X - c)_+]/(1 - \alpha)$. Show that $g(c) = \mathbb E[X] + \mathbb E[\ell_\alpha(X, c)]/(1 - \alpha)$, that $g$ is minimised at $c = \mathrm{VaR}_\alpha(X)$, and that for a continuous distribution the minimum is $\mathbb E[X \mid X > \mathrm{VaR}_\alpha]$.
(c) For $X \sim \mathcal N(\mu, \sigma^2)$ derive $\mathrm{CVaR}_\alpha = \mu + \sigma\,\phi(z_\alpha)/(1 - \alpha)$. Evaluate VaR and CVaR at $\alpha = 0.9$ for $\mu = 2$, $\sigma = 0.5$.
(d) For an exponential loss with mean $m$ derive VaR and CVaR, and evaluate them for $m = 0.8$, $\alpha = 0.9$.
(e) Two flight lines are each lost (loss 1, otherwise 0) with probability 0.04, independently. Compute $\mathrm{VaR}_{0.95}$ and $\mathrm{CVaR}_{0.95}$ of each line and of the sum. Which of the two measures is subadditive here? Prove from $g$ that CVaR always is.

*Hint.* For (a), write $(f - a)_+ = \int_a^\infty \mathbb 1\{f > t\}\,dt$ and take the expectation inside. For (b), use $(c - x)_+ = (x - c)_+ - (x - c)$. For (c), $\int_z^\infty t\,\phi(t)\,dt = \phi(z)$.

### P3. Abstention with unequal costs (bare)

A pixel is "stressed" if $F < F_0$. Let $p = P(F < F_0 \mid y)$. Declaring a healthy pixel stressed costs 1; declaring a stressed pixel healthy costs 3; "no statement" costs $c$.

(a) Derive the Bayes rule as a function of $p$. Without the option to abstain, at which $p$ does the declaration change?
(b) For $c = 0.3$ give the interval of $p$ in which the rule abstains. What is the largest $c$ for which abstention is ever chosen?
(c) The posterior of $F$ is $\mathcal N(m, 0.3^2)$ and $F_0 = 1.0$. For which posterior means $m$ does the rule of (b) abstain?
(d) Separately: a value is reported under quadratic loss, or withheld at a cost of 0.09. Across pixels $F \sim \mathcal N(1.5, 0.5^2)$, and a pixel is observed with noise standard deviation $s$. Up to which $s$ is the value reported? If $s = 0.3\,e^{0.5Z}$ across pixels with $Z$ standard normal, what fraction of the pixels is reported?

### P4. Bayes against minimax (bare)

The fraction $p$ of saturated pixels in a frame is estimated from $n$ pixels drawn at random, of which $x$ are saturated. Quadratic loss.

(a) Give the risk function of $x/n$ and its largest value.
(b) With a $\mathrm{Beta}(a, b)$ prior the posterior mean is $(x + a)/(n + a + b)$. Derive its risk function.
(c) Find $a$ and $b$ for which the risk does not depend on $p$, give the constant, and state what the result of section 5 of the notes then says.
(d) For $n = 16$: compare the constant with the largest risk of $x/n$, and find the values of $p$ for which $x/n$ has the smaller risk. Give both estimates for $x = 0$.
(e) You expect a saturated fraction of about 2 %. Compare the two risks there. Which estimator do you use, and what does that say about minimax?

### P5. What a look is worth (bare)

A flight line is bad with probability $p$. Accepting a bad line costs 20 minutes; flying it again costs 5 minutes and always gives a good line.

(a) For which $p$ is the line flown again?
(b) Derive $\mathrm{EVPI}(p)$. Evaluate it at $p = 0.357$ and give its largest value.
(c) A quick look flags a bad line with probability 0.9 and a good line with probability 0.1. For $p = 0.357$ compute the probability of a flag, the two posterior probabilities, the action after each outcome, and the EVSI.
(d) The look costs one minute. Take it?
(e) The same look for $p = 0.02$: compute the EVSI and explain the result in one sentence.
(f) Prove that the EVSI cannot be negative.

### P6. A flight as a sequence of decisions (bare)

States: minutes since the last look at the reference, $k = 0, 1, 2$ ("2" stands for two or more). Actions: **continue** (fly a one-minute line, reward $r_k$ with $r_0 = 0.869$, $r_1 = 0.086$, $r_2 = -1.482$; $k$ increases by one, up to 2), **revisit** (reward $-0.1$; $k \to 0$), **land** (reward 0, the end). Discount factor $\gamma = 0.95$.

(a) Compute $V(0)$ and $V(1)$ of the policy "continue at 0, revisit at 1 and 2".
(b) Show that this policy satisfies the Bellman equation in all three states, so that it is optimal.
(c) Which action is best in each state with exactly one minute to go? Why is it not the policy of (a)?
(d) Value iteration starts from $V_0 = 0$. Give a number of sweeps after which the error is guaranteed to be below 0.01.
(e) The flight ends after each minute with probability 0.05. Show that the expected *undiscounted* total reward is the discounted value with $\gamma = 0.95$.

---

## Section C — cumulative (unlabelled)

### C1.

The interval score of a central $(1 - \alpha)$ interval $[l, u]$ is $(u - l) + \tfrac2\alpha(l - y)_+ + \tfrac2\alpha(y - u)_+$. Express it through pinball losses, state which $l$ and $u$ minimise its expectation, and compute the expected score of the ideal 95 % interval of a $\mathcal N(\mu, 2^2)$ forecast. Compare with the interval's width.

### C2.

For $\mathbf y \sim \mathcal N(\boldsymbol\theta, I)$ in ten dimensions the estimate $\hat{\boldsymbol\theta} = \mathbf y$ has risk 10 for every $\boldsymbol\theta$ under summed quadratic loss, and it is minimax. An estimator from an earlier week has risk 2 at $\boldsymbol\theta = 0$ and risk below 10 everywhere. Is that a contradiction? Is that estimator minimax?

### C3.

At 2 ms the two cameras of the default scene record 18 785 DN (in-band) and 46 287 DN (continuum) above dark; gain 0.5 DN per electron, read noise 4 DN. Compute the relative noise of each signal in one pixel-frame and, with the radiance terms $A = 104.36$ and $B = 102.86$, the contribution of each camera to $u(F)$. How many pixel-frames must be averaged for 10 % of $F$? If the two exposures could be set separately, which would you lengthen, by how much at most, and what would $u(F)$ become?
