# Problems — Week 2.6

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.6`. Suggested time 1.5 h after the derivation.

Case study unless told otherwise: default scene ($E_\text{out} = 1200$, $d = 0.40$, $r = 0.40$, $F = 1.5$, $L_\text{out} = 154.29$); one block of 25 pixels gives $u(F) = 0.131$, of which 0.128 is noise and 0.030 the common calibration error; $\partial F/\partial d = -254.6$.

---

## Section A — this week

### P1. Uniform ranks (completion)

$\theta^\ast \sim p(\theta)$, $x^\ast \sim p(x \mid \theta^\ast)$, and $\theta_1, \dots, \theta_L$ are independent draws from $p(\theta \mid x^\ast)$. $R$ is the number of $\theta_l$ below $\theta^\ast$ (one parameter, continuous).

(a) Complete: the pair $(\theta^\ast, x^\ast)$ has density $p(\theta)\,p(x \mid \theta) = \underline{\quad} \times \underline{\quad}$, so given $x^\ast$ the parameter $\theta^\ast$ is a draw from $\underline{\quad}$. Given $x^\ast$ the $L + 1$ values $\theta^\ast, \theta_1, \dots, \theta_L$ are therefore $\underline{\quad}$, each of their $\underline{\quad}$ orders is equally probable, and $P(R = j) = \underline{\quad}/\underline{\quad} = \underline{\quad}$.
(b) Complete the second route: with $G$ the posterior distribution function, $U = G(\theta^\ast)$ is $\underline{\quad}$ distributed given $x^\ast$, and $R \mid U$ is $\underline{\quad}$ with parameters $\underline{\quad}$ and $\underline{\quad}$. Hence $P(R = j) = \int_0^1 \underline{\quad}\,du = \underline{\quad}$.
(c) For $L = 99$, $N = 1000$ replicates and ten equal bins, each bin expects $\underline{\quad}$ counts with a standard deviation of $\underline{\quad}$.
(d) The share of ranks in the central half has standard error $\underline{\quad}$ for $N = 1000$. Normal posteriors whose standard deviation is too large by the factor $s = \underline{\quad}$ move that share by two standard errors.

### P2. What ABC samples from (goal and hint)

(a) Show that rejection ABC with tolerance $\varepsilon$ returns exact draws from the posterior of the model $x_o = x + \xi$, with $\xi$ uniform on the ball of radius $\varepsilon$ and independent of everything else.
(b) One summary, flat prior, $x \mid \theta \sim \mathcal N(\theta, \sigma^2)$. Show that the ABC posterior has variance $\sigma^2 + \varepsilon^2/3$ and that the acceptance rate is proportional to $\varepsilon$. For which $\varepsilon/\sigma$ is the standard deviation 5 % too large?
(c) In the lab the two summaries are scaled to unit prior-predictive spread; the scale of $\rho$ is 0.00528 and $\partial F/\partial\rho = 257.1$. Predict the ABC standard deviation of $F$ at $\varepsilon = 0.4$. By what factor does the number of simulations per accepted draw grow when the tolerance is reduced to 0.1?

*Hint.* The indicator $\mathbb 1\{\lVert x_o - x\rVert \le \varepsilon\}$ is a density of $x_o - x$ up to a constant. A uniform variable on $[-\varepsilon, \varepsilon]$ has variance $\varepsilon^2/3$; a uniform point in a disc of radius $\varepsilon$ has variance $\varepsilon^2/4$ along each axis.

### P3. When a discrepancy can be told from a parameter (bare)

A simulator predicts $\eta(x, \theta) = \theta x$ at $x = 1, 2, 3$. The mean observation at each point has noise standard deviation $s = 0.1$. The prior of $\theta$ is flat.

(a) Reality is $2x + 0.7$. No discrepancy term is used. What does the posterior of $\theta$ concentrate on as $s \to 0$?
(b) A discrepancy $\delta(x) = b$ with $b \sim \mathcal N(0, 0.5^2)$ is added. Compute the posterior standard deviation of $\theta$, and its limit as $s \to 0$.
(c) The same for $\delta(x) = c\,x$ with $c \sim \mathcal N(0, 0.5^2)$.
(d) The same for independent $\delta(x_i) \sim \mathcal N(0, 0.5^2)$ at the three points.
(e) State in one sentence what decides between the three outcomes.

### P4. The case study (bare)

(a) The true band depth is 0.403; the simulator assumes 0.400. For the default scene, find the $(F', r')$ with which the simulator reproduces both the ratio $\rho = L_\text{in}/L_\text{out}$ and the apparent reflectance $a = \pi L_\text{out}/E_\text{out}$ exactly. Compare $F' - F$ with the first-order prediction.
(b) The filter tolerance corresponds to $\tau_d = 0.00294$. Compute the floor of $u(F)$, and the posterior standard deviation of $F$ from one block and from a hundred blocks of the target.
(c) Which tolerance of the filter centre, in picometres, would bring the floor to 10 % of $F$, if 20 pm correspond to $\tau_d = 0.00294$?
(d) A non-fluorescent reference averaged over 250 pixel-frames gives the band depth at the sensor to 0.035 %. Compute the posterior standard deviation of $F$ from one block with this anchor.
(e) The sensor is 30 m above the canopy: $t_r = 0.9976$, $t_F = 0.9881$. The reference measures $d\,t_r$. Derive what the anchored retrieval returns, and evaluate the bias. Which kind of target would reveal it?

### P5. A neural posterior in closed form (bare)

$\theta \sim \mathcal N(0, 1)$ and $x = \theta + \sigma\epsilon$ with $\epsilon \sim \mathcal N(0, 1)$, $\sigma = 0.1$. The family is $q(\theta \mid x) = \mathcal N(\alpha x + \beta, s^2)$.

(a) Minimise $-\mathbb E\log q(\theta \mid x)$ over $(\alpha, \beta, s)$ and show that the minimiser is the exact posterior. Give $\alpha$ and $s$.
(b) The instrument has an offset the simulator does not know: $x = \theta + c + \sigma\epsilon$ with $c = 0.3$. The trained $q$ is applied to its data. Averaged over the prior, what is the distribution of $z = (\text{posterior mean} - \theta)/s$, and the coverage of the 90 % interval?
(c) SBC is run on $q$ with 10 000 replicates. What does it show? Why?
(d) The observation $x = 25$ arrives. What does $q$ return, and what should have been checked first?

### P6. Reading a rank histogram (bare)

The true posterior is $\mathcal N(\mu, \sigma^2)$ for every data set.

(a) The algorithm returns $\mathcal N(\mu, s^2\sigma^2)$. Derive the coverage of its central interval of nominal level $c$, and evaluate it for $c = 0.5$ and $s = 2$, $1.15$, $0.8$. Which histogram shape belongs to each?
(b) The algorithm returns $\mathcal N(\mu + b\sigma, \sigma^2)$. Compute the coverage of the 90 % interval for $b = 0.5$, and name the shape.
(c) How many replicates are needed for $s = 1.05$ to move the central-half share by three standard errors?
(d) A sampler targets the correct posterior, but its $L$ draws are strongly autocorrelated. Which shape appears, and why is it a false alarm?

---

## Section C — cumulative (unlabelled)

### C1.

In the lab the prior is uniform on a box of area $4 \times 0.25$, and the posterior at the observation is close to a bivariate normal with standard deviations 0.131 and 0.0080 and correlation 0.19. If the likelihood could be evaluated and the 300 000 prior simulations were weighted by it, how many independent posterior draws would they be worth? Compare with the 210 draws that rejection ABC kept at $\varepsilon = 0.05$.

### C2.

A camera gain has the prior $\mathcal N(300, 0.5^2)$; four calibration levels determine it to 0.447 from the data alone; the true gain is 301. The posterior is computed exactly. Does it pass simulation-based calibration? What is the coverage of its 95 % interval for this camera? Reconcile the two answers.

### C3.

The table of Lab A4 reports two p-values (for $F$ and for $r$) for each of five algorithms. Suppose all five sampled from the exact posterior and the ten tests were independent. What is the probability that at least one p-value is below 0.05, and which threshold keeps that probability at 5 %? Are the ten tests independent?
