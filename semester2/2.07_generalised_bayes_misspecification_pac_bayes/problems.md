# Problems — Week 2.7

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=2.7`. Suggested time 1.5 h including the derivation of P2. If time runs out, do P2, P3 and P5 in full and the first parts of the others.

Unless told otherwise: retrievals $f_i$ of one plot, analyst's model $f_i \sim \mathcal N(F, s^2)$ with $s = 0.10$, flat prior, $z = 1.96$.

---

## Section A — this week

### P1. A tempered update (completion)

Prior for the band depth $d \sim \mathcal N(0.400, 0.004^2)$. A reference panel gives $y = 0.4035$ with a stated standard uncertainty of 0.0012 (Week 1.9, P1: posterior $0.40321 \pm 0.00115$). You doubt the stated uncertainty and use the learning rate $\eta = 0.25$.

(a) Complete: the precision of the tempered posterior is $\underline{\quad} + 0.25 \times \underline{\quad} = \underline{\quad}$, so its standard deviation is $\underline{\quad}$.
(b) Complete: its mean is $\big(\underline{\quad} \times 0.400 + \underline{\quad} \times 0.4035\big)/\underline{\quad} = \underline{\quad}$.
(c) Complete: plain Bayes gives the same posterior if the panel's standard uncertainty is taken to be $\underline{\quad}$.
(d) Complete: the prior now carries $\underline{\quad}\,\%$ of the weight, against 8.3 % before.
(e) Complete: among all distributions $\rho$ for $d$, this posterior minimises $\mathbb E_\rho\big[(y - d)^2/(2 \times 0.0012^2)\big] + \underline{\quad} \times \mathrm{KL}(\rho\,\|\,\pi)$.

### P2. The Gibbs posterior as a minimiser (goal and hint)

Let $\pi$ be a probability distribution, $h$ a function bounded above, $Z = \int e^h d\pi$ and $\rho_h$ the distribution with density $e^h/Z$ with respect to $\pi$.

(a) Show that $\mathrm{KL}(\rho\,\|\,\rho_h) = \mathrm{KL}(\rho\,\|\,\pi) - \mathbb E_\rho[h] + \log Z$ for every $\rho$ with finite $\mathrm{KL}(\rho\,\|\,\pi)$ and $\mathbb E_\rho|h|$.
(b) Conclude that $\log Z = \sup_\rho\{\mathbb E_\rho[h] - \mathrm{KL}(\rho\,\|\,\pi)\}$ and that the supremum is attained at $\rho_h$ only. State where each assumption was used.
(c) Deduce the Gibbs posterior for a total loss $L_n$ and learning rate $\eta$, the minimal value of its objective $J_\eta$, and the excess $J_\eta(\rho) - J_\eta(\rho_\eta)$ of any other $\rho$.
(d) Two candidate parameters with prior $(\tfrac12, \tfrac12)$ and total losses $(1, 3)$, $\eta = 1$. Compute the Gibbs posterior and the minimal value of $J_1$. Compute $J_1$ for the point mass on the first parameter and for the prior, and verify the excess formula for the point mass.
(e) A first data set has total loss $L'$, a second $L''$. Show that updating with the first and then, with the result as prior, with the second, gives the Gibbs posterior of the pooled data.

*Hint.* Write everything with the density $g = d\rho/d\pi$. What is the density of $\rho$ with respect to $\rho_h$? The only inequality needed is Gibbs' inequality of Week 1.11.

### P3. Coverage against the learning rate (bare)

The frames scatter with standard deviation $\sigma = 0.145$ around a mean $F^\ast$. The quantity wanted is $F = F^\ast + 0.365$.

(a) Derive the tempered posterior and show that its 95 % interval contains $F^\ast$ with probability $2\Phi\big(z\sqrt{\eta^\ast/\eta}\big) - 1$, $\eta^\ast = s^2/\sigma^2$.
(b) Evaluate $\eta^\ast$, and the coverage of $F^\ast$ at $\eta = 1$, $\eta^\ast$ and 0.25.
(c) Write the coverage of $F$ as a function of $\eta$ and $n$. How many standard deviations of the mean is the bias for $n = 10$, 40 and 160?
(d) Find the effective number of frames $\eta n$ at which the coverage of $F$ is 95 %, for $n = 40$ and in the limit $n \to \infty$.
(e) For $n = 40$ and $\bar f = 1.135$, state the interval of (d). A repaired model gives $F$ with a standard deviation of 0.106 per frame and no bias. Compare the two half-widths.

### P4. A loss that is not a likelihood (bare)

The plot value is estimated with the absolute loss $\ell(\theta, y) = |y - \theta|$, because a few frames are spoilt by shadows. Take the frames to be $\mathcal N(m, \sigma^2)$ with $\sigma = 0.145$ for the calculation.

(a) Which $\theta^\ast$ minimises the risk? Compute the curvature $A$ and the score variance $B$.
(b) Find $\eta^\ast$, in general and for these frames. What is its unit?
(c) For $n = 40$: the standard deviation of the Gibbs posterior at $\eta^\ast$, compared with that of the mean of the frames. What has robustness cost?
(d) Someone uses $\eta = 1$ "as in Bayes' rule". By what factor is the posterior too wide or too narrow? Repeat with the radiances expressed in a unit a thousand times smaller. Conclude.

### P5. A PAC-Bayes bound (bare)

Losses in $[0, 1]$; $n$ independent observations; prior $\pi$ fixed in advance.

(a) From Hoeffding's lemma, show that $\mathbb E\,e^{\lambda(R(\theta) - r_n(\theta))} \le e^{\lambda^2/(8n)}$ for a fixed $\theta$. Name the three further steps that lead to Catoni's bound and the assumption each one needs.
(b) $\Theta$ has $K$ elements, the prior is uniform, and $\rho$ is the point mass on the $\hat\theta$ with the smallest empirical risk. Write Catoni's bound, minimise it over $\lambda$, and say why this minimisation is legitimate here. Evaluate the excess over $r_n(\hat\theta)$ for $K = 151$, $n = 1000$, $\delta = 0.05$.
(c) In the lab, $n = 1000$, $\lambda = 8\sqrt n$ chosen from a grid of five values, $\mathrm{KL}(\rho_\lambda\,\|\,\pi) = 2.67$, $\mathbb E_\rho r_n = 0.1204$. Evaluate Catoni's bound (with the price of the grid) and McAllester's bound.
(d) Why may $\lambda$ not be chosen freely after the data have been seen, while $\rho$ may?
(e) Give two reasons why this bound says nothing about the retrieval of $F$ in P3.

### P6. A learning rate for prediction (bare)

Setting of P3, $n = 40$.

(a) Write the predictive distribution of a further frame under the tempered posterior. Show that its expected logarithmic score is smallest at $\eta_\text{pred} = 1/\big(n(R_\sigma - 1) + R_\sigma\big)$, $R_\sigma = \sigma^2/s^2$.
(b) Evaluate $\eta_\text{pred}$ and the half-width of the 95 % interval for the parameter at $\eta_\text{pred}$ and at $\eta^\ast$.
(c) Evaluate the expected logarithmic score (negatively oriented, Week 1.11) of the predictive at $\eta = 1$, $\eta^\ast$ and $\eta_\text{pred}$.
(d) What does the formula give for $R_\sigma < 1$, and what does that mean? State in one sentence what (b) and (c) together show about "the" learning rate.

---

## Section C — cumulative (unlabelled)

### C1.

A frame is taken from 40 m above the canopy and processed with the band depth at the ground and no correction for the path. With $G = 101.86$, $\kappa_r = 0.80 \times 10^{-4}$ and $\kappa_F = 4.0 \times 10^{-4}$ per metre: what is the error of $F$? If the height is spread evenly between 20 m and 60 m from frame to frame, what scatter does the path add to the retrievals, and which spread of heights would add as much scatter as the frame noise of 0.10?

### C2.

The frames are $\mathcal N(F^\ast, 0.145^2)$ and the model is $\mathcal N(\theta, 0.10^2)$. How many nats per frame does the model lose in expected logarithmic score at $\theta = F^\ast$? How many more at $\theta = F^\ast + 0.365$, the true fluorescence? What does the total over 40 frames say about where the posterior will sit?

### C3.

One fixed threshold is tested on $n$ labelled pixels. How many pixels are needed to know its error rate within $\pm 0.02$ with 95 % confidence from Hoeffding's inequality? And from the normal approximation, if the error rate is about 0.125? Why do the two differ, and which form of the PAC-Bayes bound inherits which behaviour?
