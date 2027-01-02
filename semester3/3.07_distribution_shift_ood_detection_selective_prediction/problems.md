# Problems — Week 3.7

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.7`.

**Core: P1 and P2, 0.5 h.** This is what the time budget covers. P2 is the closed-book derivation. Everything else is optional: P3 to P6 take about 15 minutes each, the cumulative section 20 minutes.

---

## Section A — this week

### P1. Abstain or answer (completion)

(a) Posterior probabilities of three classes: $(0.70, 0.20, 0.10)$. Answering costs $1 - \underline{\quad} = \underline{\quad}$ in expectation. With $c = 0.25$ the rule $\underline{\quad}$ (answers or abstains). Abstention is never chosen for $c \ge \underline{\quad}$.

(b) A network predicts five plots with conditional risks $r = 0.01, 0.02, 0.03, 0.06, 0.13$. Complete the lowest risk–coverage curve: at coverage 20 %: $\underline{\quad}$; 40 %: $\underline{\quad}$; 60 %: $\underline{\quad}$; 80 %: $\underline{\quad}$; 100 %: $\underline{\quad}$. Its mean is $\underline{\quad}$.

(c) An empty plot costs $c = 0.04$. Plots answered: $\underline{\quad}$; mean cost per plot: $\underline{\quad}$.

(d) All stated variances are a quarter of the true conditional risks. The curve of (b) changes by $\underline{\quad}$. The rule of (c) now answers $\underline{\quad}$ plots at a mean cost of $\underline{\quad}$.

### P2. The derivation (goal and hint)

(a) Derive Chow's rule for $K$ classes: 0–1 loss, abstention cost $c$.
(b) Derive its regression counterpart for a given predictor $f$ and squared error, and the special case $f = m$.
(c) Show that the error share $\mathcal E$ and the reject share $\mathcal R$, as functions of the threshold $t$, satisfy $d\mathcal E/d\mathcal R = -t$, and confirm from it that $t = c$ is optimal.

*Hint.* Write the expected cost as one integral over $x$. What does the integrand at $x$ depend on?

### P3. Error rates without labels (bare)

(a) Show that the cost of Chow's rule is $\int_0^c\mathcal R(t)\,dt$.
(b) Two classes, $x \mid y \sim \mathcal N(\pm1, 1)$, equally frequent. Compute threshold, error share, reject share and cost for $c = 0.1$, and the same for a classifier whose logits are twice too large.
(c) Someone monitors a classifier in use by computing $\int_0^c\mathcal R(t)\,dt - c\,\mathcal R(c)$ from its stated probabilities on unlabelled images, and reports it as the error share. Under which kind of shift is this right and under which not?

### P4. Ranking (bare)

(a) Prove that among selectors with coverage at least $\varphi^\ast$ the threshold on $r(x)$ has the smallest selective risk.
(b) $x \sim U(0, 1)$, $\sigma(x) = 0.1 + 0.4x$; the predictor is off by 0.5 for $x < 0.2$ and right elsewhere; $c = 0.09$. Compute the mean cost of thresholding $r$, of thresholding $\sigma^2$, and of always answering.

### P5. Three shifts (bare)

(a) Two classes, stressed and healthy, equally frequent in training. A pixel has $P(\text{stressed} \mid x) = 0.7$. In the new region only 10 % of the pixels are stressed, and each class looks as before. Compute the new posterior probability. Which shift is this? Does the decision change?
(b) Regression with $\sigma = 0.15$, label distribution tilted by $\mathrm e^{4y}$. By how much does the conditional mean move?
(c) Prove that no test on unlabelled inputs detects a pure concept shift.
(d) One input is normal and moves by one standard deviation. Give the best attainable AUROC for a single case, the total variation distance and the general bound.

### P6. The monitor (bare)

(a) Ten independent tests at 5 %: probability of at least one false alarm?
(b) Prove that the relative ranks of an exchangeable sequence without ties are independent and uniform.
(c) The bets $\kappa p^{\kappa - 1}$ with $\kappa = 0.9$ and $\kappa = 0.5$ watch 300 arrivals without shift. Compute the expected logarithm of their wealth. What follows for the choice of $\kappa$?
(d) A shift then begins; every shifted score exceeds all earlier scores, of which there are about 1300. How many arrivals does the average over nine bets need to reach 20, if only the bet $\kappa = 0.9$ matters?

---

## Section C — cumulative (unlabelled)

### C1.

A threshold was fixed in advance. Of 480 cases accepted on validation data 18 were wrong. Give the one-sided 95 % upper limit of the selective risk. What does it become if the threshold was the best of 20 tried on the same data, and for which flights does either number hold?

### C2.

A patch at half illumination has a noise of 0.26 in the normalised fluorescence. The price of an empty pixel is $c = 0.09$. The band depth of the flight is 0.3 % larger than the value used; $r = 0.40$, $E_\text{out} = 1200$, $d = 0.40$. What does the rule do with its stated variance, and what should it do? Name the shift, and an instrument that reveals it.

### C3.

Every pixel has the same true variance $\sigma^2 = 1.2\,c$, so all should be withheld. The variance is estimated for each pixel from four repeated values. Which share of the pixels is kept, and what is the true variance of those kept?
