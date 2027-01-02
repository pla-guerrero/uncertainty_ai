# Problems — Week 3.6

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.6`. The budget of this week gives the derivation and the problem set half an hour together. **Core: P1 and P2** (P2 is the derivation of the week). Everything else is optional; if you have a little more time take P3, then C2.

Notation of the notes: $(\gamma, \upsilon, \alpha, \beta)$ the evidential outputs, $c$ the squared scale of the Student-t predictive, $\lambda$ the weight of the regulariser, $\bar r$ the mean absolute residual.

---

## Section A — this week

### P1. Reading an evidential output (completion, core)

A network returns $\gamma = 1$, $\upsilon = 0.5$, $\alpha = 2.5$, $\beta = 0.3$.

(a) Complete: $\mathbb E[\sigma^2] = \underline{\quad}/\underline{\quad} = \underline{\quad}$; $\ \mathbb V[\mu] = \underline{\quad}$; $\ \mathbb V[y] = \underline{\quad}$.
(b) Complete: the predictive is a Student-t with $\underline{\quad}$ degrees of freedom and squared scale $c = \underline{\quad}$; its variance is $c \cdot \underline{\quad} = \underline{\quad}$.
(c) Complete: with $\upsilon = 4$ and the same $\gamma$, $\alpha$, the value $\beta = \underline{\quad}$ leaves the predictive unchanged. The epistemic variance is then $\underline{\quad}$ and the epistemic share has gone from $\underline{\quad}$ to $\underline{\quad}$.

### P2. The Student-t predictive and its variance terms (goal and hint, core)

$\sigma^2 \sim \text{Inv-Gamma}(\alpha, \beta)$, $\mu \mid \sigma^2 \sim \mathcal N(\gamma, \sigma^2/\upsilon)$, $y \mid \mu, \sigma^2 \sim \mathcal N(\mu, \sigma^2)$.

(a) Derive the density of $y$ and identify location, squared scale and degrees of freedom.
(b) Derive $\mathbb E[\sigma^2]$, $\mathbb V[\mu]$ and $\mathbb V[y]$, and check the last against the variance of the Student-t.
(c) Show that the predictive does not identify the four parameters, and that the epistemic share can take any value in $(0, 1)$.
(d) One sentence: what then decides the share that a trained network reports?

*Hint.* Integrate over $\mu$ first (sum of independent normal terms). The remaining integral over $\sigma^2$ is the normalising constant of another inverse-gamma density.

### P3. Replicates (bare)

(a) Show that two observations sharing one draw of $(\mu, \sigma^2)$ have correlation $1/(1 + \upsilon)$.
(b) Ten thousand superpixels are each retrieved twice from consecutive frames of a hovering platform. The two values have a correlation of 0.80. What is $\upsilon$? Which two variances have you separated?
(c) Is the $\mathbb V[\mu]$ found in this way an uncertainty of the retrieval? Of what is it the variance?

### P4. Where training stops (bare)

One input with its own parameters, gradient flow on the mean likelihood loss in $\log\upsilon$ and $\log\beta$; $\alpha = 2$ stays fixed.

(a) Show that $I = \log\upsilon + \upsilon + \log\beta$ is conserved.
(b) The data require $c\,\alpha = 1$. Start from $\upsilon = 1$, $\beta = 2$. Set up the equation for the final $\upsilon$ and verify that $\upsilon = 1.659$ solves it. Repeat for the start $\upsilon = 0.2$, $\beta = 2$, with the solution 0.649. Give both epistemic shares. What happens to a start at $\upsilon = 1$, $\beta = 1/2$?
(c) With the regulariser, $1/\upsilon$ eventually grows at the rate $\lambda\bar r$. For $\lambda = 0.01$, $\bar r = 0.16$: how much does $1/\upsilon$ gain in a time of 1000? What happens to this number if the data set is ten times larger?

### P5. Predicting the error directly (bare)

Squared loss; $f$ a fitted network with misfit $b = f(x) - m(x)$, label noise $\sigma_t^2$.

(a) Show that the expected out-of-sample squared error at $x$ is $\sigma_t^2 + b^2$.
(b) $\sigma_t = 0.20$, $b = 0.25$. A DEUP-type estimator learns the expected squared error exactly. Give its epistemic estimate when the noise variance comes from replicates, and when it comes from the variance head of the same network, which satisfies condition E of Week 3.1.
(c) Would the estimator notice the `shift` set of the lab?

### P6. What a Lipschitz bound buys (bare)

A network of four residual blocks with branch constant $\kappa = 0.5$ after an isometric input map; output layer a GP with $s = 1$, $\ell = 1$; $N = 400$ training points, noise standard deviation 0.1.

(a) Give the bounds on $\lVert h(x) - h(x')\rVert/\lVert x - x'\rVert$.
(b) At what input distance from all training data is the posterior variance guaranteed to be at least half the prior variance? Compare with the hidden distance needed.
(c) Give a residual block with $\kappa = 1$ for which every uncertainty statement based on $h$ fails.

---

## Section C — cumulative (unlabelled)

### C1.

A colleague reports a network's epistemic standard deviation of 0.153 at 1000 training points and 0.153 at 3000. The label noise has a standard deviation of 0.2. By what factor would a posterior standard deviation of a well-specified regression have fallen? Design a test of the colleague's number that needs no truth, only the ability to retrain.

### C2.

Two forecasts for the pixels of one leaf have the same predictive variance, 3. One has an epistemic share of 1/3, the other of 1/11. The epistemic part is common to the 16 pixels of a superpixel, the aleatoric part independent. Compute the standard deviation of the superpixel mean under each. Which data could tell the forecasts apart, and which scores cannot?

### C3.

The band depth is larger than assumed by 0.004. Compute the error of the FLD retrieval for the default scene ($r = 0.40$, $F = 1.5$) and for $r = 0.10$ and $0.50$ with the same $F$. Why may you not use the sensitivity $-254.6$ for the last two? Which of the three methods of the lab could flag this error, and which measurement would?
