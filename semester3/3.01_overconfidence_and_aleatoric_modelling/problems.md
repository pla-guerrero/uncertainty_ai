# Problems — Week 3.1

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=3.1`. The derivation (P2) comes first; the time budget of this week covers P1–P3 closed-book and the rest as far as you get. Suggested time 0.5 h for P1–P3, and as much again if you do all.

Unless told otherwise: a superpixel in the canopy has label noise $\sigma_t = 0.089$, one in the dark strip 0.036; the loss per point is $\ell = \tfrac12 s + \tfrac12(y - \mu)^2e^{-s}$ with $s = \log\sigma^2$.

---

## Section A — this week

### P1. Gradients at one point (completion)

A canopy superpixel has label $y = 1.90$. The network outputs $\mu = 1.30$ and $\sigma = 0.40$.

(a) Complete: $\partial\ell/\partial\mu = (\underline{\quad} - \underline{\quad})/\underline{\quad} = \underline{\quad}$.
(b) Complete: $\partial\ell/\partial s = \tfrac12\big(1 - \underline{\quad}/\underline{\quad}\big) = \underline{\quad}$. Gradient descent therefore moves $s$ $\underline{\quad}$ (up or down).
(c) Complete, for β-NLL: with $\beta = \tfrac12$ both gradients are multiplied by $\underline{\quad}$, giving $\underline{\quad}$ and $\underline{\quad}$; with $\beta = 1$ by $\underline{\quad}$, giving $\underline{\quad}$ and $\underline{\quad}$.
(d) A dark superpixel has $y = 0.20$, $\mu = 0.25$, $\sigma = 0.04$. Compute its $\partial\ell/\partial\mu$, and the ratio of the weights per unit residual of the two superpixels under the NLL.
(e) The mean at the canopy superpixel stays 0.60 below the truth. To what value does its variance output settle, and what is the ratio of (d) then?

### P2. The derivation (goal and hint)

Labels are $y = m + \varepsilon$ with $\mathbb E\varepsilon = 0$ and $\mathbb V\varepsilon = \sigma_t^2$; the mean output is off by $b = \mu - m$.

(a) Derive $\partial\ell/\partial\mu$ and $\partial\ell/\partial s$, and their expectations over $y$.
(b) Show that the expected $\partial\ell/\partial s$ vanishes if and only if $\sigma^2 = \sigma_t^2 + b^2$.
(c) With the variance at that value, show that the expected pull on the mean is $b/(\sigma_t^2 + b^2)$, find the misfit at which it is largest and its value there, and give its behaviour for $b \gg \sigma_t$. Of which function of $b$ is it the derivative?
(d) Repeat (a) to (c) for $\ell_\beta = \lfloor\sigma^{2\beta}\rfloor\,\ell$. Identify the function of $b$ whose derivative is the pull for $\beta = \tfrac12$ and for $\beta = 1$.
(e) State in two sentences why high-variance points are under-trained by the NLL, distinguishing a variance that is high because the noise is high from one that is high because the fit is poor.

*Hint.* $\mathbb E(y - \mu)^2 = \mathbb E(\varepsilon - b)^2$. The stop-gradient means the factor $\sigma^{2\beta}$ is a number, not a function of $s$, when you differentiate.

### P3. Time to fit (bare)

Each point has its own mean parameter, the variance output is settled as in P2(b), and the mean follows gradient flow $db/dt = -\lambda\,g_\beta(b)$.

(a) Show that in units of the time constant of an already fitted point, and with $u = b/\sigma_t$, the flow is $du/d\tau = -u\,(1 + u^2)^{\beta - 1}$.
(b) Derive the time for the misfit to fall from $u_0$ to 1 for $\beta = 0$ and for $\beta = 1$. Evaluate both for $u_0 = 5$ and $u_0 = 10$.
(c) Show that for $\beta = \tfrac12$ the time is $\big[\sqrt{1 + u^2} - \operatorname{arsinh}(1/u)\big]_1^{u_0}$ and evaluate it for $u_0 = 10$.
(d) Name the two idealisations in this calculation and say in which direction each is likely to err for a real network.

### P4. Softmax (bare)

(a) A network classifies every training point correctly. Show that multiplying all logits by $a > 1$ lowers the cross-entropy of every training point, and state what this implies for training without regularisation.
(b) Two classes; at some test point the logit margin is $z_1 - z_2 = 2$. Give the confidence. The optimiser then triples all logits: give the confidence again. Points of this kind turn out to be classified correctly 80 % of the time: which temperature calibrates them?
(c) Name one defect of the classifier that no temperature can repair, and one region of input space where a temperature fitted on validation data has no authority.

### P5. The price of the fix (bare)

A uniform target is seen by equal numbers of dark superpixels ($\sigma_1 = 0.036$) and canopy superpixels ($\sigma_2 = 0.089$). Its fluorescence is estimated by a weighted mean with weights $w_i \propto \sigma_i^{2\beta - 2}$.

(a) Show that the variance of a weighted mean of independent observations is $\sum w_i^2\sigma_i^2/(\sum w_i)^2$, and that it is smallest for $w_i \propto \sigma_i^{-2}$.
(b) Compute the efficiency (variance of the best estimate over variance of the estimate) for $\beta = \tfrac12$ and $\beta = 1$.
(c) Under which circumstances is that loss worth accepting?

### P6. The decomposition, and a test without truth (bare)

(a) Five networks predict, at one canopy superpixel, the means 1.42, 1.50, 1.47, 1.55, 1.46, each with $\hat\sigma = 0.09$. Compute the "aleatoric", "epistemic" and total standard deviations.
(b) Instead, all five miss the truth by the same 0.30 and their variance outputs have settled. What does each term report, what is the actual root-mean-square error of the ensemble mean against a new label, and which term contains the misfit?
(c) A known radiance $\iota$ is added to the raw frames of both bands through the calibration coefficients $\hat c_\text{in}$, $\hat c_\text{out}$, and the fluorescence is retrieved with band depth $\hat d$. Show that the retrieved increment is $\iota$ whatever the three values are. List two things the test exercises and three it cannot see.
(d) Per pixel the retrieval noise is 0.64. In a block of sixteen pixels eight are injected and eight are not. Give the standard deviation of the estimated increment. With $\iota \sim U(0, 3)$ per block, how many blocks determine the response slope to $\pm 0.01$?

---

## Section C — cumulative (unlabelled)

### C1.

In the canopy the true mean is $\bar F \pm 0.42$ with equal probability (the rows, idealised as a square wave), and the label noise is 0.089. Forecaster A reports $\mathcal N(\bar F,\ 0.089^2 + 0.42^2)$ for every superpixel. Forecaster B knows the sign and reports $\mathcal N(\bar F \pm 0.42,\ 0.089^2)$.

(a) Compute the difference of their expected logarithmic scores.
(b) The best forecast that does not use the sign is the two-component mixture. Split the difference of (a) into the information A did not have and the penalty for the shape of A's forecast.
(c) What is the coverage of A's central 95 % interval?

### C2.

A uniform target gives every pixel a mean signal of 30 000 DN above dark. The camera has gain 0.5 DN per electron, read noise 4 DN and a pixel response non-uniformity of 1 %. A mean–variance network is trained on pixel values with the target's radiance as its only input.

(a) Trained on single frames, to what standard deviation does the variance output converge, and how does it compare with the temporal noise?
(b) Trained on the average of fifty frames per pixel?
(c) Which additional input would let the network move the excess from the variance to the mean, and what has it then learned?

### C3.

All labels of the training set were retrieved with a band depth that is 0.5 % too large. What does a mean–variance network trained on them report for the mean and the standard deviation of a canopy superpixel (reflectance 0.50, as in the worked example of the notes) whose true fluorescence is 1.5? Express the error of its mean in units of its reported standard deviation, and say where in the result this error has to be accounted for.
