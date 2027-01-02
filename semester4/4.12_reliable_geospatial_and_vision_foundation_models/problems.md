# Problems — Week 4.12

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.12`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2; add P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. How large is a last-layer uncertainty? (completion) — core

A frozen encoder gives $p = 32$ standardised features; a linear head is fitted on $n = 400$ home tiles with $\sigma = 0.44$ and a flat prior.

(a) Complete: $u_\text{ep}^2 = \dfrac{\sigma^2}{\underline{\quad}}\,\big(\underline{\quad} + D^2\big)$. The mean of $D^2$ over the fitting tiles is $\mathrm{tr}(S^{-1}S) = \underline{\quad}$, so at such a tile $u_\text{ep} = \underline{\quad}$.
(b) Complete: a tile from another region has $D^2 = 250$. Then $u_\text{ep} = \underline{\quad}$ and the predictive standard deviation is $\underline{\quad}$.
(c) Complete: $u_\text{ep} = \sigma$ requires $D^2 = \underline{\quad}$.
(d) The same $S$, but 4000 home tiles: $u_\text{ep}$ at the tile of (b) is $\underline{\quad}$. Is the prediction there now ten times better in variance?

### P2. The last layer, closed-book (goal and hint) — core

Under A1–A3 show (a) that the posterior of $(b, \mathbf w)$ is normal with the stated mean and covariance and that the Laplace approximation has no error; (b) that $u_\text{ep}^2 = \frac{\sigma^2}n\big(1 + D_a^2\big)$.

*Hint.* Write the negative log posterior; use $Z^\top\mathbf 1 = 0$ for the mixed second derivatives.

### P3. The probit correction (bare)

(a) Derive $\int s(f)\,\mathcal N(f; m, v)\,df \approx s\big(m/\sqrt{1 + \pi v/8}\big)$.
(b) Evaluate it for $m = 2$, $v = 3$, and the limit for a tile that lies infinitely far along the same ray.
(c) A colleague hopes that last-layer Laplace will raise the accuracy in a new region. Answer with one line of algebra.

### P4. What a one-number encoder keeps (bare)

Two bands, $L_\text{out} = E_\text{out}r/\pi + F$ and $L_\text{in} = dE_\text{out}r/\pi + F$, $E_\text{out} = 1200$, $d = 0.40$; $r$ and $F$ independent, standard deviations 0.04 and 0.5.

(a) Give the covariance matrix of $(L_\text{out}, L_\text{in})$, its eigenvalues, and the share of variance that the best one-dimensional linear encoder retains.
(b) Which share of the variance of $F$ is linearly recoverable from the code? And from both bands?
(c) A head for $F$ is fitted on the code. Approximately, what is its $\sigma$, what is its home coverage at 90 %, and what is the coverage in a region where $F$ is lower by 1?
(d) Name two measurements on home data that reveal the problem, and one change to the pretraining that removes it.

### P5. Regions (bare)

(a) In a region the prediction error is normal with mean 1.239 and standard deviation 0.763; the home-calibrated half-width is 0.947. Compute the coverage.
(b) How many labelled tiles of that region does a finite conformal 95 % interval need?
(c) You have 2000 labelled tiles from 12 regions and will fly in a new one. State an interval whose guarantee refers to new regions, its assumption, and what the 2000 contribute.

### P6. A shift seen through an encoder (bare)

Home inputs are $\mathcal N(0, I_2)$; a new region has mean $(0.5, 1.2)$ and the same covariance. The encoder returns the first coordinate. The label is $Y = x_2 + $ noise of standard deviation 1.

(a) Give the largest AUROC for one tile from the input, and from the embedding.
(b) Show with the numbers that the bound of Result 5 is respected.
(c) Which of the four quantities — prediction, last-layer variance, embedding distance, error — changes by how much (qualitatively for the first three, in numbers for the bias)?

---

## Section C — cumulative (unlabelled)

### C1.

A home calibration set of 400 tiles gives a 90 % conformal interval. On 1000 test tiles of a neighbouring region it covers 82.4 %. Could this be the luck of one calibration set and one test set?

### C2.

To get "the uncertainty of a foundation model" someone trains five linear heads on the same frozen embeddings, with five random initialisations and ridge regularisation, to convergence, and uses their spread. What spread will be found, and why? What would have to differ between the members?

### C3.

As third channel of the pretraining you choose the contrast $L_\text{in} - \hat d\,L_\text{out}$ with a band depth $\hat d$ that is too large by 1 %. Scene: $d = 0.40$, $L_\text{out} = 154.29$, $F = 1.5$. By how much does the contrast change, expressed as an apparent change of $F$? Why does standardisation hide this at home, and when does it return?
