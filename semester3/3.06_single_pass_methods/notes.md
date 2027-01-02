# Week 3.6 — Single-pass methods

Notation: [NOTATION.md](../../NOTATION.md). Cross-checks are in section 14. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $(\gamma, \upsilon, \alpha, \beta)$ the four outputs of an evidential regression network, with $\upsilon, \beta > 0$ and $\alpha > 1$; $c$ the squared scale and $\nu$ the degrees of freedom of a Student-t distribution $\mathrm{St}(y; \gamma, c, \nu)$; $\lambda$ the weight of the evidential regulariser and $\bar r = \mathbb E\lvert y - \gamma\rvert$ the mean absolute residual; $\sigma_t$ the true noise standard deviation; $h(x)$ the hidden representation before the last layer, $L$ the number of residual blocks and $\kappa < 1$ the Lipschitz bound of a residual branch; $\Phi(x) \in \mathbb R^D$ random features, $\ell$ a kernel length, $s^2$ a prior variance; $\lVert\cdot\rVert_2$ of a matrix its largest singular value.

## 1. The problem

Sampling a posterior (Week 3.3), linearising around one (Week 3.4) or training several networks (Week 3.5, *Ensembles, SWAG and Laplace in practice*) costs several passes, a large matrix or several trainings. Single-pass methods promise the same information from one network evaluated once. They fall into two groups with different logical status. The first group lets the network **output a distribution over distributions** and trains it on data: evidential deep learning, prior networks. The second **measures the distance** of an input from the training data in a hidden space whose geometry is controlled: DUQ, SNGP, DUE. Two further proposals, direct prediction of the excess risk and epistemic neural networks, are in section 9. This week derives what each can know. For the first group the answer is negative and can be proved in a few lines; for the second it is positive and conditional.

## 2. Result 1: the predictive distribution of the evidential model

**Assumptions (the model of Amini et al.).** **E1** $\sigma^2 \sim \text{Inv-Gamma}(\alpha, \beta)$, with density $\dfrac{\beta^\alpha}{\Gamma(\alpha)}(\sigma^2)^{-\alpha - 1}e^{-\beta/\sigma^2}$. **E2** $\mu \mid \sigma^2 \sim \mathcal N(\gamma, \sigma^2/\upsilon)$. **E3** $y \mid \mu, \sigma^2 \sim \mathcal N(\mu, \sigma^2)$. E1 and E2 together are the normal-inverse-gamma distribution, the conjugate prior of a normal sample (Week 1.9).

**Claim.** (a) $y \sim \mathrm{St}\!\left(\gamma,\ c,\ 2\alpha\right)$ with $c = \dfrac{\beta(1 + \upsilon)}{\upsilon\alpha}$.

(b) For $\alpha > 1$: $\ \underbrace{\mathbb E[\sigma^2] = \dfrac{\beta}{\alpha - 1}}_{\text{"aleatoric"}}$, $\quad \underbrace{\mathbb V[\mu] = \dfrac{\beta}{\upsilon(\alpha - 1)}}_{\text{"epistemic"}}$, and they add up to $\mathbb V[y] = c\,\dfrac{\alpha}{\alpha - 1}$.

*Derivation.* (a) Integrate $\mu$ out first. Given $\sigma^2$, $y = \gamma + (\mu - \gamma) + (y - \mu)$ is a sum of independent normal terms, so $y \mid \sigma^2 \sim \mathcal N\big(\gamma, \sigma^2(1 + 1/\upsilon)\big)$. Write $e = y - \gamma$, $q = (1 + \upsilon)/\upsilon$ and $t = \sigma^2$. Then

$$p(y) = \int_0^\infty \frac{e^{-e^2/2qt}}{\sqrt{2\pi qt}}\,\frac{\beta^\alpha}{\Gamma(\alpha)}\,t^{-\alpha - 1}e^{-\beta/t}\,dt = \frac{\beta^\alpha}{\Gamma(\alpha)\sqrt{2\pi q}}\int_0^\infty t^{-(\alpha + \frac12) - 1}\,e^{-(\beta + e^2/2q)/t}\,dt .$$

The integrand is an unnormalised inverse-gamma density with parameters $\alpha + \tfrac12$ and $\beta + e^2/2q$, so the integral is $\Gamma(\alpha + \tfrac12)\,(\beta + e^2/2q)^{-(\alpha + 1/2)}$ and

$$p(y) = \frac{\Gamma(\alpha + \frac12)}{\Gamma(\alpha)}\,\frac{1}{\sqrt{2\pi q\beta}}\left(1 + \frac{e^2}{2q\beta}\right)^{-(\alpha + \frac12)} .$$

The Student-t density is $\dfrac{\Gamma(\frac{\nu + 1}2)}{\Gamma(\frac\nu2)\sqrt{\pi\nu c}}\left(1 + \dfrac{e^2}{\nu c}\right)^{-(\nu + 1)/2}$. Matching exponents gives $\nu = 2\alpha$; matching the bracket gives $\nu c = 2q\beta$, hence $c = q\beta/\alpha$; the prefactors then agree.

(b) $\mathbb E[\sigma^2] = \dfrac{\beta^\alpha}{\Gamma(\alpha)}\displaystyle\int_0^\infty t^{-\alpha}e^{-\beta/t}dt = \dfrac{\beta^\alpha}{\Gamma(\alpha)}\,\dfrac{\Gamma(\alpha - 1)}{\beta^{\alpha - 1}} = \dfrac{\beta}{\alpha - 1}$. By the law of total variance $\mathbb V[\mu] = \mathbb E[\sigma^2/\upsilon] + \mathbb V[\gamma] = \mathbb E[\sigma^2]/\upsilon$, and $\mathbb V[y] = \mathbb E[\sigma^2] + \mathbb V[\mu] = \dfrac{\beta(1 + \upsilon)}{\upsilon(\alpha - 1)}$, which is $c\,\alpha/(\alpha - 1)$, the variance $c\,\nu/(\nu - 2)$ of the Student-t. $\qquad\blacksquare$

The negative log likelihood used for training is the negative logarithm of (a); with $\Omega = 2\beta(1 + \upsilon)$ it reads $\tfrac12\log\tfrac\pi\upsilon - \alpha\log\Omega + (\alpha + \tfrac12)\log(\upsilon e^2 + \Omega) + \log\Gamma(\alpha) - \log\Gamma(\alpha + \tfrac12)$. Amini et al. add $\lambda\,\lvert y - \gamma\rvert\,(2\upsilon + \alpha)$, a penalty on "evidence" in proportion to the error.

**What it means.** The names come from Bayesian updating. After $N$ observations a conjugate posterior has $\upsilon_N = \upsilon_0 + N$ and $\alpha_N = \alpha_0 + N/2$, so $\upsilon$ counts observations of the mean, and $\mathbb V[\mu] \approx \sigma^2/N$ is ignorance that data remove. In the evidential network nobody counts observations. The four numbers are outputs of a function fitted by minimising a loss. Whether $\upsilon$ means the same there is a question about that loss.

## 3. Result 2: the likelihood does not identify the epistemic term

**Claim.** (a) Two parameter sets with equal $\gamma$, $\alpha$ and $c$ give the same predictive distribution. For fixed $(\gamma, \alpha, c)$ the curve

$$\beta(\upsilon) = c\,\alpha\,\frac{\upsilon}{1 + \upsilon}, \qquad \upsilon \in (0, \infty),$$

has one density $p(y)$, and along it the epistemic share of the variance is $\dfrac{\mathbb V[\mu]}{\mathbb V[y]} = \dfrac{1}{1 + \upsilon}$, which takes every value in $(0, 1)$. (b) If instead two observations $y_1, y_2$ share one draw of $(\mu, \sigma^2)$, their correlation is $1/(1 + \upsilon)$ (for $\alpha > 1$), and $\upsilon$ is identified.

*Derivation.* (a) By Result 1 the density depends on the parameters only through $(\gamma, c, 2\alpha)$. Solve $c = \beta(1 + \upsilon)/\upsilon\alpha$ for $\beta$. The share is $\dfrac{1/\upsilon}{1 + 1/\upsilon}$ by Result 1(b). (b) $\mathrm{Cov}(y_1, y_2) = \mathbb V[\mu]$, because the two deviations $y_k - \mu$ are uncorrelated with each other and with $\mu$; $\mathbb V[y_k] = \mathbb E[\sigma^2] + \mathbb V[\mu]$. The ratio is the share of (a), a one-to-one function of $\upsilon$ and a property of the joint distribution of the pair. $\qquad\blacksquare$

**What it means.**

- Four outputs, three identifiable numbers. No amount of data and no better network changes that, because the flat direction belongs to the density. In the lab the profile of the likelihood over $\upsilon$ is flat to $10^{-8}$ for 20 000 single observations and spans thousands of units for 20 000 pairs.
- What is identified, the total predictive distribution, is an honest heavy-tailed version of the mean–variance network of Week 3.1, with that week's strengths and failures.
- Pairs rescue $\upsilon$, but it then is the ratio of the variance within groups to the variance between groups (Week 1.10), a property of the population. More groups determine it better; they do not increase it.
- The same holds for classification. A **Dirichlet** output with parameters $a_1, \dots, a_K$ and sum $S$ predicts class $k$ with probability $a_k/S$, so the likelihood of a label is invariant under $a \to \text{const} \times a$, and the "evidence" $S$ is not identified. Sensoy et al. use $a_k = e_k + 1$, the vacuity $K/S$ as uncertainty, an expected squared error $\sum_k\big[(y_k - p_k)^2 + p_k(1 - p_k)/(S + 1)\big]$ with $p_k = a_k/S$, and a Kullback–Leibler penalty towards the uniform Dirichlet. At fixed $p$ their data term decreases in $S$ for every data set; the penalty and the training schedule stop it.

> **Why?** The evidential network of the lab and a mean–variance network reach nearly the same log score. Why can no comparison of log scores on single held-out observations decide whether its epistemic output is right?

## 4. Result 3: along the blind direction, training remembers its start

**Assumptions.** **F1** The input considered has its own four parameters (no shared weights). **F2** They follow the gradient flow of the mean loss in the coordinates $\log\upsilon$, $\log\beta$ and any coordinates for $\alpha$ and $\gamma$.

**Claim.** (a) Without the regulariser the quantity $I = \log\upsilon + \upsilon + \log\beta$ is constant during training, for every data set. (b) With the regulariser $\dot I = -2\lambda\bar r\,\upsilon(1 + \upsilon)$. Once $c$ and $\alpha$ have settled and $\upsilon$ is small, $\dfrac{d}{dt}\dfrac1\upsilon \to \lambda\bar r$.

*Derivation.* (a) The loss depends on $\upsilon$ and $\beta$ only through $\log c = \log\beta + \log(1 + \upsilon) - \log\upsilon - \log\alpha$. Let $g = \partial\mathcal L/\partial\log c$. Then $\partial\mathcal L/\partial\log\beta = g$ and $\partial\mathcal L/\partial\log\upsilon = g\Big(\dfrac{\upsilon}{1 + \upsilon} - 1\Big) = -\dfrac{g}{1 + \upsilon}$. The flow is $\dfrac{d\log\beta}{dt} = -g$ and $\dfrac{d\log\upsilon}{dt} = \dfrac{g}{1 + \upsilon}$, so $(1 + \upsilon)\,\dfrac{d\log\upsilon}{dt} + \dfrac{d\log\beta}{dt} = 0$. The left side is $dI/dt$, since $(1 + \upsilon)\,d\log\upsilon = d(\log\upsilon + \upsilon)$. (b) The penalty adds $2\lambda\bar r\,\upsilon$ to $\partial\mathcal L/\partial\log\upsilon$ and nothing to $\partial\mathcal L/\partial\log\beta$; multiply by $-(1 + \upsilon)$. With $c$ and $\alpha$ constant, $\log\beta = \text{const} + \log\upsilon - \log(1 + \upsilon)$ gives $\dot I = \Big(1 + \upsilon + \dfrac{1}{1 + \upsilon}\Big)\dfrac{d\log\upsilon}{dt}$, which tends to $2\,d\log\upsilon/dt$ for small $\upsilon$. Hence $d\log\upsilon/dt \to -\lambda\bar r\,\upsilon$, which is the claim. $\qquad\blacksquare$

**What it means.** The data choose the point where the curve $I = \text{const}$ crosses the curve of Result 2. The curve itself is chosen by the initialisation. With the regulariser the epistemic-to-aleatoric ratio $1/\upsilon$ grows in proportion to $\lambda$ and to the **training time**. The number of observations occurs nowhere: the loss is a mean, and more data change only how precisely $c$ and $\bar r$ are known. In the lab the flow conserves $I$ to $10^{-8}$; starts at $\upsilon = 0.1$, 0.5 and 2 end with epistemic shares of 0.88, 0.72 and 0.42 for the same data and a predictive variance that differs by about 1 %. In a real network the parameters are coupled through shared weights and pass through softplus functions; $I$ is then not conserved exactly. The dependence on start, $\lambda$ and time is what the lab measures there.

## 5. Result 4: the optimum of the regularised loss

**Assumptions.** F1, and $y \sim \mathcal N(m, \sigma_t^2)$ at this input. Let $K(\alpha) = \min_c\mathrm{KL}\big(\mathcal N(m, \sigma_t^2)\,\Vert\,\mathrm{St}(m, c, 2\alpha)\big)$.

**Claim.** For $\lambda > 0$ the expected loss has no minimiser. Its infimum is approached as $\upsilon \to 0$ with $\beta \to 0$ on the curve of Result 2: the aleatoric term tends to 0 and the epistemic term to the whole predictive variance. The other parameters tend to $\gamma = m$ and to the $\alpha_\star \ge 1$ that minimises $K(\alpha) + \lambda\bar r\,\alpha$, with $\bar r = \sigma_t\sqrt{2/\pi}$. For large $\alpha$, $K(\alpha) \approx 3/16\alpha^2$, so $\alpha_\star \approx (3/8\lambda\bar r)^{1/3}$ when $\lambda\bar r$ is small.

*Derivation.* By symmetry and unimodality of both the noise and the Student-t density, $\gamma = m$ minimises the expected likelihood term for any $(\upsilon, \alpha, \beta)$, and it minimises $\mathbb E\lvert y - \gamma\rvert$. The expected loss is then, up to a constant, $\mathrm{KL}(c, \alpha) + \lambda\bar r\,(2\upsilon + \alpha)$. For any $(c, \alpha)$ the curve of Result 2 offers every $\upsilon > 0$ at the same divergence, and $2\lambda\bar r\upsilon$ is strictly increasing: the infimum over $\upsilon$ is at 0, which is not attained. There $\beta = c\alpha\upsilon/(1 + \upsilon) \to 0$, $\mathbb E[\sigma^2] = \beta/(\alpha - 1) \to 0$ and $\mathbb V[\mu] \to c\alpha/(\alpha - 1)$. What is left is the minimisation over $(c, \alpha)$. For the approximation put $z = (y - m)/\sigma_t$ and expand the Student-t log density in $1/\nu$: relative to the normal it differs by $\tfrac1\nu\big(\tfrac{z^4}{4} - \tfrac{z^2}{2} - \tfrac14\big)$ to first order. In Hermite polynomials the quartic contributes $\tfrac14\mathrm{He}_4(z)$; the $\mathrm{He}_2$ part is removed by the best choice of $c$. The divergence of two nearby densities is half the variance of their log ratio: $\tfrac{1}{2\nu^2}\cdot\tfrac{1}{16}\cdot 4! = \tfrac{3}{4\nu^2} = \tfrac{3}{16\alpha^2}$. Setting $-\tfrac{3}{8\alpha^3} + \lambda\bar r = 0$ gives $\alpha_\star$. $\qquad\blacksquare$

**What it means.**

- At its optimum the evidential loss declares *all* noise epistemic. Trained networks do not get there because training stops; the lab's share rises throughout training, from 0.89 to 0.95 at $\lambda = 0.1$.
- $\alpha_\star$ depends on the product $\lambda\bar r$ alone. The approximation is a limit and is rough at practical values; the numerical minimiser is 5.4 for $\lambda\bar r = 0.0016$ (approximation: 6.2) and 2.2 for 0.016. In the lab the fitted $\alpha$ agrees with the numerical values: 5.1 against 5.5, and 2.2 against 2.3.
- $\bar r$ has the unit of the label. Changing the unit of $y$ changes the effective regularisation unless $\lambda$ is changed inversely. Above $\lambda\bar r \approx 0.104$ the numerical optimum is the boundary $\alpha = 1$, where both variances are infinite although the predictive distribution is an ordinary $\mathrm{St}$ with two degrees of freedom.
- $N$ is absent again. A quantity that ignores $N$ is not a posterior variance.

## 6. Result 5: no loss on single observations can do it

Results 2–4 concern one model. Could a different loss train a second-order output to be right? Let $Q$ be the network's output at an input: a distribution over first-order distributions $p$. Let the truth be a second-order distribution $P$: nature draws $p \sim P$ and then **one** observation $y \sim p$. A loss $\mathcal L(Q, y)$ would be *faithful* if for every $P$ the expected loss had $Q = P$ as its only minimiser, as a strictly proper score has for first-order forecasts (Week 1.11).

**Claim.** No loss $\mathcal L(Q, y)$ is faithful.

*Derivation.* $\mathbb E\,\mathcal L = \mathbb E_{p \sim P}\mathbb E_{y \sim p}\,\mathcal L(Q, y) = \mathbb E_{y \sim \bar p}\,\mathcal L(Q, y)$ with $\bar p = \mathbb E_P[p]$, because the left side is linear in $p$. The expected loss is the same function of $Q$ for all $P$ with the same mean $\bar p$. Take two such distributions, for example $P$ itself (not a point mass) and the point mass at $\bar p$. They have the same minimisers, so these cannot be $\{P\}$ for one and $\{\delta_{\bar p}\}$ for the other. $\qquad\blacksquare$

**What it means.** The argument is that of Bengs, Hüllermeier & Waegeman in its simplest form; their papers treat second-order losses and scoring rules in general and classification in particular, and their later paper states the conclusion for losses in general with the word "seems". The loophole is in the assumption "one observation". A loss on *joint* observations that share $p$ sees more than $\bar p$, as Result 2(b) shows for pairs. And the claim is about losses on the data: information about ignorance can still come from elsewhere, from a prior (Weeks 1.9, 2.1, 3.3), from resampling, or from the distance to the data. That is where the second group of methods starts.

> **Why?** Gaussian-process regression is also fitted to one observation per input, and its posterior variance falls with data and grows away from them. Which step of the argument above does it escape?

## 7. The contested status, precisely

| Statement | Status |
|---|---|
| The evidential predictive depends on three of the four parameters; the epistemic share is free | **Proved** (Results 1, 2). Shown for evidential regression by Meinert, Gawlikowski & Lavin |
| The expected regularised loss is optimised by epistemic share → 1, independent of $N$ | **Proved** for free parameters per input and normal noise (Result 4). For networks with shared weights: an observation |
| No loss on single observations makes a second-order learner faithful | **Proved** in the form of Result 5; Bengs et al. (2022, 2023) for broader statements |
| Evidential epistemic uncertainty does not vanish with infinite data | **Proved** asymptotically for classes of evidential objectives (Shen et al. 2024, building on Bengs et al.) and **observed** (lab: constant from $N = 1000$ to 3000) |
| Evidential outputs often separate unfamiliar inputs from familiar ones on benchmarks | **Observed** by the original authors and others; in the lab true of most networks and false of some |
| Why it works when it works | **Disputed.** Proponents read the output as evidence. Shen et al. describe the methods as energy-based detectors of unfamiliar inputs, useful despite poor uncertainty quantification. Jürgens et al. conclude that the values can be read relatively, not absolutely. Meinert et al. call the regression method a heuristic |
| Whether a modified training (several observations per input, added model uncertainty, explicit out-of-distribution data) repairs it | **Open**; each remedy adds the information that Result 5 says is missing |

**Prior networks** (Malinin & Gales) take the last route: the Dirichlet is trained to be sharp on training data and flat on a designated out-of-distribution set. The epistemic output is then a supervised label, as good as the designated set is representative.

## 8. Result 6: distance awareness and its conditions

Liu et al. call a model **distance aware** if a summary of its predictive uncertainty is a monotone function of the distance between the input and the training inputs. SNGP obtains it from two ingredients: a hidden map that does not destroy distances, and a Gaussian-process output layer that turns hidden distance into variance.

**Assumptions.** **D1** $h = h_L \circ \dots \circ h_1$ after an isometric (or injective linear) input map, with residual blocks $h_l(x) = x + g_l(x)$ and $\lVert g_l(x) - g_l(x')\rVert \le \kappa\lVert x - x'\rVert$, $\kappa < 1$. **D2** The output is $f(x) = F(h(x))$ with $F \sim \mathcal{GP}(0, k)$, $k(h, h') = s^2e^{-\lVert h - h'\rVert^2/2\ell^2}$, $h$ fixed, and independent normal noise of variance $\sigma_i^2 \ge \sigma_\text{min}^2$ at the $N$ training inputs.

**Claim.** (a) $(1 - \kappa)^L\lVert x - x'\rVert \le \lVert h(x) - h(x')\rVert \le (1 + \kappa)^L\lVert x - x'\rVert$. (b) The branch $g(x) = B^\top\mathrm{relu}(A^\top x + a)$ satisfies D1 if $\lVert A\rVert_2\lVert B\rVert_2 \le \kappa$. (c) If $x$ has distance at least $\delta$ from every training input,

$$s^2 \ \ge\ \mathbb V[f(x) \mid \mathcal D] \ \ge\ s^2\left(1 - \frac{N s^2}{\sigma_\text{min}^2}\,e^{-(1 - \kappa)^{2L}\delta^2/\ell^2}\right) .$$

*Derivation.* (a) For one block, $\lVert h_l(x) - h_l(x')\rVert \ge \lVert x - x'\rVert - \lVert g_l(x) - g_l(x')\rVert \ge (1 - \kappa)\lVert x - x'\rVert$ by the reverse triangle inequality, and $\le (1 + \kappa)\lVert x - x'\rVert$ by the triangle inequality. Compose $L$ blocks; the isometric input map changes nothing. (b) $\lVert A^\top x - A^\top x'\rVert \le \lVert A\rVert_2\lVert x - x'\rVert$, relu does not increase distances, and $B^\top$ contributes $\lVert B\rVert_2$. (c) The posterior variance is $s^2 - \mathbf k^\top(K + \Lambda)^{-1}\mathbf k$ with $\Lambda = \mathrm{diag}(\sigma_i^2)$ (Week 2.1). It is at most $s^2$. Since $K \succeq 0$, $(K + \Lambda)^{-1} \preceq \Lambda^{-1} \preceq \sigma_\text{min}^{-2}I$, so the subtracted term is at most $\sum_ik(h(x), h(x_i))^2/\sigma_\text{min}^2$, and by (a) each squared kernel value is at most $s^4e^{-(1 - \kappa)^{2L}\delta^2/\ell^2}$. $\qquad\blacksquare$

**What it means.**

- **Spectral normalisation** enforces (b): after each update every weight matrix whose largest singular value exceeds a bound is divided down to it, the singular value being estimated by power iteration. The lower bound of (a) is the one that matters. It excludes **feature collapse**, the failure described by van Amersfoort et al. in the DUE paper: an unconstrained network may map distant inputs to the features of training points, after which no output layer can tell them apart.
- **The guarantee is weak.** With $\kappa = 0.9$ and three blocks distances may shrink to $0.1^3 = 0.001$ of their size, and the bound in (c) guarantees half the prior variance at a distance of 6579 standardised units for the lab's order of numbers ($N = 1000$, $\sigma_\text{min} = 0.2$, $s = 1$, $\ell = 2$). With preserved distances it is 6.6 units. What holds in practice is an empirical matter: in the lab the smallest measured ratio is 0.58. For convolutional networks Liu et al. themselves use a norm bound of 6, far beyond the range in which (a) says anything.
- **Distance in which units?** D1 protects the Euclidean distance of the *standardised inputs*. That distance is not one of meaning: a brightness change of one standard deviation counts as much as a change of band depth of one standard deviation, whatever they do to $F$. And an input that is familiar but whose relation to the target has changed has distance zero. In the lab's `shift` set the band depth moves by 1 % of its value. To the network this looks like more fluorescence; three quarters of the shifted inputs are possible training inputs and the rest lie just outside. The rms error is 0.75, the claimed total uncertainty 0.2.
- **The features are treated as known.** D2 conditions on $h$. The variance is that of the last layer only; the uncertainty of the features themselves has been left out.
- **(c) is about exact kernels.** SNGP approximates $k$ by random features, next.

**The random-feature layer and its covariance.** With $\Phi_j(x) = \sqrt{2s^2/D}\,\cos(\boldsymbol\omega_j^\top h(x)/\ell + b_j)$, $\boldsymbol\omega_j \sim \mathcal N(0, I)$, $b_j \sim U(0, 2\pi)$, the product $\Phi(x)^\top\Phi(x')$ has expectation $k(h(x), h(x'))$, with fluctuations of order $D^{-1/2}$ (Rahimi & Recht). The model $f = \Phi^\top w$ with $w \sim \mathcal N(0, I)$ is therefore an approximate GP with $D$ weights, and the Laplace approximation of its posterior has covariance

$$\Sigma^{-1} = I + \sum_i\Lambda_i\,\Phi(x_i)\Phi(x_i)^\top, \qquad \mathbb V[f(x)] = \Phi(x)^\top\Sigma\,\Phi(x),$$

with $\Lambda_i = 1/\sigma_i^2$ for normal noise, where it is exact given $h$ and $\sigma_i$ (Week 1.9), and $\Lambda_i = p_i(1 - p_i)$ for a class with predicted probability $p_i$, where it is an approximation (Weeks 1.14, 3.4). $\Sigma$ is accumulated in one pass over the data. Here $N$ enters as it should: each observation adds precision. In the lab the posterior standard deviation on familiar inputs falls with slope $-0.45$ in $\log N$, next to $-0.46$ for an exact GP on the inputs. Too few features cost variance where it is needed: far from the data, $D = 128$ gives 0.79 where the exact kernel gives 0.94.

## 9. Relatives, in one paragraph each

**DUQ** (van Amersfoort et al. 2020) classifies by the distance of a feature vector to one learned centroid per class, $K_c = \exp(-\lVert W_ch(x) - \mathbf e_c\rVert^2/2n\ell^2)$ with $n$ the centroid's dimension, and keeps features sensitive with a two-sided gradient penalty on $\sum_cK_c$. The penalty is a soft version of (a) at the training inputs. Far from all centroids every $K_c$ is small: "none of these". There is no posterior and no $N$. **DUE** keeps the spectral constraint and replaces random features by inducing points (Week 2.2, sparse GPs).

**Direct epistemic prediction (DEUP)** (Lahlou et al.). For squared error the risk of a predictor $f$ at $x$ is $\mathbb E[(y - f(x))^2 \mid x] = \sigma_t^2(x) + (f(x) - m(x))^2$, where $m$ is the conditional mean: noise plus **excess risk**. DEUP trains a second model on the out-of-sample errors of the first, and subtracts an estimate of $\sigma_t^2$. Its target is observable, it includes misspecification, which a posterior variance leaves out, and it does not fall under Result 5 because it predicts a first-order quantity. Two conditions carry the weight: errors must be out of sample, and $\sigma_t^2$ must come from somewhere other than residuals of the same model (replicates, or the photon-transfer curve of Week 1.5). If the noise estimate is a variance head, which settles at $\sigma_t^2 + b^2$ (Week 3.1), the difference is zero by construction. Far from data the error model extrapolates like any other.

**Epistemic neural networks** (Osband et al.) are functions $f(x, \zeta)$ with a random index $\zeta$ drawn once and held fixed across inputs; ensembles ($\zeta$ = member) and Bayesian networks ($\zeta$ = weights) are cases. The **epinet** adds a small network with index input and a fixed random prior function to a large trained one. The authors propose to judge such models by **joint** predictions of several labels, $\mathbb E_\zeta\prod_ip(y_i \mid x_i, \zeta)$: two models with equal marginals can differ there. This is the loophole of Result 5 used as an evaluation principle, and Result 2(b) is its smallest example.

## 10. What the lab shows

Medians over replicates; 1000 training points; the noise-free target is known because the scene is simulated.

| | Evidential | SNGP | Ensemble of 5 |
|---|---|---|---|
| log score on familiar inputs (oracle $-0.26$) | $-0.19$ | $-0.23$ | $-0.22$ |
| epistemic sd, familiar; rms error of the mean | 0.153; 0.049 | 0.032; 0.045 | 0.018; 0.045 |
| bright scenes, AUROC of the epistemic term (range) | 1.00 (0.17–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| bright scenes, epistemic sd; rms error | 1.38; 1.01 | 0.82; 0.77 | 0.48; 1.00 |
| changed band depth, coverage of 95 % intervals | 0.08 | 0.15 | 0.07 |
| slope of log epistemic sd against $\log N$ | $+0.48$ | $-0.45$ | $-0.45$ |
| trained parameters; extra matrix entries | 6372; 0 | 6785; 262 144 | 31 530; 0 |

Three qualifications. The evidential slope is positive because the smallest data set is over-fitted, which shrinks the whole predictive scale; from $N = 1000$ to 3000 the output is constant. A network trained without spectral normalisation detected the bright scenes as well as the SNGP did: with three inputs collapse did not occur, and the lab contains no evidence for the normalisation. And "single pass" is not "cheapest" here: the quadratic form with $D = 512$ costs more than four extra passes through a network this small. For a large body the order reverses.

## 11. Worked example

One input, label noise $\sigma_t = 1$ in some unit, $\alpha$ fixed at 2.

1. **Target.** A predictive variance of 1 requires $c\alpha/(\alpha - 1) = 1$: $c = 0.5$, $c\alpha = 1$.
2. **Start A**, $\upsilon = 0.5$, $\beta = 1$: $I = \log 0.5 + 0.5 + 0 = -0.193$. The end point solves $\log\upsilon + \upsilon + \log\frac{\upsilon}{1 + \upsilon} = -0.193$: $\upsilon = 0.814$, share $1/1.814 = 0.55$.
3. **Start B**, $\upsilon = 2$, $\beta = 1$: $I = 2.693$, $\upsilon = 2.250$, share 0.31. Same predictive distribution, same likelihood.
4. **Conjugate posterior** from $\gamma_0 = 0$, $\upsilon_0 = 0.1$, $\alpha_0 = 2$, $\beta_0 = 1$ and $N = 100$ observations of mean 0 and mean square 1: $\alpha_N = 52$, $\beta_N = 51$, $\upsilon_N = 100.1$; $\mathbb E[\sigma^2] = 1.00$, $\mathbb V[\mu] = 0.00999$. Share 0.01.
5. **Regulariser.** For $\sigma_t = 0.2$ and $\lambda = 0.01$: $\bar r = 0.2\sqrt{2/\pi} = 0.160$, $\lambda\bar r = 0.0016$, $\alpha_\star = 5.4$. Multiply the labels by ten: $\lambda\bar r = 0.016$, $\alpha_\star = 2.2$. Nothing physical has changed.

## 12. What breaks

| Assumption | If it fails |
|---|---|
| F1, own parameters per input | Shared weights couple inputs; $I$ drifts; outside the data the four outputs extrapolate, in directions that differ between initialisations |
| $y$ normal (Result 4) | Heavy-tailed noise keeps $\alpha$ finite without a regulariser; the argument for $\upsilon \to 0$ is unchanged |
| One observation per draw (Result 5) | Replicates or groups make the between-group variance learnable |
| D1, $\kappa < 1$ | No lower bound on distances; with $g(x) = -x$ ($\kappa = 1$) the block maps every input to zero |
| Injective input map, equal widths | Down-sampling and projection lose directions; changes along them are invisible |
| D2, enough random features | Variance far from the data too small by an amount of order $D^{-1/2}$ |
| Relation between input and target unchanged | A method based on input distance does not react as long as the inputs remain ordinary |

## 13. Common misconceptions

1. *"The evidential network counts evidence, as the conjugate update does."* The update adds $N$; the loss is a mean in which $N$ does not occur.
2. *"Its total uncertainty is therefore wrong as well."* The total is identified and is trained by a proper score. Report it, and not the parts.
3. *"The regulariser only matters outside the data."* It sets the split and $\alpha$ at the data. Outside there are no data for it to act on.
4. *"Spectral normalisation makes a network distance aware."* It bounds the distortion of distances. The variance comes from the output layer, and the guarantee from both.
5. *"A high AUROC shows that the epistemic uncertainty is calibrated."* AUROC is unchanged by any increasing transformation of the score.
6. *"Out-of-distribution detection protects the retrieval."* Not against errors after which the inputs still look ordinary: band depth, calibration, path.

## 14. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Predictive | $\mathrm{St}\big(\gamma, \beta(1 + \upsilon)/\upsilon\alpha, 2\alpha\big)$; $\mathbb E\sigma^2 = \beta/(\alpha - 1)$; $\mathbb V\mu = \beta/\upsilon(\alpha - 1)$ | E1–E3; $\alpha > 1$ |
| Blind direction | $\beta = c\alpha\upsilon/(1 + \upsilon)$: same density, share $1/(1 + \upsilon)$; correlation of pairs $1/(1 + \upsilon)$ | E1–E3 |
| Training | $I = \log\upsilon + \upsilon + \log\beta$ conserved; $1/\upsilon$ grows as $\lambda\bar rt$ | F1, F2 |
| Optimum | $\upsilon \to 0$; $\alpha_\star(\lambda\bar r)$; no $N$ | F1, normal noise |
| No faithful loss | $\mathbb E\mathcal L$ depends on $P$ only through $\bar p$ | one observation per draw |
| Distance | $(1 - \kappa)^L \le$ expansion $\le (1 + \kappa)^L$; variance bound (c) | D1, D2 |

- Evidential deep learning: Sensoy, Kaplan & Kandemir (arXiv:1806.01768); Amini, Schwarting, Soleimany & Rus (arXiv:1910.02600). Prior networks: Malinin & Gales (arXiv:1802.10501).
- The critique: Bengs, Hüllermeier & Waegeman (arXiv:2203.06102 and arXiv:2301.12736); Meinert, Gawlikowski & Lavin (arXiv:2205.10060); Jürgens et al. (arXiv:2402.09056); Shen et al. (arXiv:2402.06160).
- Distance-aware models: van Amersfoort et al., DUQ (arXiv:2003.02037) and DUE (arXiv:2102.11409); Liu et al., SNGP (arXiv:2006.10108). Calibration of this family under shift, with a critical result: Postels et al. (arXiv:2107.00649). Random features: Rahimi & Recht, *Random features for large-scale kernel machines* (NeurIPS 2007).
- DEUP: Lahlou et al. (arXiv:2102.08501). Epistemic neural networks: Osband et al. (arXiv:2107.08924).
- Normal-inverse-gamma model and its Student-t predictive: Gelman et al., *Bayesian Data Analysis*, chapter 3; Murphy, *Probabilistic Machine Learning: An Introduction*, chapter on Bayesian statistics.
- Numbers of this week: `tests/test_solutions.py` and `tests/test_lab.py` in this folder. The lab uses minimal implementations written for this course, not the authors' code.
