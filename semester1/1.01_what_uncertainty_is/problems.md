# Problems — Week 1.1

Closed-book, into `attempt.md`. Commit the attempt, then `make reveal WEEK=1.1`. Suggested time 2.5 h; spend up to twice that before looking anything up. Hints in three levels are in `hints.md`; use the lowest level that unblocks you and note which you used.

The first three problems fade: the first is partly worked, the second gives the goal and a hint, the third is bare. From Week 1.2 on, a final section adds unlabelled problems from earlier weeks.

---

## P1. Product of two correlated quantities (completion)

Let $y = x_1 x_2$ with standard uncertainties $u_1, u_2$ and correlation coefficient $r$.

The sensitivity coefficients are $c_1 = x_2$ and $c_2 = x_1$. The law of propagation gives

$$u_c^2(y) = x_2^2 u_1^2 + x_1^2 u_2^2 + \;\underline{\qquad\qquad}$$

(a) Fill in the missing term.
(b) Divide by $y^2$ and write the result in terms of the relative uncertainties $u_1/x_1$ and $u_2/x_2$.
(c) For equal relative uncertainties $w$, give $u_c(y)/y$ for $r = -1, 0, +1$. One of the three is zero to first order. Say in one sentence what that means physically, and whether $y$ is then known exactly.

## P2. A common factor in a ratio (goal and hint)

Two radiances are obtained as $x_1 = g\,a$ and $x_2 = g\,b$, where $g$ is a calibration factor with relative standard uncertainty $u_g = 2\,\%$ and $a$, $b$ are independent signals with relative standard uncertainties $u_a = u_b = 0.1\,\%$. All three are mutually independent.

(a) Find the relative standard uncertainties of $x_1$ and $x_2$ and their correlation coefficient $r(x_1, x_2)$, to first order.
(b) Show that the relative uncertainty of $y = x_1/x_2$ does not contain $u_g$, and give its value.
(c) An analyst receives only "$x_1$ and $x_2$, each with 2.0 %" and assumes independence. What do they report for $y$, and by what factor are they wrong?

*Hint.* Work with relative deviations: write $x_1 = \bar g \bar a (1 + \epsilon_g)(1 + \epsilon_a)$ and keep first-order terms.

## P3. Beyond first order (bare)

For $y = 1/x$ with $X$ normally distributed, mean $x$ and standard uncertainty $u$:

(a) Derive the second-order bias of $y$ and the second-order correction to its variance.
(b) At what relative uncertainty $u/x$ does the bias reach 10 % of the first-order $u_c(y)$?
(c) Strictly, $\mathbb{E}[1/X]$ does not exist for a normal $X$. Explain why, and why the second-order formulas are still useful when $u/x$ is small.

## P4. The structure of the FLD retrieval

$$F = \frac{E_\text{out} L_\text{in} - E_\text{in} L_\text{out}}{E_\text{out} - E_\text{in}}$$

(a) Derive the four sensitivity coefficients.
(b) Without inserting numbers, prove that $c_{L_\text{in}} L_\text{in} + c_{L_\text{out}} L_\text{out} = F$ and $c_{E_\text{in}} E_\text{in} + c_{E_\text{out}} E_\text{out} = 0$.
(c) Deduce $u_c(F)$ when both radiances have the same relative uncertainty $w_L$ with $r = 1$, both irradiances the same relative uncertainty $w_E$ with $r = 1$, and radiances are uncorrelated with irradiances.
(d) The radiances are fully correlated but have relative uncertainties $w$ and $w(1 + \eta)$. Express $u_c(F)$ in terms of $w$, $\eta$ and $c_{L_\text{out}} L_\text{out}$, and evaluate it for the case-study numbers with $w = 0.5\,\%$, $\eta = 0.2$, irradiances exact.
(e) In one or two sentences: what does (d) say about the design of a two-camera calibration?

## P5. A first budget for a radiometric coefficient

A camera views a calibration target. For one pixel, 20 frames give a mean of 45 000 DN with a sample standard deviation of 180 DN. The dark level is 100 DN with standard uncertainty 1 DN. The analogue-to-digital converter rounds to integers. A spectrometer measures the target radiance as 150.0 mW m⁻² nm⁻¹ sr⁻¹; its certificate states ±4 % with coverage factor $k = 2$. The coefficient is $c = L_\text{ref}/(\overline{\mathrm{DN}} - \mathrm{dark})$.

(a) List the uncertainty components. For each, give its standard uncertainty, say whether you evaluated it by Type A or Type B, and whether the underlying effect is the same for a second camera calibrated against the same spectrometer reading.
(b) Compute the relative combined standard uncertainty of $c$.
(c) How many frames would be needed to halve it?
(d) The second camera's coefficient has the same budget. Estimate the correlation coefficient between the two coefficients.

## P6. Exchangeable, not independent

An urn holds one red and one black ball. Draw a ball, return it together with one more of the same colour, and repeat.

(a) Compute $P(\text{red}, \text{black})$ and $P(\text{black}, \text{red})$ for the first two draws.
(b) Show that the first two draws are not independent.
(c) Show that the probability of any particular sequence with $s$ reds in $n$ draws is $\dfrac{s!\,(n-s)!}{(n+1)!}$, so the sequence is exchangeable.
(d) Identify the mixing distribution $\mu$ of de Finetti's theorem for this urn. (Use $\int_0^1 \theta^s (1-\theta)^{n-s}\,d\theta = \frac{s!\,(n-s)!}{(n+1)!}$.)

## P7. Splitting a variance

A coin has unknown bias $\theta$ with prior $\theta \sim \mathrm{Beta}(a, b)$. Let $Y \in \{0, 1\}$ be the next flip.

(a) Using the law of total variance, write $\mathbb{V}[Y]$ as an aleatoric plus an epistemic term and evaluate both for $a = b = 1$. Check that they sum to the variance of a Bernoulli$(\tfrac12)$ variable.
(b) After $n$ flips with $s$ heads the posterior is $\mathrm{Beta}(a + s, b + n - s)$. What happens to each term as $n \to \infty$ if the true bias is $\theta_0$?
(c) A colleague says: "The 50 % I assign to heads on the first flip is purely aleatoric; it is a fair-coin probability." Use (a) to say what is wrong with this.

## P8. Coverage factors

(a) A quantity is known only to lie within $\pm a$ of its estimate (rectangular distribution). Which coverage factor $k$ gives a 95 % interval?
(b) The same for a triangular distribution on $\pm a$ (standard uncertainty $a/\sqrt 6$).
(c) An output is reported as $y \pm 2u$ "at 95 %". For which of the two distributions above is this claim conservative, and for which is it optimistic?
