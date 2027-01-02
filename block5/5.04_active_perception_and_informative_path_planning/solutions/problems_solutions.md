# Solutions — Week 5.4

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** Not of the planner: it does what the objective asks. Under the model, with its kernel and noise taken as known, a high reading is one of the values the prior allowed, and it says nothing about how uncertain the neighbouring plots are. So for the objective "small variance everywhere" the hot spot is not news. If hot spots matter more than other places, the *objective* is wrong: use one that contains the mean, such as the labelling error. If the reading is implausible under the model, for example a leave-one-out residual of five standard deviations, the *model* is in doubt: length-scale, amplitude or stationarity have to be learned, and then the variance does depend on the readings. The stated variance cannot raise this alarm itself.

**Section 5.** Result 3 compares greedy with the best set, for looks of equal cost, and promises 63 %. It never said that greedy beats a given alternative, and a path does not meet its conditions: costs differ and depend on the order. The lawnmower is the best of 33 whole flights; greedy chose leg by leg and paid for detours and turns as they came. The cheapest insurance is to put the tuned pattern on the list: compute the expected error of the complete pattern and of the complete greedy plan before take-off, and fly the better one. The minimum of the two is never worse than the pattern in expectation under the model. For an adaptive planner the same comparison needs a simulation over fields drawn from the prior, because its expected error is not available in closed form.

---

## P1

(a) $1 - 0.8^2/(1 + 0.25) = 0.488$.

(b) $0.8/1.25 \times y = 0.64\,y$. The variance is known before take-off, the mean is not.

(c) The added term is $\tfrac1{0.52}I = 1.923\,I$. Inverting gives a variance of 0.274 for each plot. In eigenvectors: the prior variances 1.8 and 0.2 of $(f_1 \pm f_2)/\sqrt2$ become $1/(1/1.8 + 1.923) = 0.403$ and $1/(1/0.2 + 1.923) = 0.144$, and their mean is 0.274.

(d) The image from 10 m leaves $0.200 + 0.488 = 0.688$, the image from 20 m $0.548$. The higher image is better for this pair, although its total precision is lower ($2/0.52 = 3.8$ against 4): spreading beats concentrating. No reading can change this, because the objective is a function of the covariance, the noise of both altitudes is known, and the kernel is taken as known.

## P2

(a) With $O = \{o_1, \dots, o_k\}$:
$g(O) \le g(A_i \cup O)$ (monotone)
$= g(A_i) + \sum_r[g(A_i \cup \{o_1..o_r\}) - g(A_i \cup \{o_1..o_{r-1}\})]$ (telescoping sum)
$\le g(A_i) + \sum_r[g(A_i \cup o_r) - g(A_i)]$ (submodular)
$\le g(A_i) + k[g(A_{i+1}) - g(A_i)]$ (greedy took the largest increment among all candidates, which include every $o_r$).
So the gap $\delta_i = g(O) - g(A_i)$ satisfies $\delta_{i+1} \le (1 - 1/k)\delta_i$; with $\delta_0 = g(O)$ (normalised) $\delta_l \le (1 - 1/k)^lg(O)$.

(b) $0.8^l \le 0.1$ gives $l \ge \ln 0.1/\ln 0.8 = 10.3$: eleven picks, which guarantee 91.4 %. Ten guarantee 89.3 %. In words: about twice the number of looks, with no search, secures 90 % of what the best five would give.

(c) The last one. With a budget, some $o_r$ may no longer be affordable after $A_i$, so greedy did not compare it; and if it is affordable but cheaper than the element taken, comparing increments is not the relevant comparison.

## P3

(a) The prior density is proportional to $\lambda^{\alpha-1}e^{-\beta\lambda}$ and the likelihood of $n$ counts with sum $s$ to $\lambda^se^{-n\lambda}$: the posterior is $\mathrm{Gamma}(\alpha + s, \beta + n)$ with variance $(\alpha + s)/(\beta + n)^2 = (1 + s)/(1 + n)^2$. It contains $s$. Violated: D2, since the noise variance of a count is $\lambda$, the unknown itself. (D1 fails too; the prior is not normal.)

(b) One more count $y$ has the mean $\alpha'/\beta'$, so the expected variance afterwards is $(\alpha' + \alpha'/\beta')/(\beta' + 1)^2 = \alpha'/[\beta'(\beta' + 1)]$. The reduction is
$$\frac{\alpha'}{\beta'^2} - \frac{\alpha'}{\beta'(\beta' + 1)} = \frac{\alpha'}{\beta'^2(\beta' + 1)} .$$

(c) After one look each, $\beta' = 2$ and $\alpha'_i = 1 + y_i$ with $\mathbb Ey_i = 1$. The expected loss is $2 \times 2/4 = 1$. The third look reduces it by $(1 + y_i)/12$.
*Fixed:* $(1 + 1)/12 = 1/6$, loss $0.833$. (All three looks at one plot would leave $\tfrac14 + 1 = 1.25$.)
*Adaptive:* go to the larger count. $P(y = k) = \int\lambda^ke^{-\lambda}/k!\;e^{-\lambda}d\lambda = 2^{-(k+1)}$, so $P(y \le k) = 1 - 2^{-(k+1)}$ and $\mathbb E\max = \sum_{k \ge 0}\big[1 - (1 - 2^{-(k+1)})^2\big] = \sum_{k\ge0}\big[2 \cdot 2^{-(k+1)} - 4^{-(k+1)}\big] = 2 - \tfrac13 = \tfrac53$. The reduction is $(1 + \tfrac53)/12 = \tfrac29$ and the loss $0.778$. The data pay for themselves even with a variance objective, because a bright plot is a noisy plot.

## P4

(a) $f$ and the new mean $m'$ are jointly normal with mean at the threshold and correlation $\rho$: $f/\sqrt v = U$ and $m'/\sqrt{\rho^2v} = \rho U + \sqrt{1 - \rho^2}V$. The direction of $(U, V)$ is uniform. $U$ changes sign on the line perpendicular to $(1, 0)$, the other on the line perpendicular to $(\rho, \sqrt{1 - \rho^2})$; the angle between the two is $\arccos\rho$. The signs differ in two opposite sectors of this angle, with probability $2\arccos\rho/2\pi$.

(b) $\rho^2 = 1 - v' = 1/(1 + \sigma^2)$. An angle with cosine $1/\sqrt{1 + \sigma^2}$ has the tangent $\sigma$.

(c) Errors 0.097, 0.199 and 0.352; gains per plot 0.403, 0.301 and 0.148; per image, times 1, 4 and 16: 0.40, 1.20 and 2.36. The first image should be taken from 40 m. This is the gain of a *first* image on plots at the threshold. For repeated images, and for plots far from it, the order changes.

## P5

(a) *Largest gain first.* One look with gain 1.01 and cost $T$; $2n$ looks with gain 1 and cost $T/2n$ each. Greedy ends with $1.01/2n < 1/n$ of the best. *Gain per cost first.* A look with gain $1/n$ and cost $T/2n$, rate $2/T$; a look with gain 1 and cost $T$, rate $1/T$. Greedy takes the first, the second no longer fits: $1/n$.

(b) Greedy by rate takes the looks in the order of falling rate. When the first look does not fit, less than $\epsilon T$ of the budget is left, so at least $(1 - \epsilon)T$ has been spent at the best rates available. No choice can earn more than the value of filling the whole budget $T$ at these rates and the next one. For independent gains the loss is at most a fraction $\epsilon$. The failure needs a large item that can be blocked.

(c) Any two of: the distance to a look depends on where the vehicle is; turns and climbs depend on the previous leg; looks along a leg are free; the order matters, so the cost of a set is that of a route.

## P6

(a) A plot has a fixed size, its image shrinks as $1/z$ in each direction, so it receives $N_0/u^2$ pixels, $u = z/z_0$. Independent pixel noise averages to $\sigma^2 = c^2u^2$. The image covers $u^2$ plots, so the total precision is $u^2/(c^2u^2) = 1/c^2$.

(b) $u^2/(0.09u^2 + 0.01u^4) = 1/(0.09 + 0.01u^2)$. Its limit for small $u$ is 11.1. Half of it at $0.01u^2 = 0.09$, $u = 3$: 30 m.

(c) Repeated images of the same plots at several altitudes within minutes, including a reference target. The scatter between repeats at one altitude gives the independent part, the difference between altitudes the systematic part, which is not in $\sigma(z)$ and which repetition does not reduce. Randomise the order of altitudes, so that drift with time is not mistaken for altitude.

---

## C1

$(1.960 + 0.842)^2\,(2.21/0.62)^2 = 7.85 \times 12.7 = 100$ fields. With six fields the standard error is $2.21/\sqrt6 = 0.90$ points, and a normal mean has the wrong sign with probability $\Phi(-0.62/0.90) = 0.25$. Six fields can neither establish nor refute the advantage. Week 4.13: state the detectable difference, and call the fields, not the plots, the sample.

## C2

$\sqrt{0.72^2/10 + 0.20^2} = 0.30$. The planner believes $0.72/\sqrt{10} = 0.23$. For many images the truth tends to 0.20 and the belief to zero. The planner goes on paying for looks that no longer help, and its stated error is too small (Week 1.5). Put the offset into the state, or measure it on a reference.

## C3

*The mean of the readings* is biased for the field. The flight prefers plots whose index is near the threshold, which lies 0.8 standard deviations above the prior mean. In the lab the plots as they were read have a mean index 0.31 above that of the field ($\pm 0.02$ over 60 fields). Cover the field with looks chosen without regard to the readings, or weight by known inclusion probabilities, which a deterministic planner does not have (Week 2.12).
*The residuals at the visited plots* describe the visited plots, where the map is best. They say little about the others (Week 3.13, section 8).
*The posterior mean* of the field average is not affected by the choice of looks, as the derivation of Result 1 shows: the factors $\pi$ cancel. It needs the right model. That is the price: the average over readings needs a random sample, the posterior needs a correct kernel, mean and noise.
