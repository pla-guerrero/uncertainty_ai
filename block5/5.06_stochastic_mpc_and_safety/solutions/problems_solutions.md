# Solutions — Week 5.6

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 2.** Without the cross term the weights are those of a prior centred on the current plan, $p = \mathcal N(\hat U, \Sigma)$. Each update then minimises cost plus a penalty for *leaving the last plan*, not for using control. Repeated updates move on towards the minimum of $S$ alone, with no price on effort. In the one-dimensional test of the lab ($\lambda = 1$) one update from $\hat U = 1.5$ gives 1.75, where the correct answer is 1.00 from any start. That is the way to notice it: the result of an update with many samples must not depend on the plan around which one samples. In flight it shows as larger commands, which is easily taken for a tuning matter.

**Section 5.** From the mean. Without the residual the filter plans for no wind, and the average push of about 0.5 m/s² towards the mast (lab, near steps) is an error of the same sign at every step. Removing most of this bias lowers the entries from 41 % to 2 % of flights. The standard deviation does not reduce an error; it states how large the remaining one may be, so that a margin can be paid for it. Bias hurts more than scatter here because it persists: the clearance lost under a persistent error is $\epsilon/(k_1k_2)$, while errors that change sign partly cancel.

---

## P1

(a) $\hat U\Sigma^{-1}\lambda = 0.5$; $c = (3.5,\ 2,\ 3.0)$.

(b) $e^{-1.5} = 0.223$ and $e^{-1} = 0.368$: $(0.223, 1, 0.368)$, sum 1.591; normalised $(0.140, 0.629, 0.231)$.

(c) $0.5 - 0.140 + 0.231 = 0.591$. Effective sample size $1/(0.140^2 + 0.629^2 + 0.231^2) = 2.14$ of 3.

(d) Adding 7 changes nothing: the common factor cancels. With $10S$ the corrected costs are $(39.5, 20, 25.5)$, the second sample carries 99.6 % of the weight, the plan is 0.504 and the effective sample size 1.01. Scaling the cost is the same as lowering the temperature, except for the cross term.

## P2

(a) From $q^\ast = e^{-S/\lambda}p/\mathbb E_p[e^{-S/\lambda}]$: $S = -\lambda\log(q^\ast/p) + \mathcal F$ with $\mathcal F = -\lambda\log\mathbb E_p[e^{-S/\lambda}]$. Then

$$\mathbb E_q[S] + \lambda\,\mathrm{KL}(q\|p) = \mathcal F + \lambda\,\mathbb E_q\Big[\log\frac qp - \log\frac{q^\ast}p\Big] = \mathcal F + \lambda\,\mathrm{KL}(q\|q^\ast) \ge \mathcal F,$$

with equality only for $q = q^\ast$.

(b) $\mathrm{KL}(q^\ast\|q_U) = \text{const} + \tfrac12\mathbb E_{q^\ast}[(V - U)^\top\Sigma^{-1}(V - U)]$ has gradient $-\Sigma^{-1}(\mathbb E_{q^\ast}V - U)$, so $U^\ast = \mathbb E_{q^\ast}[V]$. Samples $V_k = \hat U + \varepsilon_k$ come from $q_{\hat U}$; the weight is $q^\ast/q_{\hat U} \propto e^{-S/\lambda}\,p/q_{\hat U}$, and

$$\log\frac{p}{q_{\hat U}} = -\tfrac12\hat U^\top\Sigma^{-1}\hat U - \hat U^\top\Sigma^{-1}\varepsilon_k .$$

The first term is common to all samples. Hence $w_k \propto \exp\big(-[S(V_k) + \lambda\hat U^\top\Sigma^{-1}\varepsilon_k]/\lambda\big)$ and, since $\sum w_k = 1$, $U \leftarrow \sum_kw_kV_k = \hat U + \sum_kw_k\varepsilon_k$.

(c) $\lambda\,\mathrm{KL}(q_U\|p) = \tfrac\lambda2U^\top\Sigma^{-1}U$.

## P3

(a) For $s \ge 0$: $P(Y \ge t) \le P\big((Y + s)^2 \ge (t + s)^2\big) \le (\sigma^2 + s^2)/(t + s)^2$. The derivative in $s$ vanishes where $s(t + s) = \sigma^2 + s^2$, that is $s = \sigma^2/t$, and the value there is $\sigma^2/(\sigma^2 + t^2)$. This is $\le \delta$ if and only if $t^2 \ge \sigma^2(1 - \delta)/\delta$.

(b) The requirement is $\mathbf n^\top\mathbf u \ge 1.09 + 0.64 + 0.38\,\kappa$. Gaussian, $\kappa = 1.645$: 2.36 m/s². Distribution-free, $\kappa = \sqrt{19} = 4.359$: 3.39 m/s².

(c) The condition now fails when a standard normal variable exceeds $1.645 - 0.38/0.38 = 0.645$: 26 %. An error of one standard deviation in the mean multiplies the rate by five.

(d) $\delta = 0.05/20 = 0.0025$ per step: $\kappa = 2.81$. Boole's inequality holds for any dependence. (The distribution-free factor would be 20.0.)

## P4

(a) $\frac{d}{dt}(e^{\gamma t}h) = e^{\gamma t}(\dot h + \gamma h) \ge 0$, so $e^{\gamma t}h(t) \ge h(0) \ge 0$.

(b) Convex problem, linear constraint: the KKT conditions are necessary and sufficient. Stationarity $\mathbf u = \mathbf u_0 + \eta\mathbf a$, $\eta \ge 0$, and $\eta(\mathbf a^\top\mathbf u - c) = 0$. If $\mathbf a^\top\mathbf u_0 \ge c$, $\mathbf u = \mathbf u_0$; otherwise $\eta = (c - \mathbf a^\top\mathbf u_0)/\lVert\mathbf a\rVert^2$. Together $\mathbf u = \mathbf u_0 + \max(0, c - \mathbf a^\top\mathbf u_0)\,\mathbf a/\lVert\mathbf a\rVert^2$.

(c) $\mathbf n = (0, 1)$, $h = 0.3$, $\dot h = -0.8$, $\psi = -0.8 + 0.6 = -0.2$. $c = -2.25/1.3 + 3.2 - 1.2 = 0.269$. $\mathbf n^\top\mathbf u_0 = -1 < c$, so $\mathbf u = (0.5, 0.269)$: only the radial component is changed. $\psi < 0$: the state is outside the protected set although the vehicle is 0.3 m clear of the circle. The filter brings $\psi$ back towards zero; whether $h$ stays positive meanwhile is not guaranteed by the theorem.

## P5

(a) $x_{k+1} = (1 - \gamma T_s)x_k$. Non-negative for every $x_0 \ge 0$ if and only if $\gamma T_s \le 1$; divergent for $\gamma T_s > 2$.

(b) $\tilde\psi = \psi + \epsilon/k_2$ satisfies $\dot{\tilde\psi} \ge -k_2\tilde\psi$, so $\psi \ge -\epsilon/k_2$ if this holds at the start. Then $\tilde h = h + \epsilon/(k_1k_2)$ satisfies $\dot{\tilde h} \ge -k_1\tilde h$, so $h \ge -\epsilon/(k_1k_2)$ if this holds at the start. Equality: a constant error $-\epsilon$ and a vehicle at rest against the filter's bound, as in lab A3.

(c) By a factor of 4: $\epsilon/(k_1k_2)$ falls to a quarter. The vehicle may approach faster, the filter intervenes later and harder, the demand on thrust rises, and the sampling period has to shrink in proportion to $1/k$.

## P6

(a) 90 %: $k = \lceil 27.9\rceil = 28$, the third largest of the flight maxima; coverage $28/31 = 0.903$. 95 %: $k = \lceil 29.45\rceil = 30$, the largest. 99 %: $k = \lceil 30.69\rceil = 31 > 30$: not possible; the margin is infinite.

(b) That about 99 % of *steps* are within the margin, on average over flights, with an uncertainty set by 30 flights. Over 70 steps the chance that all are within it can be as low as $1 - 70 \times 0.01 = 0.30$ by Boole's inequality (0.49 if steps were independent).

(c) $1 - 0.05^{1/30} = 0.095$. For 1 %: $0.99^n \le 0.05$, $n = 299$. The bound rests on the 30 *new* flights. The calibration flights were made with another controller and cannot be added.

## C1

$k = \lceil 201 \times 0.9\rceil = 181$: Beta$(181, 20)$, mean 0.900, standard deviation 0.021. The unit is the flight, so 200 flights leave the coverage uncertain by two points, however many steps each has.

## C2

$0.5\sqrt{0.64 + 0.36/70} = 0.40$ m/s². For independent steps $0.5/\sqrt{70} = 0.060$. The shared part, standard deviation $0.5\sqrt{0.64} = 0.40$, is the wind of the flight.

## C3

No, in general. Weights on $y$ repair a covariate shift, in which the distribution of $\mathbf d$ given $y$ is the same in both data sets. Here $y$ was produced by controller A in reaction to the wind, which is not among the inputs: under A a large clearance meant a calm flight, under B it means that B moved outwards. The relation between $\mathbf d$ and $y$ itself has changed, a concept shift (Week 3.7) caused by a hidden common cause (Week 4.8). Remedies: measure the wind and make it an input; set $y$ at random in the training flights; or collect data with controller B.
