# Solutions — Week 5.3

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 5.** At O2, when $p(z_t \mid m_i, z_{1:t-1})$ is replaced by $p(z_t \mid m_i)$. Given the whole map the earlier readings are irrelevant to the next one. Given only cell $i$ they are not: they carry information about the *other* cells, and the other cells determine what the next reading will be. $p(z_t \mid m_i, z_{1:t-1}) = \sum_{\mathbf m_{-i}}p(z_t \mid \mathbf m)\,p(\mathbf m_{-i} \mid m_i, z_{1:t-1})$, and the second factor changes with every reading. The grid uses the prior in its place, each time anew. For a single reading there is no history and the step is exact.

**Section 7.** "It drops terms, so it is conservative" is right for a sum: by (c) the variance added over the training pixels is never too small. That is where the number is needed least, since those views were seen. "It ignores covariances, so it is overconfident" is right for each single parameter, by (b). For a new view neither argument holds in general. By (a) the ratio can lie on either side of 1, and which side depends on the direction $J_\ast$: along combinations that the training views fixed the diagonal is too wide, along combinations that they left open it is too narrow. Without $H$ one cannot tell which case a given pixel is.

---

## P1

(a) Occupied: $\ln(0.8/0.1) = 2.08$. Free: $\ln(0.2/0.9) = -1.50$.

(b) $\ell_0 = \ln(0.2/0.8) = -1.39$; $\ell_6 = -1.39 + 4 \times 2.08 - 2 \times 1.50 = 3.92$; probability 0.981.

(c) He adds $\operatorname{logit}0.667 = 0.69$ where $0.69 + 1.39 = 2.08$ is right. After one reading he has $-0.69$, probability 0.333, although the network itself says 0.667 for exactly this case. The prior has been counted twice. The general check: one reading, starting from the prior, must return the network's own output.

## P2

(a) The maps $(0,1), (1,0), (1,1)$ are compatible with "yes", with equal prior probability: $1/3$ each, and each cell is occupied with probability $2/3$. Every "yes" has probability 1 under all three, so further ones multiply the posterior by a constant.

(b) The inverse model is $2/3$, hence an increment of $\operatorname{logit}\frac23 - 0 = \ln2$. After $n$ readings the odds are $2^n$ and the probability $2^n/(1 + 2^n)$; for $n = 5$, $32/33 = 0.970$.

(c) Given $m_1 = 0$, "yes" means $m_2 = 1$. Without history the probability is $1/2$; after one "yes" it is 1. O2 demands that they be equal. Given the whole map the readings are constants, hence independent: conditioning on more removed the dependence, conditioning on one cell did not.

(d) It gets $(1/3)^2 = 1/9$. Right is 0: the reading has excluded the map $(0, 0)$. The two cells are independent in the prior and dependent in the posterior, because both explain the same reading.

## P3

(a) $h_1 = 0.5 + 0.5p$, $h_0 = 0.5p$. Occupied: $0.7 \times 0.85^6 + 0.3 \times 0.35^6 = 0.2646$. Free: $0.3 \times 0.65^6 + 0.7 \times 0.15^6 = 0.0226$. Ratio 11.7, probability 0.921.

(b) The frequency tends to $h_b$: 0.94 or 0.14 over an occupied cell, 0.86 or 0.06 over a free one. The four values differ, so under this model a long enough pass identifies the cell with certainty. The claim holds only for $c = 1$. For $c < 1$ the model promises that the fresh draws carry information for ever, and that promise is an assumption about the sensor, to be checked on cells whose state is known. A more cautious model would let $b$ and $c$ be unknown.

## P4

(a) In the order $(o, b)$: $J = (0.5, 0.6)$; $H = \begin{pmatrix}281.8 & 333.3\\ 333.3 & 404\end{pmatrix}$. Full: $\lVert J\rVert^2/(4 + \lVert J\rVert^2/\sigma^2) = 0.61/681.8$, standard deviation 0.0299. Diagonal: $0.25/281.8 + 0.36/404 = 0.00178$, standard deviation 0.0422.

(b) $J_\ast = (b - 1, o) = (-0.5, 0.6)$. $J \cdot J_\ast = 0.11$: the part along $J$ has squared length $0.0121/0.61 = 0.0198$, the orthogonal part $0.61 - 0.0198 = 0.590$. Full: $0.0198/681.8 + 0.590/4 = 0.148$, standard deviation 0.384. Diagonal: 0.0422, too small by a factor of 9.1.

(c) Full: $\tfrac12\ln(1 + 0.000895/0.0009) = 0.35$ nats for the same side and $\tfrac12\ln(1 + 0.1476/0.0009) = 2.55$ nats for the view from behind. Diagonal: 0.99 for both, because the entries of $J_\ast$ and of $J$ have the same squares. The full matrix prefers the view from behind; the diagonal criterion is indifferent between a repetition and the one view that separates opacity from brightness. This example was chosen to be extreme. How much is lost in a real scene is an empirical question.

## P5

(a) Removal order: the pixels with $u = 4, 3, 2$, whose errors are 3, 1, 4. Remaining means: 2.5, $7/3$, 3, 2; divided by 2.5: 1, 0.933, 1.2, 0.8. Oracle: 1, 0.8, 0.6, 0.4. AUSE $= (0 + 0.133 + 0.6 + 0.4)/4 = 0.283$.

(b) Nothing in (a): the order is the same. Coverage: before, the intervals have half-widths 3.92, 7.84, 1.96, 5.88 against errors 4, 3, 2, 1, so two of four are covered; after, none.

(c) The oracle keeps the smallest errors, $|e| < t$, a fraction $q = 2\Phi(t) - 1$. Their mean is $\frac1q\int_0^t 2x\,\varphi(x)\,dx = \frac1q\sqrt{2/\pi}\,(1 - e^{-t^2/2})$. Divide by $\mathbb E|e| = \sqrt{2/\pi}$.

## P6

(a) The expected log-likelihood is maximised by the mean and the variance of the mixture: $0.3 \times 28 + 0.7 \times 30 = 29.4$ m and $2\sqrt{0.21} = 0.92$ m.

(b) The median, 30 m.

(c) The mean marks a cell 0.6 m above the ground as occupied, where there is nothing, and, if the cells in front of a hit are marked free, it also marks the crown top as free. The median misses the crown top in every pixel of this kind: no false obstacle, but a missing one in 30 % of them. An inverse model that takes the whole distribution raises the cells at 28 m and at 30 m and leaves those between alone.

---

## C1

$\sigma^2(1 + 5 \times 0.64)/6 = \sigma^2 \times 0.70$: worth 1.43 independent readings (Week 1.1). The table gives 1.63 for six identical labels. Both numbers say "about one and a half"; they differ because the average is judged by its variance and the table by the evidence of one particular pattern, under the full mixture likelihood.

## C2

Mean 0.62, standard deviation between scenes 0.086. For a new scene: $0.62 \pm 3.18 \times 0.086 \times \sqrt{1 + 1/4}$, that is 0.31 to 0.93. For the *mean* coverage over such scenes: $\pm 0.14$. The pixels of a scene share its fit, so their errors are dependent; more pixels describe the same four scenes more finely. The interval assumes roughly normal scene-to-scene variation, which four values cannot confirm.

## C3

Calibration, at least near the threshold. The rule compares a number in metres with 0.3 m, and AUSE does not change when all standard deviations are halved, while the set of discarded pixels does. Test it on pixels with a reference depth: bin by predicted $u(Z)$, compare the root mean square error with the mean $u(Z)$ in the bins around 0.3 m (spread against skill, Week 2.8), and count independent units, which are flights or scenes.
