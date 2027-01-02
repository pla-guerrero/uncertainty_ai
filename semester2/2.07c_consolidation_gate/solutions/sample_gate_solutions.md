# Written gate — sample paper, solutions

Numbers are recomputed by `tests/test_solutions.py`.

**1.** (a) The levels are centred, so $\alpha'$ and $\beta$ separate. Data precision of $\beta$: $\sum(L_i - 110)^2/48^2 = 7200/2304 = 3.125$ (standard deviation 0.566). Prior precision: $1/0.16 = 6.25$. Posterior precision 9.375, standard deviation 0.327. Mean $(6.25 \times 310 + 3.125 \times 311.5)/9.375 = 310.5$: the prior has weight 2/3. 
(b) Noise of the new reading $48^2 = 2304$; level $\alpha'$: $48^2/3 = 768$; slope: $90^2/9.375 = 864$. Sum 3936, standard deviation 62.7 DN. 
(c) Still 0.327: with known noise the posterior variance does not contain the data. Under the model the least-squares slope has mean 310 and variance $0.16 + 0.32 = 0.48$, so 313.0 lies $3.0/0.693 = 4.3$ standard deviations out. Prior and data contradict each other. The posterior, $311.0 \pm 0.33$, is a compromise that neither supports; the session, the stated noise or the prior has to be examined before it is used.

**2.** (a) $p = P(F < 1.2) = \Phi(-0.4) = 0.345$. Irrigating costs $1 - p = 0.655$ in expectation, not irrigating $4p = 1.378$. Irrigate, although the plot is more probably healthy. The action changes at $4p = 1 - p$, $p = 0.2$. 
(b) With perfect information the loss is zero, so $\mathrm{EVPI} = 0.655$. A flight at 0.7 costs more than perfect information is worth: no. At 0.3 the question is open. The EVPI is only an upper bound, and the value of the real flight, with its noise, has to be computed. 
(c) This is the pinball loss with $\tau/(1 - \tau) = 1/3$, so $\tau = 0.25$: the lower quartile, $1.4 - 0.674 \times 0.5 = 1.06$.

**3.** (a) $\sqrt{(1 - P)/(PN)} = \sqrt{0.998/40} = 0.158$. For 5 %: $N = 0.998/(0.002 \times 0.05^2) = 199\,600$, about $2 \times 10^5$. 
(b) $N_\text{eff} = 6000/30 = 200$; standard error $0.60/\sqrt{200} = 0.042$. For 0.01: $N_\text{eff} = 60^2 = 3600$, or 108 000 draws. 
(c) For $x \ne x'$ the flow from $x$ to $x'$ is $\pi(x)\,q(x' \mid x)\min\Big(1, \dfrac{\pi(x')q(x \mid x')}{\pi(x)q(x' \mid x)}\Big) = \min\big(\pi(x)q(x' \mid x),\ \pi(x')q(x \mid x')\big)$. This is unchanged when $x$ and $x'$ are exchanged, so it equals the flow from $x'$ to $x$. 
(d) A part of the posterior that no chain has visited, for example a second mode or the neck of a funnel. Chains that miss the same region agree with one another.

**4.** (a) Independent $0.45/30 = 0.0150$; structured $0.20\sqrt{0.090} = 0.0600$; common 0.0400. Combined 0.0737. A pixel has $\sqrt{0.45^2 + 0.20^2 + 0.04^2} = 0.494$; divided by 30: 0.0165, too small by a factor of 4.5. 
(b) Larger plot: $0.0075$, $0.0316$, $0.0400$, combined 0.0515. Halved common part: $0.0150$, $0.0600$, $0.0200$, combined 0.0650. The larger plot helps more, because at $30 \times 30$ the structured part is the largest. The limit is the common part, 0.040; there only the calibration helps. 
(c) The common part cancels, and the two structured means are independent: $\sqrt2\,\sqrt{0.0150^2 + 0.0600^2} = 0.0875$. 
(d) The variogram is built from differences of pixels of one mosaic, and a part that is the same in both pixels drops out of every difference.

**5.** (a) The three terms have mean zero and are orthogonal: $V_1 = 0.0576$, $V_2 = 0.0100$, $V_{23} = 0.0256$, $V = 0.0932$. $S = (0.618, 0.107, 0)$ and $T = (0.618, 0.382, 0.275)$. 
(b) He reports $\sqrt{0.0676} = 0.260$; the true value is $\sqrt{0.0932} = 0.305$. He drops 27 % of the variance, which is $T_3$. 
(c) Measuring $Z_3$: the expected reduction is $V S_3 = 0$. Given $Z_3$ the variance is $0.0576 + (0.10 + 0.16\,Z_3)^2$, whose mean over $Z_3$ is again 0.0932. The measurement tells which plots are the uncertain ones (standard deviation 0.354 at $Z_3 = 1$, 0.247 at $Z_3 = -1$); it does not make the average plot more certain. Halving the calibration term removes $0.75 \times 0.0576 = 0.0432$, or 46 %, and leaves a standard deviation of 0.224.

**6.** (a) Assume that $\mathbf f$ is linear between $(\mathbf x_a, \hat{\mathbf b})$ and $(\mathbf x, \mathbf b)$, with Jacobians $K$ and $K_b$. Then $\mathbf y - \mathbf f(\mathbf x_a, \hat{\mathbf b}) = K(\mathbf x - \mathbf x_a) + K_b(\mathbf b - \hat{\mathbf b}) + \boldsymbol\epsilon$. Insert into the retrieval and subtract $\mathbf x$; with $A = GK$, 
$$\hat{\mathbf x} - \mathbf x = (A - I)(\mathbf x - \mathbf x_a) + G\boldsymbol\epsilon + GK_b(\mathbf b - \hat{\mathbf b}) .$$
The terms are the smoothing, the measurement and the model-parameter error. $\qquad\blacksquare$ 
(b) $A = 0.64/(0.64 + 0.16) = 0.80$. Posterior variance $0.80 \times 0.16 = 0.128$, standard deviation 0.358. Smoothing error $(0.80 - 1)(1.8 - 1.2) = -0.12$. Measurement error $0.80 \times 0.40 = 0.32$. 
(c) $\partial F/\partial d = (F - L_\text{out})/(1 - d) = -222.8$ for this scene, and $u(d) = 0.003 \times 0.45 = 0.00135$: 0.301 in the FLD value. The retrieval multiplies it by $A$: 0.241 for one pixel-frame. For sixteen, the noise is 0.10, $A = 0.64/0.65 = 0.985$, and the contribution is 0.296: averaging weakens the prior and lets more of the error through. The misfit reveals nothing. Two radiances and two unknowns fit exactly for any band depth near the true one; a wrong depth is absorbed by $F$ and $r$. 
(d) Sixteen frames: posterior standard deviation 0.099, band depth 0.296, total 0.312. With 64 frames: 0.050 and 0.300, total 0.304. With the reference and sixteen frames: 0.099 and 0.099, total 0.140. The reference. One condition is enough: for example, that it is free of fluorescence, that it is seen by the same pixels through the same path and illumination, or that the absorption between canopy and sensor is accounted for, because the reference cannot give the transmittance of the fluorescence.
