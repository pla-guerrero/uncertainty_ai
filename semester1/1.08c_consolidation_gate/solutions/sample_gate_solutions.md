# Written gate — sample paper, solutions

Numbers are recomputed by `tests/test_solutions.py`.

**1.** (a) $c_{L_\text{in}} = E_\text{out}/(E_\text{out} - E_\text{in}) = 2$, $c_{L_\text{out}} = -1$. $A = 99.49$, $B = 97.49$, and $A - B = 2.0 = F$. 
(b) Independent: $\sqrt{A^2 + B^2} \times 0.004 = 139.3 \times 0.004 = 0.557$, or 28 % of $F$. Fully correlated: $(A - B) \times 0.004 = 0.008$, or 0.4 %. With $r = 0.98$: $\sqrt{A^2 + B^2 - 2 \times 0.98\,AB} \times 0.004 = 0.079$, or 4.0 %. 
(c) Which effects the two radiances share: it follows from the calibration and the instrument, and has to be derived from an effects table, not assumed.

**2.** (a) Under the claim, the number of covering intervals is binomial with $p = 0.95$. $\hat p = 0.92$, standard error $\sqrt{0.95 \times 0.05/400} = 0.0109$, $z = -2.75$, two-sided $p \approx 0.006$ (exact lower tail: 0.007). The claim is not tenable. 
(b) The miss rate is 8 % instead of 5 %: 1.6 times as many truths outside the interval as promised, which matters exactly where the interval is used to exclude something. 
(c) To the procedure: in repeated use, 95 % of the intervals it produces contain the true value. It is not a probability about one computed interval.

**3.** (a) $2000 \times P(Z > 3) = 2000 \times 0.00135 = 2.7$. 
(b) Bonferroni: $P(Z > z) = 0.05/2000 = 2.5 \times 10^{-5}$, so $z = 4.06$. 
(c) When many true anomalies are expected and a few false ones among the flagged are acceptable: screening for follow-up, not a claim about each pixel.

**4.** (a) $K = (4016 - 816)/(10\,000 - 2000) = 0.40$ DN per electron. $\sigma_r^2 = 816 - 0.40 \times 2000 = 16$ DN², so 4 DN, or 10 electrons. 
(b) Full well $60\,000/0.40 = 150\,000$ electrons: $\sqrt{150\,000} = 387$. With the non-uniformity: $1/\sqrt{1/150\,000 + 0.008^2} = 119$. 
(c) Everything that is the same in every frame: the response and offset patterns of each pixel (0.8 % here), and any error of calibration. Averaging frames reduces temporal noise only.

**5.** (a) $r = 1.5^2/(1.5^2 + 0.1^2) = 0.9956$. 
(b) $u_c = \sqrt{1.5^2 + 0.1^2/2} = 1.502\,\%$ and $u_d = \sqrt2 \times 0.10 = 0.141\,\%$. Gains: $F = 2.0$ and $(A + B)/2 = 98.49$. Parts: 0.030 and 0.139. $u(F) = 0.142$, or 7.1 %. 
(c) $0.2/98.49 = 0.203\,\%$. 
(d) Halving the common term changes 0.030 to 0.015 and the total from 0.142 to 0.140. Halving the band-specific term changes 0.139 to 0.070 and the total to 0.076. The characterisation.

**6.** (a) $\dfrac{\partial F}{\partial d} = \dfrac{-L_\text{out}(1 - d) + (L_\text{in} - dL_\text{out})}{(1 - d)^2} = \dfrac{F - L_\text{out}}{1 - d} = -191.0$. A 1 % error of $d$ is $\delta d = 0.005$: $\delta F = -0.955$, or 48 % of $F$. 
(b) $G = rE_\text{in}/(\pi(1 - d)) = 95.49$. $\hat F - F = -G(1 - t_r) - F(1 - t_F)/(1 - d) = -0.382 - 0.080 = -0.462$, or $-23\,\%$. 
(c) $F(t_F - d\,t_r)/(1 - d\,t_r) = 2.0 \times (0.980 - 0.498)/0.502 = 1.920$: $-4.0\,\%$. The reference removes the reflected-light term and cannot know $t_F$. 
(d) With the panel: $F\,d/(1 - d) = 2.0$. Without: $(A + B)/2 = 98.5$.
