# Problems — Week 1.8

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=1.8`. Suggested time 2 h.

Default scene: $d = 0.40$, $F = 1.5$, $G = 101.86$, $rE_\text{out}/\pi = 152.79$. Teaching model: $\kappa_r = 0.80 \times 10^{-4}$ and $\kappa_F = 4.0 \times 10^{-4}$ per metre; at 30 m, $1 - t_r = 0.0024$ and $1 - t_F = 0.0119$; at 100 m, 0.0080 and 0.0379.

---

## Section A — this week

### P1. The path, ignored (completion)

(a) Complete: at the sensor $L_\text{in}^\text{s} = \dfrac{rE_\text{in}}{\pi}\,\underline{\quad} + F\,\underline{\quad}$.
(b) Complete: with the ground depth, $\hat F - F = -G\,\underline{\quad} - \dfrac{F\,\underline{\quad}}{1 - d}$.
(c) Evaluate both terms at 30 m and at 100 m.
(d) Which of the two terms is proportional to the canopy's brightness? What does that imply for a map of $F$ over a field with varying reflectance?

### P2. The path, corrected (goal and hint)

(a) Show that $L_\text{in}^\text{s} - d\,t_r\,L_\text{out} = F(t_F - d\,t_r)$.
(b) A reference on the ground, seen from flight height, gives the depth $d\,t_r$. Show that the retrieval with it returns $F(t_F - d\,t_r)/(1 - d\,t_r)$ and evaluate at 100 m.
(c) The height is known to $u(h) = 5$ m. Compute $u(F)$ for the fully corrected retrieval, and the height tolerance for 10 % of $F$.

*Hint.* Substitute $L_\text{out} = rE_\text{out}/\pi + F$ and use $dE_\text{out} = E_\text{in}$.

### P3. Saturated lines (bare)

(a) For $W(a) = \int_{-\infty}^{\infty}\big(1 - e^{-a/x^2}\big)\,dx$, show by a substitution that $W \propto \sqrt a$, without evaluating the integral.
(b) An absorption of 0.40 % is measured for fluorescence over 10 m. Predict the absorption over 500 m with a single exponential, and in the fully saturated limit. The model's value is 15.0 %. Comment.
(c) Why is the absorption of reflected sunlight nearly linear in the path up to 1 km?

### P4. The sun (bare)

The depth changes by $-0.54\,\%$ per degree of solar zenith angle; the sun rises by 0.15° per minute.

(a) For how long is one determination of the depth valid, for 10 % of $F$?
(b) Estimate the error of $F$ at the end of a 20-minute flight when the reference was seen only at the start.
(c) With the depth taken from the nearest look at the reference, how many looks does the flight need? And with linear interpolation between looks?
(d) A colleague proposes to compute the depth from the time of day with $-\ln d = a\,m^b$ fitted on another day. Name two things that must then be known, with the tolerance for each.

### P5. Shade (bare)

(a) Derive $\hat F - F = (1 - s)\,q(1 - q)\,\Delta\,\dfrac{rE_\text{out}}{\pi(1 - d)}$ for a pixel with sunlit fraction $s$ processed with the depth of a sunlit horizontal reference.
(b) Evaluate for $q = 0.15$, $\Delta = 0.035$ and $s = 0$, $0.5$. Which shaded fraction costs 10 % of $F$?
(c) For which diffuse share $q$ is the effect largest, and why is it zero at both ends?
(d) How would you measure $\Delta$ in the field?

### P6. How high to fly (bare)

The path correction is computed from a model whose absorption coefficients are uncertain by 10 % (relative), and the height is uncertain by 5 m.

(a) Compute both contributions to $u(F)$ at 30 m and at 100 m.
(b) Which dominates at each height? What does a ground reference seen from flight height change?

---

## Section C — cumulative (unlabelled)

### C1.

Classify each of these effects as independent, structured or common along three dimensions (between pixels of a frame, between frames of a flight, between flights): error of the assumed sun angle; terrain relief not in the height model; shaded fraction of a pixel.

### C2.

A reference ratio is measured eleven times, every two minutes, each with a relative standard uncertainty of 0.020 %. Compute the standard uncertainty of the fitted drift per minute.

### C3.

The straight-line fit of C2 has a reduced chi-square of 0.79 with 9 degrees of freedom. Is that evidence against the line? Give the probability of a value this small or smaller.
