# Diagnostic for the robotics capstone — answers

1. $1/(1 + 1/0.64) = 0.39$. The reading is not needed: with a normal model and known noise the variance depends on the look only.
2. $1 - 0.6^2/(1 + 0.5) = 0.76$.
3. Total precision: $1/0.25 = 4$ against $4/1.25 = 3.2$, so the low image. Variance removed: $1 - 0.25/1.25 = 0.80$ against $4 \times (1 - 1.25/2.25) = 1.78$, so the high image. Precision on one plot has diminishing returns.
4. $\Phi(-0.3/0.2) = \Phi(-1.5) = 0.067$. At the threshold: $\rho^2 = \tfrac12$, $\arccos(0.707)/\pi = 0.25$.
5. (i) Not beyond the best plan fixed in advance. (ii) Yes: the loss depends on the mean, so the planner can look where the label is open. With an unknown length-scale the remaining variance depends on the readings, and adapting can help for (i) too.
6. $1 - (1 - \tfrac15)^3 = 0.488$. No: the proof needs that every look of the best set is still affordable at each step.
7. $\sqrt{0.25/25 + 0.0225} = 0.18$; the limit is 0.15.
8. $2.4/\sqrt{40} = 0.38$; the ratio is 2.1. $7.85 \times (2.4/0.5)^2 = 180.9$: 181 fields.
9. Yes. Standard error over fields $0.10/\sqrt{40} = 0.016$; the deficit of 0.06 is 3.8 of them. Binomial over 4000 plots at the nominal rate: $\sqrt{0.9 \times 0.1/4000} = 0.0047$, too small by a factor of 3.3, because plots of one field share their errors.
10. The largest standardised error over the plots of the field. At least 9 fields. With 40: $\lceil41 \times 0.9\rceil = 37$, the 37th smallest.

**Prerequisite pointers.** Items 1, 5: Week 5.4, Result 1. Items 2, 7: Week 5.4, problems P1 and C2. Item 3: Week 5.4, section 6. Item 4: Week 5.4, Result 2. Item 6: Week 5.4, Result 3 and section 5. Items 8, 9: Week 4.13, Results 1 and 3. Item 10: Week 5.6, Result 4.
