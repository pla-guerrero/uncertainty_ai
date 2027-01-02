# Hints — Week 5.2

## P1
1. Each factor $(x - y - z)^2/s^2$ adds $1/s^2$ to two diagonal entries and $-1/s^2$ to the off-diagonal entry between them.
2. Eliminating a point subtracts $\Lambda_{aq}^2/\Lambda_{qq}$ from $\Lambda_{aa}$.
3. $q_i = a - (\text{distance})_i$: the errors of both points contain the same error of $a$.

## P2
1. Find $\mathbf m$ such that $\boldsymbol\delta^\top\Lambda\boldsymbol\delta = (\delta\mathbf q - \mathbf m)^\top V(\delta\mathbf q - \mathbf m) + \text{terms in }\delta\mathbf a$.
2. $\mathbf m = -V^{-1}W^\top\delta\mathbf a$. The integral over $\delta\mathbf q$ does not depend on $\mathbf m$.
3. For (b), $U - S = WV^{-1}W^\top$ is positive semi-definite, and inversion reverses the order. For (c), $\delta\mathbf q = \mathbf m + \boldsymbol\eta$ with $\boldsymbol\eta$ independent of $\delta\mathbf a$.

## P3
1. The observations do not change if the same number is added to all three heights.
2. With $h_1$ held, $h_2$ has the first error and $h_3$ the sum of both.
3. The new datum subtracts the mean of the three errors from each: $(2e_1 + e_2)/3$.

## P4
1. Write the image coordinate as a function of $X$ and $Z$ and differentiate. What kind of function of $B_i$ is the result?
2. A straight line in $B_i$ whose slope is $f\,\delta Z/Z^2$.
3. For five equally spaced cameras $\sum(B_i - \bar B)^2 = 10\,b^2$.

## P5
1. $x = f(X - C_X)/(H - Z_g)$ with $Z_g$ the ground height.
2. Multiply $f$ and every $H - Z_g$ by the same factor.
3. What is special about equal flying heights, about the absence of tilt, and about having no observation on the ground?

## P6
1. Residuals of the positions: $\mathbf t + \boldsymbol\varphi \times \mathbf c_i + \lambda\mathbf c_i$, with $\sum\mathbf c_i = 0$. Which columns are orthogonal?
2. For $m$ equally spaced values with step $s$, the variance is $s^2(m^2 - 1)/12$.
3. For (c): a common shift of all positions is one of the seven directions.

## C1
1. A $\chi^2$ variable with $\nu$ degrees of freedom has mean $\nu$ and variance $2\nu$.
2. Standard deviation of $\chi^2/\text{dof}$: $\sqrt{2/\text{dof}}$.
3. The alternative reading is a noise of $0.30\sqrt{\chi^2/\text{dof}}$.

## C2
1. Week 2.2: variance of a mean under correlation.
2. $s^2\big(\rho + (1 - \rho)/n\big)$.
3. Let $n \to \infty$.

## C3
1. Week 3.9, parallax: $\delta_x \approx fb\,h/Z_0^2$.
2. $fb/Z_0^2 = 0.222$ pixel per metre.
3. The displacement depends on the height of the surface relative to the cameras.
