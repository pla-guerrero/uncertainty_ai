# Hints — Week 1.8

## P1
1. Each part of the in-band radiance has its own transmittance.
2. $L_\text{in}^\text{s} = L_\text{in} - (rE_\text{in}/\pi)(1 - t_r) - F(1 - t_F)$; divide the loss by $1 - d$.
3. $G = rE_\text{in}/(\pi(1 - d))$ is proportional to $r$; the second term is not.

## P2
1. The reflected parts are $(rE_\text{in}/\pi)\,t_r$ and $d\,t_r\,rE_\text{out}/\pi$.
2. They are equal. What remains is $F\,t_F - d\,t_r\,F$.
3. $\delta F = (G\kappa_r + F\kappa_F/(1 - d))\,\delta h$.

## P3
1. Try $x = \sqrt a\,z$.
2. Exponential: $1 - e^{-\kappa \cdot 500}$ with $\kappa$ from 10 m. Saturated: absorption $\propto \sqrt{\text{path}}$, so multiply by $\sqrt{50}$.
3. What happened to the line cores of sunlight before it reached the target?

## P4
1. Tolerance of the depth is 0.147 %.
2. $0.147/0.54$ degrees, divided by the rate. For (b): 3° of change, gain $G$.
3. A look is valid for its tolerance on either side. Linear interpolation leaves only the curvature.

## P5
1. Continuum radiance of the pixel: $c\,(s(1 - q) + q)$. Error: that times $(d_\text{eff} - d)/(1 - d)$.
2. Expand $(s(1 - q) + q)(d_\text{eff} - d)$ with $d = (1 - q)d_\text{dir} + q\,d_\text{dif}$.
3. $q(1 - q)$ is largest at $q = 1/2$. With no diffuse light a shaded pixel is dark; with only diffuse light there is no shade.

## P6
1. Model: 10 % of the size of the correction at that height. Height: sensitivity per metre times 5 m.
2. Corrections: 0.274 at 30 m, 0.906 at 100 m.
3. The reference measures $t_r$; which part of the correction is left to the model?

## C1
1. Ask for each effect: if I look at the next pixel, frame, flight, is the error the same?
2. The sun angle is one number per moment. Terrain varies smoothly over the scene. Shade changes from pixel to pixel and with the view direction.
3. Anything that varies smoothly is structured.

## C2
1. Uncertainty of a slope: $u/\sqrt{\sum(t_i - \bar t)^2}$.
2. Times 0, 2, …, 20: $\sum(t_i - 10)^2 = 440$.
3. $0.020/\sqrt{440}$.

## C3
1. What is the expected value of a reduced chi-square?
2. $\chi^2 = 0.79 \times 9 = 7.1$ with 9 degrees of freedom.
3. Its median is near 8.3; 7.1 is a little below.
