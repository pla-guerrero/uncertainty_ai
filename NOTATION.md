# Notation

One notation for the whole course. Weeks that need more add it at the top of their notes.

## Probability

| Symbol | Meaning |
|---|---|
| $X, Y$ | random variables (capital); $x, y$ their values |
| $p(x)$ | probability density or mass function of $X$ at $x$ |
| $\mathbb{E}[X]$, $\mathbb{V}[X]$ | expectation and variance |
| $\mathrm{Cov}(X, Y)$, $\rho(X, Y)$ | covariance and correlation coefficient |
| $\mathcal{N}(\mu, \Sigma)$ | normal distribution with mean $\mu$ and covariance $\Sigma$ |
| $X \mid Y$ | $X$ conditional on $Y$ |
| $\theta$ | parameters; $\hat\theta$ an estimate |
| $\mathcal{D}$ | data |

## Measurement (GUM vocabulary)

| Symbol | Meaning |
|---|---|
| $Y = f(X_1, \dots, X_N)$ | measurement model: measurand $Y$ as a function of input quantities |
| $x_i$ | estimate of input quantity $X_i$ |
| $u(x_i)$ | standard uncertainty of $x_i$ (a standard deviation) |
| $u(x_i, x_j)$ | covariance associated with $x_i$ and $x_j$ |
| $r(x_i, x_j)$ | correlation coefficient, $u(x_i, x_j) / (u(x_i) u(x_j))$ |
| $c_i = \partial f / \partial x_i$ | sensitivity coefficient, evaluated at the estimates |
| $u_c(y)$ | combined standard uncertainty of $y$ |
| $U = k\,u_c(y)$ | expanded uncertainty with coverage factor $k$ |
| Type A | evaluation of uncertainty by statistical analysis of repeated observations |
| Type B | evaluation by any other means (certificates, specifications, physical bounds, judgement) |

## Case study: fluorescence by Fraunhofer line discrimination

| Symbol | Meaning | Unit |
|---|---|---|
| $E_\text{in}, E_\text{out}$ | downwelling irradiance in the band inside the O2-A feature and on the continuum | mW m⁻² nm⁻¹ |
| $L_\text{in}, L_\text{out}$ | upwelling radiance in the two bands | mW m⁻² nm⁻¹ sr⁻¹ |
| $F$ | sun-induced fluorescence radiance | mW m⁻² nm⁻¹ sr⁻¹ |
| $r$ | reflectance factor | – |
| $d = E_\text{in} / E_\text{out}$ | band depth | – |
| DN | digital number recorded by the camera | counts |

## Conventions

- Vectors are columns; $\mathbf{c}^\top \Sigma\, \mathbf{c}$ is a scalar.
- "Uncertainty" without qualification means standard uncertainty.
- An *error* is an unknown difference between an estimate and the true value. An *uncertainty* is a parameter describing the dispersion of values that could reasonably be attributed to the measurand. Errors are not known; uncertainties are stated.
