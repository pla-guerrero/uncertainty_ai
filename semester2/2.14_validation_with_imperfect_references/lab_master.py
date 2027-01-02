# %% [markdown]
# # Lab 2.14 — Validation with imperfect references
#
# **Practice, 5.5 h.** Part A, from scratch: compatibility scores and what their histogram should look like; attenuation and the two least-squares lines; York regression, checked against two closed forms, a brute-force minimisation and a simulation; triple collocation, with one experiment for each assumption; the variance of a footprint mismatch; the number of independent comparisons in a panel × level × overpass design. Part B, own data: an LED dose–response line by York regression and the ζ histogram of a zero-fluorescence target.
#
# Everything in Part A is **synthetic**: the error sizes are round teaching values, not the budget of any instrument. Part B runs on the synthetic stand-in unless `UQCOURSE_DATA` points at your data; its LED series is **simulated** unless your manifest has an `led_series` entry.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=2.14` marks it.

# %%
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, stats

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Camera, Scene

rng = np.random.default_rng(214)
np.set_printoptions(precision=4, suppress=True)
results = {}

# %% [markdown]
# ## A1. Compatibility scores
#
# A product value $x$ with standard uncertainty $u_x$ is compared with a reference value $y$ with standard uncertainty $u_y$:
#
# $$\zeta = \frac{x - y}{\sqrt{u_x^2 + u_y^2 - 2u(x, y)}}, \qquad E_n = \frac{x - y}{\sqrt{U_x^2 + U_y^2}}, \quad U = k\,u,\ k = 2 .$$
#
# If both budgets are complete and correct and the errors are normal, $\zeta \sim \mathcal N(0, 1)$ and $E_n = \zeta/2$.
#
# Implement both scores. Then simulate 20 000 comparisons in five situations. The **stated** uncertainties are always $u_x = 0.15$ and $u_y = 0.10$; what actually happens differs:
#
# 1. the budgets are correct;
# 2. the reference's error is in fact 0.20;
# 3. the product is biased by $+0.10$;
# 4. the two systems see different footprints, and the true values they see differ by a standard deviation of 0.20 that is in neither budget;
# 5. product and reference share an error of 0.08 (it is inside both stated uncertainties, but the analyst treats them as independent).
#
# For each, report the mean and standard deviation of ζ, the fraction with $|E_n| \le 1$, and how often a chi-square test on $\sum\zeta^2$ of 30 comparisons rejects the budget at the 5 % level (two-sided).

# %%
def zeta_score(x, y, ux, uy, cov=0.0):
    """Difference in units of its standard uncertainty."""
    # >>> SOLUTION
    return (x - y) / np.sqrt(ux**2 + uy**2 - 2 * cov)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def en_score(x, y, ux, uy, k=2.0):
    """Difference in units of its expanded uncertainty (coverage factor k for both)."""
    # >>> SOLUTION
    return (x - y) / np.sqrt((k * ux) ** 2 + (k * uy) ** 2)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def chi2_rejection_rate(z, group=30, level=0.05):
    """Fraction of consecutive groups of `group` scores whose sum of squares lies outside the central chi-square range."""
    # >>> SOLUTION
    q = (z[: len(z) // group * group] ** 2).reshape(-1, group).sum(axis=1)
    lo, hi = stats.chi2.ppf([level / 2, 1 - level / 2], group)
    return float(np.mean((q < lo) | (q > hi)))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

U_X, U_Y, U_REP, U_SHARED, BIAS = 0.15, 0.10, 0.20, 0.08, 0.10
N_COMP = 20_000
truth = rng.normal(1.5, 0.4, N_COMP)
z1, z2, z3 = rng.standard_normal((3, N_COMP))
cases = {
    "correct": (truth + U_X * z1, truth + U_Y * z2),
    "reference understated": (truth + U_X * z1, truth + 0.20 * z2),
    "product biased": (truth + BIAS + U_X * z1, truth + U_Y * z2),
    "footprint mismatch": (truth + U_X * z1, truth + U_REP * z3 + U_Y * z2),
    "shared error": (truth + U_SHARED * z3 + np.sqrt(U_X**2 - U_SHARED**2) * z1,
                     truth + U_SHARED * z3 + np.sqrt(U_Y**2 - U_SHARED**2) * z2),
}
results["a1"] = {}
print(f"{'situation':24s} {'mean zeta':>10s} {'sd zeta':>8s} {'|E_n| <= 1':>11s} {'chi2 rejects':>13s}")
for name, (x, y) in cases.items():
    z = zeta_score(x, y, U_X, U_Y)
    en = en_score(x, y, U_X, U_Y)
    row = dict(mean=float(z.mean()), sd=float(z.std()), frac_en=float(np.mean(np.abs(en) <= 1)), reject=chi2_rejection_rate(z))
    results["a1"][name] = row
    print(f"{name:24s} {row['mean']:10.3f} {row['sd']:8.3f} {row['frac_en']:11.3f} {row['reject']:13.3f}")
x, y = cases["footprint mismatch"]
z_fixed = (x - y) / np.sqrt(U_X**2 + U_Y**2 + U_REP**2)
x, y = cases["shared error"]
z_cov = zeta_score(x, y, U_X, U_Y, cov=U_SHARED**2)
results["a1"]["repaired"] = dict(sd_with_rep=float(z_fixed.std()), sd_with_cov=float(z_cov.std()))
print(f"with the representativeness term in the denominator: sd {z_fixed.std():.3f};"
      f" with the covariance term: sd {z_cov.std():.3f}")

fig, ax = plt.subplots(1, 5, figsize=(14, 2.4), sharey=True)
grid = np.linspace(-5, 5, 201)
for a, (name, (x, y)) in zip(ax, cases.items()):
    a.hist(zeta_score(x, y, U_X, U_Y), bins=np.linspace(-5, 5, 51), density=True, color="0.7")
    a.plot(grid, stats.norm.pdf(grid), "k", lw=0.8); a.set_title(name, fontsize=9); a.set_xlabel("zeta")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** Two of the five histograms differ from the standard normal in opposite directions. Which failure is the more dangerous one to overlook, and why is a histogram that is too *narrow* also a finding? Why does the bias of $+0.10$ change the fraction $|E_n| \le 1$ so little?

# %% [markdown] solution
# **Answer.** A histogram wider than the standard normal says the differences are larger than the two budgets allow: a term is missing (here the reference's own error, or the footprint mismatch) or there is a bias. It is the failure validation is designed to catch. A histogram narrower than the standard normal is usually read as "better than expected" and left alone. It means one of two things: the budgets are inflated, or the comparison is not independent, because part of the product's error is also in the reference (the same spectrometer calibrated both, the same irradiance normalised both). In the second case the agreement says nothing about the shared part, which is exactly the part a validation was supposed to test. The bias of 0.10 is 0.55 of the combined standard uncertainty; it moves the histogram without widening it, and a test on $|E_n| \le 1$ one comparison at a time has almost no power against it (0.92 against 0.95). The mean of ζ over $n$ independent comparisons has standard deviation $1/\sqrt n$ and sees it at once. E_n is a pass mark for one comparison; the distribution of ζ is the test of a budget.

# %% [markdown]
# ## A2. Attenuation, the two least-squares lines, and Deming regression
#
# A product is validated on $n$ plots. The true fluorescence of the plots has mean 1.5 and standard deviation 0.4. The reference (a ground spectrometer) has a random error of 0.20 on each plot, the product one of 0.15. **The product is perfect on average: true slope 1, true offset 0.**
#
# Implement ordinary least squares of $y$ on $x$ (slope, intercept, and the textbook standard error of the slope) and Deming regression with $\lambda = \sigma_\epsilon^2/\sigma_\delta^2$ (error variance of $y$ over error variance of $x$). For $n = 25, 100, 400, 1600$, over 2000 repetitions, report
#
# - the mean least-squares slope and intercept of product on reference;
# - the coverage of the textbook 95 % interval for the slope (does it contain 1?);
# - the mean slope from the reverse regression (reference on product), inverted;
# - the mean Deming slope with the correct λ, and with λ wrong by a factor of 4 in each direction.

# %%
def ols(x, y):
    """Least squares of y on x along the last axis: slope, intercept, standard error of the slope."""
    # >>> SOLUTION
    n = x.shape[-1]
    xc, yc = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    sxx, sxy = (xc**2).sum(-1), (xc * yc).sum(-1)
    b = sxy / sxx
    a = y.mean(-1) - b * x.mean(-1)
    rss = ((yc - b[..., None] * xc) ** 2).sum(-1)
    return b, a, np.sqrt(rss / (n - 2) / sxx)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def deming(x, y, lam):
    """Deming slope and intercept along the last axis; lam = error variance of y over error variance of x."""
    # >>> SOLUTION
    xc, yc = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    sxx, sxy, syy = (xc**2).sum(-1), (xc * yc).sum(-1), (yc**2).sum(-1)
    b = (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)
    return b, y.mean(-1) - b * x.mean(-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

MU_T, SD_T, SD_REF, SD_PROD = 1.5, 0.4, 0.20, 0.15
LAM = SD_PROD**2 / SD_REF**2
results["a2"] = dict(kappa=SD_T**2 / (SD_T**2 + SD_REF**2), lam=LAM)
print(f"reliability ratio of the reference: {results['a2']['kappa']:.3f}; lambda = {LAM:.4f}")
print(f"{'n':>5s} {'OLS slope':>10s} {'intercept':>10s} {'coverage':>9s} {'reverse':>8s} {'Deming':>7s} {'lam x 4':>8s} {'lam / 4':>8s}")
for n in (25, 100, 400, 1600):
    xi = rng.normal(MU_T, SD_T, (2000, n))
    x_ref = xi + SD_REF * rng.standard_normal((2000, n))
    y_prod = xi + SD_PROD * rng.standard_normal((2000, n))
    b, a, se = ols(x_ref, y_prod)
    b_rev = 1 / ols(y_prod, x_ref)[0]
    t = stats.t.ppf(0.975, n - 2)
    row = dict(ols=float(b.mean()), intercept=float(a.mean()), coverage=float(np.mean(np.abs(b - 1) < t * se)),
               reverse=float(b_rev.mean()), deming=float(deming(x_ref, y_prod, LAM)[0].mean()),
               deming_x4=float(deming(x_ref, y_prod, 4 * LAM)[0].mean()), deming_d4=float(deming(x_ref, y_prod, LAM / 4)[0].mean()),
               se=float(se.mean()), sd_deming=float(deming(x_ref, y_prod, LAM)[0].std()))
    results["a2"][str(n)] = row
    print(f"{n:5d} {row['ols']:10.3f} {row['intercept']:10.3f} {row['coverage']:9.3f} {row['reverse']:8.3f} {row['deming']:7.3f}"
          f" {row['deming_x4']:8.3f} {row['deming_d4']:8.3f}")

# %% [markdown]
# **Stop and explain.** A colleague reads the first row of a real validation like this one as "the product underestimates high fluorescence and overestimates low fluorescence". What is wrong with that sentence? What do the two least-squares lines tell you together, and what does Deming regression need that they do not?

# %% [markdown] solution
# **Answer.** The product is perfect on average in this simulation. The slope of 0.8 is the reliability ratio of the *reference*, $\sigma_\xi^2/(\sigma_\xi^2 + \sigma_\delta^2) = 0.16/0.20$: plots with a high reference value have, on average, a positive reference error, so the product looks low against them. The intercept of $+0.3$ is forced by the line passing through the means. More plots do not help: the interval shrinks around 0.8 and its coverage of the true slope goes to zero. Regressing the other way round attenuates with the product's own reliability ratio and, inverted, gives 1.14. The two lines bracket the truth whatever the error variances are; if they bracket 1, the data do not contradict a slope of 1. Deming regression returns one number instead of a bracket, and pays for it with an input the data cannot supply: the ratio of the two error variances. With that ratio wrong by a factor of four the slope moves to 0.88 or 1.09, still inside the bracket. The ratio has to come from the two uncertainty budgets, which is one more reason a reference needs one.

# %% [markdown]
# ## A3. York regression from scratch
#
# Deming regression assumes the same two error variances at every point and no correlation between them. York's method drops all three restrictions. Point $i$ has standard uncertainties $\sigma_{x,i}$, $\sigma_{y,i}$ and error correlation $r_i$. The notes derive that the best line minimises
#
# $$S(a, b) = \sum_i W_i\,(y_i - a - b\,x_i)^2, \qquad W_i = \frac{1}{\sigma_{y,i}^2 + b^2\sigma_{x,i}^2 - 2\,b\,r_i\,\sigma_{x,i}\sigma_{y,i}},$$
#
# and that the minimum satisfies, with weighted means $\bar X, \bar Y$ (weights $W_i$), $U_i = x_i - \bar X$, $V_i = y_i - \bar Y$,
#
# $$\beta_i = W_i\big[U_i\,\sigma_{y,i}^2 + b\,V_i\,\sigma_{x,i}^2 - (b\,U_i + V_i)\,r_i\,\sigma_{x,i}\sigma_{y,i}\big], \qquad b = \frac{\sum W_i\beta_iV_i}{\sum W_i\beta_iU_i}, \qquad a = \bar Y - b\bar X .$$
#
# The right-hand side depends on $b$: iterate from the least-squares slope until $b$ stops changing. Standard errors (York et al. 2004): with the adjusted points $\hat\xi_i = \bar X + \beta_i$, their weighted mean $\bar\xi$ and $u_i = \hat\xi_i - \bar\xi$,
#
# $$\sigma_b^2 = \frac{1}{\sum W_iu_i^2}, \qquad \sigma_a^2 = \frac{1}{\sum W_i} + \bar\xi^2\sigma_b^2, \qquad \mathrm{cov}(a, b) = -\bar\xi\,\sigma_b^2 .$$
#
# Implement it. It must accept $\sigma_x = 0$ for some points (an LED that is switched off has a radiance of exactly zero).

# %%
def york(x, y, sx, sy, r=0.0, tol=1e-14, max_iter=500):
    """Best straight line with errors in both coordinates. Returns a dict with a, b, sa, sb, cov_ab, S, n_iter."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sx, sy, r = (np.broadcast_to(np.asarray(v, float), x.shape) for v in (sx, sy, r))
    # >>> SOLUTION
    b = np.polyfit(x, y, 1)[0]
    for n_iter in range(1, max_iter + 1):
        W = 1 / (sy**2 + b**2 * sx**2 - 2 * b * r * sx * sy)
        xbar, ybar = np.sum(W * x) / np.sum(W), np.sum(W * y) / np.sum(W)
        U, V = x - xbar, y - ybar
        beta = W * (U * sy**2 + b * V * sx**2 - (b * U + V) * r * sx * sy)
        b_new = np.sum(W * beta * V) / np.sum(W * beta * U)
        converged = abs(b_new - b) <= tol * abs(b_new)
        b = b_new
        if converged:
            break
    W = 1 / (sy**2 + b**2 * sx**2 - 2 * b * r * sx * sy)
    xbar, ybar = np.sum(W * x) / np.sum(W), np.sum(W * y) / np.sum(W)
    U, V = x - xbar, y - ybar
    beta = W * (U * sy**2 + b * V * sx**2 - (b * U + V) * r * sx * sy)
    a = ybar - b * xbar
    xi_hat = xbar + beta
    xi_bar = np.sum(W * xi_hat) / np.sum(W)
    sb2 = 1 / np.sum(W * (xi_hat - xi_bar) ** 2)
    return dict(a=float(a), b=float(b), sa=float(np.sqrt(1 / np.sum(W) + xi_bar**2 * sb2)), sb=float(np.sqrt(sb2)),
                cov_ab=float(-xi_bar * sb2), S=float(np.sum(W * (y - a - b * x) ** 2)), n_iter=n_iter)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

# %% [markdown]
# **Three checks that need no simulation.**
#
# 1. Equal uncertainties at every point and $r = 0$: York must reproduce the Deming closed form.
# 2. $\sigma_x = 0$: York must reproduce weighted least squares, including its standard errors.
# 3. Unequal, correlated uncertainties: minimise the full objective, $\sum_i \mathbf d_i^\top\Sigma_i^{-1}\mathbf d_i$ with $\mathbf d_i = (x_i - \xi_i,\ y_i - a - b\,\xi_i)$, over $a$, $b$ **and all the $\xi_i$** with a general-purpose optimiser. York's two-parameter iteration must land on the same line.

# %%
def wls(x, y, sy):
    """Weighted least squares with exact x: a, b, sa, sb from the normal equations."""
    w = 1 / np.broadcast_to(np.asarray(sy, float), np.shape(x)) ** 2
    X = np.column_stack([np.ones_like(x), x])
    V = np.linalg.inv((X.T * w) @ X)
    a, b = V @ (X.T @ (w * y))
    return dict(a=float(a), b=float(b), sa=float(np.sqrt(V[0, 0])), sb=float(np.sqrt(V[1, 1])))

def full_objective_fit(x, y, sx, sy, r):
    """Minimise the full errors-in-variables objective over a, b and every true abscissa."""
    # >>> SOLUTION
    n = len(x)
    whiten = []
    for i in range(n):
        cov = np.array([[sx[i] ** 2, r[i] * sx[i] * sy[i]], [r[i] * sx[i] * sy[i], sy[i] ** 2]])
        whiten.append(np.linalg.inv(np.linalg.cholesky(cov)))
    whiten = np.array(whiten)

    def residuals(p):
        d = np.stack([x - p[2:], y - p[0] - p[1] * p[2:]], axis=1)
        return np.einsum("ijk,ik->ij", whiten, d).ravel()

    p0 = np.concatenate([np.polyfit(x, y, 1)[::-1], x])
    sol = optimize.least_squares(residuals, p0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return dict(a=float(sol.x[0]), b=float(sol.x[1]), S=float(2 * sol.cost))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

XI = np.linspace(0.5, 3.0, 12)
A_TRUE, B_TRUE, R_TRUE = 0.2, 0.9, 0.5
SX_Y, SY_Y = 0.05 + 0.08 * XI, 0.10 + 0.02 * XI          # uncertainties that grow with the level

def draw_york_data(n_rep=None):
    shape = XI.shape if n_rep is None else (n_rep, len(XI))
    e1, e2 = rng.standard_normal(shape), rng.standard_normal(shape)
    dx = SX_Y * e1
    dy = SY_Y * (R_TRUE * e1 + np.sqrt(1 - R_TRUE**2) * e2)
    return XI + dx, A_TRUE + B_TRUE * XI + dy

x1, y1 = draw_york_data()
chk_dem = york(x1, y1, 0.2, 0.15)
b_dem, a_dem = deming(x1, y1, 0.15**2 / 0.2**2)
chk_wls, ref_wls = york(x1, y1, 0.0, SY_Y), wls(x1, y1, SY_Y)
chk_full, ref_full = york(x1, y1, SX_Y, SY_Y, R_TRUE), full_objective_fit(x1, y1, SX_Y, SY_Y, np.full(len(XI), R_TRUE))
results["a3"] = dict(
    deming_diff=float(max(abs(chk_dem["b"] - b_dem), abs(chk_dem["a"] - a_dem))),
    wls_diff=float(max(abs(chk_wls[k] - ref_wls[k]) for k in ("a", "b", "sa", "sb"))),
    full_diff=float(max(abs(chk_full["b"] - ref_full["b"]), abs(chk_full["a"] - ref_full["a"]))),
    full_S_diff=float(abs(chk_full["S"] - ref_full["S"])), n_iter=chk_full["n_iter"])
print(f"York against Deming, equal errors:        largest difference {results['a3']['deming_diff']:.1e}")
print(f"York against weighted least squares:      largest difference {results['a3']['wls_diff']:.1e}")
print(f"York against the full {len(XI) + 2}-parameter minimum: largest difference {results['a3']['full_diff']:.1e}"
      f" (objective differs by {results['a3']['full_S_diff']:.1e}; {chk_full['n_iter']} iterations)")

# %% [markdown]
# **A check that needs a simulation: the standard errors.** Draw 4000 data sets from the model with unequal, correlated errors (true line $y = 0.2 + 0.9\,\xi$, $r = 0.5$). Compare four estimators: ordinary least squares; weighted least squares with weights $1/\sigma_y^2$; York with the correlation ignored; York with everything. For each, the mean slope, the scatter of the slope over the data sets, the mean stated standard error and the coverage of the stated 95 % interval (normal quantile). For York, also the mean of $S/(n - 2)$.

# %%
N_REP = 4000
Xs, Ys = draw_york_data(N_REP)
fits = {"OLS": [], "WLS, x exact": [], "York, r ignored": [], "York": []}
S_red = []
for xr, yr in zip(Xs, Ys):
    b, a, se = ols(xr, yr)
    fits["OLS"].append((float(b), float(se)))
    w = wls(xr, yr, SY_Y)
    fits["WLS, x exact"].append((w["b"], w["sb"]))
    y0 = york(xr, yr, SX_Y, SY_Y, 0.0)
    fits["York, r ignored"].append((y0["b"], y0["sb"]))
    # >>> SOLUTION
    yk = york(xr, yr, SX_Y, SY_Y, R_TRUE)
    # === STUB
    #| yk = ...   # TODO: the York fit with the correlation
    # <<< END
    fits["York"].append((yk["b"], yk["sb"]))
    S_red.append(yk["S"] / (len(XI) - 2))
results["a3"]["sim"] = {}
print(f"{'estimator':18s} {'mean slope':>11s} {'scatter':>8s} {'stated se':>10s} {'coverage':>9s}")
for name, vals in fits.items():
    bb, ss = np.array(vals).T
    row = dict(mean=float(bb.mean()), sd=float(bb.std()), se=float(ss.mean()), coverage=float(np.mean(np.abs(bb - B_TRUE) < 1.959964 * ss)))
    results["a3"]["sim"][name] = row
    print(f"{name:18s} {row['mean']:11.4f} {row['sd']:8.4f} {row['se']:10.4f} {row['coverage']:9.3f}")
results["a3"]["S_reduced"] = float(np.mean(S_red))
print(f"York: mean of S/(n - 2) = {np.mean(S_red):.3f}")

# %% [markdown]
# **Stop and explain.** Weighted least squares uses the correct $\sigma_y$ and still fails twice: its slope is biased and its standard error is too small. Where does each failure come from? And why is ignoring a *positive* error correlation harmful here, when in Week 1.1 a positive correlation between the two radiances was what saved the retrieval?

# %% [markdown] solution
# **Answer.** The bias is attenuation: the regressor carries noise, the weights do nothing about it, and since the noise grows with the level the high points, which have the most leverage, are the most attenuated. The standard error is too small because the residual $y - a - bx$ has variance $\sigma_y^2 + b^2\sigma_x^2 - 2br\sigma_x\sigma_y$, and weighted least squares budgets only the first term. York's weight is the reciprocal of that full variance, which is why the weights depend on the slope and the fit has to be iterated. The correlation enters the same expression with a minus sign: for a line of positive slope, errors that move $x$ and $y$ together move the point *along* the line, which costs nothing. Ignoring $r$ makes every point look noisier than it is: the stated standard error is a third too large and the interval covers 99 % instead of 95 %. It also changes the direction in which each point is adjusted towards the line, which shifts the slope, here by only 0.003 because the errors of $x$ are small against the spread of the levels (the wrong λ of A2 is the same mistake with a noisier regressor). It is the same mechanism as in Week 1.1: a positive correlation is harmless or helpful exactly when the quantity of interest is a difference of the two errors, and the residual about a rising line is one.

# %% [markdown]
# ## A4. Triple collocation
#
# Three systems observe the same true value $T$ at $N$ collocations, none of them is the truth:
#
# $$x_j = \alpha_j + \beta_j T + \varepsilon_j, \qquad j = 1, 2, 3 .$$
#
# If the errors are uncorrelated with each other and with $T$, the covariance matrix of the three series is $C_{jk} = \beta_j\beta_k\sigma_T^2 + \delta_{jk}\sigma_j^2$, and the notes derive
#
# $$\sigma_1^2 = C_{11} - \frac{C_{12}C_{13}}{C_{23}}, \quad \sigma_2^2 = C_{22} - \frac{C_{12}C_{23}}{C_{13}}, \quad \sigma_3^2 = C_{33} - \frac{C_{13}C_{23}}{C_{12}}, \qquad \frac{\beta_2}{\beta_1} = \frac{C_{23}}{C_{13}}, \quad \frac{\beta_3}{\beta_1} = \frac{C_{23}}{C_{12}} .$$
#
# Each error variance is in the units of its own system. Implement it.
#
# **Synthetic campaign.** $T \sim \mathcal N(1.5, 0.5^2)$ (fluorescence over plots and days). System 1, the UAV product: $x_1 = T + \varepsilon_1$, $\sigma_1 = 0.15$. System 2, a ground spectrometer: $x_2 = 0.1 + 0.9\,T + \varepsilon_2$, $\sigma_2 = 0.10$. System 3, a second airborne retrieval: $x_3 = -0.2 + 1.2\,T + \varepsilon_3$, $\sigma_3 = 0.25$.

# %%
def triple_collocation(X):
    """X has shape (N, 3). Returns error standard deviations (own units; nan if the variance estimate is negative),
    error variances, scale factors relative to system 1, and the variance of the truth in the units of system 1."""
    # >>> SOLUTION
    C = np.cov(X, rowvar=False)
    var = np.array([C[0, 0] - C[0, 1] * C[0, 2] / C[1, 2],
                    C[1, 1] - C[0, 1] * C[1, 2] / C[0, 2],
                    C[2, 2] - C[0, 2] * C[1, 2] / C[0, 1]])
    scale = np.array([1.0, C[1, 2] / C[0, 2], C[1, 2] / C[0, 1]])
    var_truth = C[0, 1] * C[0, 2] / C[1, 2]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END
    return dict(sd=np.sqrt(np.where(var > 0, var, np.nan)), var=var, scale=scale, var_truth=float(var_truth))

TC_ALPHA, TC_BETA, TC_SD = np.array([0.0, 0.1, -0.2]), np.array([1.0, 0.9, 1.2]), np.array([0.15, 0.10, 0.25])
TC_MU, TC_SD_T = 1.5, 0.5

def collocate(N, errors=None, truth=None, rng=rng):
    """Three series at N collocations. `errors` (N, 3) and `truth` (N,) default to independent normal draws."""
    T = rng.normal(TC_MU, TC_SD_T, N) if truth is None else truth
    E = TC_SD * rng.standard_normal((N, 3)) if errors is None else errors
    return TC_ALPHA + TC_BETA * T[:, None] + E, T

X, T = collocate(2000)
tc = triple_collocation(X)
results["a4"] = dict(base=dict(sd=tc["sd"].tolist(), scale=tc["scale"].tolist(), sd_truth=float(np.sqrt(tc["var_truth"]))))
print(f"N = 2000: error sd {tc['sd']} (truth {TC_SD}); scale factors {tc['scale']} (truth {TC_BETA});"
      f" sd of the truth {np.sqrt(tc['var_truth']):.3f} (truth {TC_SD_T})")
rmse_direct = np.sqrt(np.mean((X - (TC_ALPHA + TC_BETA * T[:, None])) ** 2, axis=0))
print(f"          for comparison, with the truth known: {rmse_direct}")

# %% [markdown]
# **How many collocations?** The estimate is a difference of second moments, so it is noisy, and nothing stops it from being negative. The notes derive, for normal errors and to first order,
#
# $$N\,\mathbb V[\hat\sigma_1^2] = 2\sigma_1^4 + \sigma_1^2\tilde\sigma_2^2 + \sigma_1^2\tilde\sigma_3^2 + \tilde\sigma_2^2\tilde\sigma_3^2, \qquad \tilde\sigma_j = \sigma_j\,\beta_1/\beta_j ,$$
#
# with the other systems' errors expressed in the units of system 1. Implement the formula for any of the three systems, and compare it with 2000 repeated campaigns of $N = 30$ and $N = 100$: the scatter of each $\hat\sigma_j^2$, and the fraction of campaigns in which it is negative.

# %%
def tc_sampling_sd(j, N, sd=TC_SD, beta=TC_BETA):
    """First-order standard deviation of the triple-collocation estimate of the error variance of system j."""
    # >>> SOLUTION
    s = (sd * beta[j] / beta) ** 2                     # all error variances in the units of system j
    k, l = [m for m in range(3) if m != j]
    return float(np.sqrt((2 * s[j] ** 2 + s[j] * s[k] + s[j] * s[l] + s[k] * s[l]) / N))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a4"]["sampling"] = {}
for N in (30, 100):
    est = np.array([triple_collocation(collocate(N)[0])["var"] for _ in range(2000)])
    row = dict(sd=est.std(axis=0).tolist(), formula=[tc_sampling_sd(j, N) for j in range(3)],
               frac_negative=np.mean(est < 0, axis=0).tolist(), mean=est.mean(axis=0).tolist())
    results["a4"]["sampling"][str(N)] = row
    print(f"N = {N:3d}: scatter of the variance estimates {np.array(row['sd'])}, formula {np.array(row['formula'])},"
          f" negative in {np.array(row['frac_negative'])} of campaigns")
print(f"relative sd of the variance estimate of system 1 at N = 100: {tc_sampling_sd(0, 100) / TC_SD[0]**2:.3f};"
      f" against a perfect reference it would be {np.sqrt(2 / 100):.3f}")

# %% [markdown]
# **Break each assumption.** Each experiment changes one thing, with $N = 400\,000$ so that sampling noise is out of the way. Fill in the four generators; the closed-form predictions are in the notes, and `tests/test_lab.py` holds your numbers against them.
#
# 1. **Correlated errors.** The errors of systems 2 and 3 have correlation 0.5 (the two retrievals share a calibration source).
# 2. **Non-linear calibration.** System 3 responds to $T + 0.3\,(T - 1.5)^2$ instead of $T$.
# 3. **Error that depends on the truth.** System 1 loses sensitivity at high values: its error is $\varepsilon_1 - 0.2\,(T - 1.5)$.
# 4. **Representativeness.** Systems 1 and 2 have small footprints on the same spot and see $T + s$, with small-scale structure $s \sim \mathcal N(0, 0.2^2)$; system 3 has a large footprint and sees $T$.

# %%
N_BIG = 400_000
rng_tc = np.random.default_rng(2140)

def experiment(name):
    T = rng_tc.normal(TC_MU, TC_SD_T, N_BIG)
    E = TC_SD * rng_tc.standard_normal((N_BIG, 3))
    # >>> SOLUTION
    if name == "correlated errors":
        shared = rng_tc.standard_normal(N_BIG)
        E[:, 1] = TC_SD[1] * (np.sqrt(0.5) * shared + np.sqrt(0.5) * E[:, 1] / TC_SD[1])
        E[:, 2] = TC_SD[2] * (np.sqrt(0.5) * shared + np.sqrt(0.5) * E[:, 2] / TC_SD[2])
    elif name == "non-linear system 3":
        E[:, 2] += TC_BETA[2] * 0.3 * (T - TC_MU) ** 2
    elif name == "error depends on truth":
        E[:, 0] += -0.2 * (T - TC_MU)
    elif name == "representativeness":
        s = 0.2 * rng_tc.standard_normal(N_BIG)
        E[:, 0] += TC_BETA[0] * s
        E[:, 1] += TC_BETA[1] * s
    # === STUB
    #| ...   # TODO: modify E (and nothing else) according to `name`
    # <<< END
    return triple_collocation(collocate(N_BIG, errors=E, truth=T)[0])

results["a4"]["break"] = {}
print(f"{'experiment':26s} {'error sd 1':>11s} {'error sd 2':>11s} {'error sd 3':>11s}   scale factors")
print(f"{'(true values)':26s} {TC_SD[0]:11.3f} {TC_SD[1]:11.3f} {TC_SD[2]:11.3f}   {TC_BETA}")
for name in ("assumptions hold", "correlated errors", "non-linear system 3", "error depends on truth", "representativeness"):
    out = experiment(name)
    results["a4"]["break"][name] = dict(sd=np.nan_to_num(out["sd"]).tolist(), var=out["var"].tolist(), scale=out["scale"].tolist(),
                                        sd_truth=float(np.sqrt(out["var_truth"])))
    print(f"{name:26s} {out['sd'][0]:11.3f} {out['sd'][1]:11.3f} {out['sd'][2]:11.3f}   {out['scale']}")

# %% [markdown]
# **Stop and explain.** In experiment 1, which system is blamed for an error it does not have, and which look better than they are? In experiment 3 the error variance of system 1 comes out right although its error has grown: where did the rest go? In experiment 4, what is "the truth" that triple collocation refers to?

# %% [markdown] solution
# **Answer.** (1) The shared error of systems 2 and 3 enters $C_{23}$ and nothing else. Triple collocation can only read it as signal, so the truth appears to vary more in those two systems than it does, and the independent system 1, which does not contain that "signal", is charged with the difference: 0.183 instead of 0.15. The two systems that share the error are credited with it: system 2 appears to have an error of 0.024 instead of 0.10 (0.025 in the limit). The method rewards dependence. (2) The quadratic term is uncorrelated with a symmetric $T$, so it is counted as random error of system 3 (0.28 instead of 0.25). The estimate is right as a statement about departures from the best straight line and silent about their being systematic. (3) An error proportional to $T$ is a gain. Triple collocation has no absolute scale; system 1 is the scale by convention, so its loss of sensitivity reappears as scale factors of the *other* systems that are too large by $1/0.8$, and $\hat\sigma_1$ keeps only the part of the error that is uncorrelated with the truth. A calibration error of the reference system is invisible. (4) The truth is whatever is common to all three series. Here that is the large-footprint value; the small-scale structure is common to systems 1 and 2 only, so it behaves as a correlated error of those two, and system 3 is charged with not seeing it (0.335 instead of 0.25), in its own units. Had the analyst declared the small footprint to be the target, the charge would be the right one: it is the representativeness error of system 3, and the reduced scale factor of system 3 (1.03 instead of 1.2) is the attenuation of a coarse average regressed on a fine truth. The data cannot make that choice; the analyst must, and must say so.

# %% [markdown]
# ## A5. Footprint mismatch
#
# The reference spectrometer sees a small spot; the product is an average over a plot. Even with two perfect instruments the two numbers differ, because the fluorescence varies inside the plot. That difference is not an error of either system. It is a term of the *comparison*, and it belongs in the denominator of ζ.
#
# For a field with covariance function $C(\mathbf h)$ and two footprints with normalised weights $w_A$, $w_B$ (each sums to 1 over the pixels),
#
# $$u_\text{rep}^2 = \mathbb V\Big[\sum_i w_{A,i}Z_i - \sum_i w_{B,i}Z_i\Big] = (\mathbf w_A - \mathbf w_B)^\top C\,(\mathbf w_A - \mathbf w_B) .$$
#
# Implement it. The field: a $21 \times 21$ patch with exponential covariance $C(h) = \sigma_s^2\,e^{-h/\ell}$, $\sigma_s = 0.3$. The product: the mean over the central $15 \times 15$ pixels. The reference: the mean over $3 \times 3$ pixels. Tabulate $u_\text{rep}$ for correlation lengths $\ell = 0.5, 5, 50$ pixels, with the reference at the centre and displaced by 4 pixels (a co-registration error). Check the formula twice: against the closed form for a field without spatial correlation, $\sigma_s^2(1/n_A - 1/n_B)$ for a footprint of $n_A$ pixels inside one of $n_B$, and by sampling 4000 fields.

# %%
def block_weights(shape, centre, size):
    """Normalised weights of a square footprint of `size` pixels centred on `centre`."""
    w = np.zeros(shape)
    h = size // 2
    w[centre[0] - h:centre[0] + h + 1, centre[1] - h:centre[1] + h + 1] = 1.0
    return w / w.sum()

def exponential_covariance(shape, sd, length):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    return sd**2 * np.exp(-dist / length)

def representativeness_sd(wA, wB, C):
    """Standard deviation of the difference between two footprint averages of a field with covariance C."""
    # >>> SOLUTION
    w = (wA - wB).ravel()
    return float(np.sqrt(w @ C @ w))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

PATCH, SD_S = (21, 21), 0.3
w_prod = block_weights(PATCH, (10, 10), 15)
w_ref, w_ref_shift = block_weights(PATCH, (10, 10), 3), block_weights(PATCH, (10, 14), 3)
results["a5"] = {}
print(f"{'length (px)':>12s} {'centred':>8s} {'shifted 4 px':>13s} {'two spots 4 px apart':>21s}")
for length in (0.5, 5.0, 50.0):
    C = exponential_covariance(PATCH, SD_S, length)
    row = dict(centred=representativeness_sd(w_prod, w_ref, C), shifted=representativeness_sd(w_prod, w_ref_shift, C),
               spot_to_spot=representativeness_sd(w_ref, w_ref_shift, C))
    results["a5"][f"{length:g}"] = row
    print(f"{length:12.1f} {row['centred']:8.3f} {row['shifted']:13.3f} {row['spot_to_spot']:21.3f}")

white = representativeness_sd(w_prod, w_ref, SD_S**2 * np.eye(PATCH[0] * PATCH[1]))
results["a5"]["white"] = dict(formula=white, closed_form=float(SD_S * np.sqrt(1 / 9 - 1 / 225)))
print(f"no spatial correlation: {white:.4f}; closed form {results['a5']['white']['closed_form']:.4f}")

C5 = exponential_covariance(PATCH, SD_S, 5.0)
fields = rng.standard_normal((4000, C5.shape[0])) @ np.linalg.cholesky(C5 + 1e-10 * np.eye(C5.shape[0])).T
diff = fields @ (w_prod - w_ref).ravel()
U_PROD_CELL, U_REF_CELL = 0.05, 0.05
d_obs = diff + U_PROD_CELL * rng.standard_normal(4000) + U_REF_CELL * rng.standard_normal(4000)
u_rep5 = results["a5"]["5"]["centred"]
results["a5"].update(sampled_sd=float(diff.std()),
                     zeta_sd_without=float((d_obs / np.hypot(U_PROD_CELL, U_REF_CELL)).std()),
                     zeta_sd_with=float((d_obs / np.sqrt(U_PROD_CELL**2 + U_REF_CELL**2 + u_rep5**2)).std()))
print(f"length 5 px, centred: sampled {diff.std():.3f}, formula {u_rep5:.3f}")
print(f"zeta with instrument uncertainties of 0.05 each: sd {results['a5']['zeta_sd_without']:.2f} without the representativeness"
      f" term, {results['a5']['zeta_sd_with']:.2f} with it")

# %% [markdown]
# **Stop and explain.** For which correlation length is the mismatch largest, and why is it smaller at both ends of the table? When does a co-registration error matter? What do you need to know about your field to evaluate this term, and where could you get it?

# %% [markdown] solution
# **Answer.** The comparison is between a small average and a large average of the same field. If the field is rough at the pixel scale ($\ell = 0.5$), both averages have already lost most of the variance; the difference is what nine pixels keep and 225 do not, a little above the uncorrelated limit of $0.3\sqrt{1/9 - 1/225} = 0.098$. If the field is smooth over the plot ($\ell = 50$), spot and plot see nearly the same value. In between, at a correlation length comparable with the footprints, the spot follows local structure that the plot averages out, and the mismatch is largest: more than half the field's own standard deviation. A displacement of the spot inside the plot changes nothing for a rough field (every spot is as unrepresentative as every other) and matters more the smoother the field, because then position is all that distinguishes the two footprints. Two small spots four pixels apart are the worst comparison at every length. The term needs the spatial covariance of the quantity at scales between the two footprints. The product itself supplies it: the empirical variogram of the fluorescence map (Week 2.2) inside the plot, after subtracting the pixel noise, which is not spatial structure. It also needs the footprint of the reference (its field of view and height, and where it actually pointed), which is the part most often missing from field notes.

# %% [markdown]
# ## A6. How many independent comparisons?
#
# An LED validation: $P = 2$ panels, $L = 5$ drive levels, $O = 3$ overpasses, and each panel fills $m = 400$ pixels: 12 000 pixel values of the difference between retrieved and reference fluorescence. Write the difference for pixel $i$ of cell (panel, level, overpass) as
#
# $$D_{plo,i} = \underbrace{c_o}_{\text{overpass}} + \underbrace{e_{plo}}_{\text{cell}} + \underbrace{n_{plo,i}}_{\text{pixel}}, \qquad \sigma_o,\ \sigma_c = 0.08,\ \sigma_n = 0.73 .$$
#
# The cell term is everything that is the same for all pixels of one panel in one pass (the LED's own error, the illumination at that moment); the overpass term is the same for all cells of a pass (the band depth used for it). **There is no bias: the retrieval is right on average.**
#
# 1. Implement the variance of the grand mean.
# 2. Simulate 1000 campaigns, first with $\sigma_o = 0$ and then with $\sigma_o = 0.05$, and test "the mean difference is zero" at the 5 % level in three ways: a $t$-test over the 12 000 pixels; a $t$-test over the 30 cell means; a $t$-test over the 3 overpass means. Report how often each rejects.

# %%
P_, L_, O_, M_PIX = 2, 5, 3, 400
SIG_N, SIG_C = 0.73, 0.08

def variance_of_grand_mean(sig_n, sig_c, sig_o, P=P_, L=L_, O=O_, m=M_PIX):
    # >>> SOLUTION
    return sig_o**2 / O + sig_c**2 / (P * L * O) + sig_n**2 / (P * L * O * m)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def t_rejects(values, axis=-1):
    """Two-sided one-sample t-test of zero mean at the 5 % level, along one axis."""
    n = values.shape[axis]
    t = values.mean(axis) / (values.std(axis, ddof=1) / np.sqrt(n))
    return np.abs(t) > stats.t.ppf(0.975, n - 1)

results["a6"] = {}
for sig_o in (0.0, 0.05):
    rej, means = {"pixels": [], "cells": [], "overpasses": []}, []
    for _ in range(4):                                   # 4 x 250 campaigns, to keep the memory small
        D = (sig_o * rng.standard_normal((250, O_, 1, 1, 1)) + SIG_C * rng.standard_normal((250, O_, P_, L_, 1))
             + SIG_N * rng.standard_normal((250, O_, P_, L_, M_PIX)))
        # >>> SOLUTION
        cell = D.mean(axis=-1)
        rej["pixels"].append(t_rejects(D.reshape(250, -1)))
        rej["cells"].append(t_rejects(cell.reshape(250, -1)))
        rej["overpasses"].append(t_rejects(cell.mean(axis=(2, 3))))
        # === STUB
        #| cell = ...                      # TODO: the 30 cell means of each campaign, shape (250, O, P, L)
        #| rej["pixels"].append(...)       # TODO: t_rejects over all pixels
        #| rej["cells"].append(...)        # TODO: over the cell means
        #| rej["overpasses"].append(...)   # TODO: over the overpass means
        # <<< END
        means.append(cell.mean(axis=(1, 2, 3)))
    means = np.concatenate(means)
    var_mean = variance_of_grand_mean(SIG_N, SIG_C, sig_o)
    naive = np.sqrt((SIG_N**2 + SIG_C**2 + sig_o**2) / (P_ * L_ * O_ * M_PIX))
    row = dict(sd_mean=float(means.std()), sd_formula=float(np.sqrt(var_mean)), sd_naive=float(naive),
               n_eff_pixels=float((SIG_N**2 + SIG_C**2 + sig_o**2) / var_mean),
               **{f"reject_{k}": float(np.mean(np.concatenate(v))) for k, v in rej.items()})
    results["a6"][f"sig_o={sig_o}"] = row
    print(f"sigma_o = {sig_o}: sd of the grand mean {row['sd_mean']:.4f} (formula {row['sd_formula']:.4f};"
          f" pixel count would say {row['sd_naive']:.4f})")
    print(f"   false alarms at 5 %: pixels {row['reject_pixels']:.2f}, cells {row['reject_cells']:.2f},"
          f" overpasses {row['reject_overpasses']:.2f};   equivalent independent pixels: {row['n_eff_pixels']:.0f} of 12000")
results["a6"]["floor"] = dict(m400=float(np.sqrt(variance_of_grand_mean(SIG_N, SIG_C, 0.0))),
                              m40000=float(np.sqrt(variance_of_grand_mean(SIG_N, SIG_C, 0.0, m=40_000))),
                              limit=float(SIG_C / np.sqrt(P_ * L_ * O_)))
print(f"sd of the grand mean with 400 pixels per panel {results['a6']['floor']['m400']:.4f}, with 40 000"
      f" {results['a6']['floor']['m40000']:.4f}, limit {results['a6']['floor']['limit']:.4f}")

# %% [markdown]
# **Stop and explain.** What is the unit of analysis, and how does it depend on the question? What does a hundred times more pixels per panel buy?

# %% [markdown] solution
# **Answer.** The unit is the largest group within which the dominant error is shared. With only cell-level errors the 30 cell means are independent and identically distributed, the $t$-test over them is exact, and the pixel count is wrong: the pixels of one cell share $e_{plo}$, so the test over pixels declares a bias that is not there in 40 % of campaigns. The count of independent comparisons is panels × levels × overpasses. Pixels are not worthless: they determine how well each cell mean is known ($\sigma_n/\sqrt m = 0.0365$ here), but a hundred times more of them only moves the standard deviation of the grand mean from 0.016 to its floor of $\sigma_c/\sqrt{30} = 0.015$. Once an error is shared by a whole overpass, the cells of that overpass are no longer independent *for a question about the offset*, and even the test over cells gives false alarms in nearly 30 % of campaigns; the unit becomes the overpass, with three units and two degrees of freedom. For the *slope* of a dose–response line the overpass term cancels, because every overpass contains every level, and the cells remain the unit. So the count is at most panels × levels × overpasses, and it is smaller for any quantity that a shared error touches. The honest statement of a validation names the unit.

# %% [markdown]
# ## Part B — An LED dose–response and a zero-fluorescence target
#
# **Own data, about 1.5 h.** Two references whose fluorescence is known:
#
# - an **LED panel**: an active source whose radiance in the retrieval band is known from a characterisation, *with its own uncertainty*. Lit at several levels it gives a dose–response line, retrieved fluorescence against LED radiance, which should have slope 1;
# - a **zero-fluorescence target** (a grey panel, a road, bare soil): the retrieval should return 0.
#
# Week 1.6 showed that the retrieval's error is $\delta F = F\varepsilon_c + \tfrac{A+B}{2}\varepsilon_d$. Cumulative problem C1 of this week shows what that means for the line: its **intercept** is $G\,\varepsilon_d$, the differential mode amplified a hundredfold, and its **slope** is $1 + \varepsilon_c + \ldots$, the common mode. The zero target tests the intercept; only the LED tests the slope.
#
# ### The manifest entry this part reads
#
# If `dataset.yaml` has an `led_series` list, it is used; otherwise the series is simulated. One entry per panel, level and overpass:
#
# ```yaml
# led_series:
#   - panel: led_a               # any label
#     overpass: 1                # any label; entries with the same label share one pass over the panels
#     radiance: 1.50             # LED radiance in the retrieval band, mW m-2 nm-1 sr-1 (0 for "switched off")
#     u_radiance: 0.03           # standard uncertainty of that value that differs from entry to entry
#     u_rel_common: 0.03         # optional: relative uncertainty common to all entries (scale of the characterisation)
#     rho: 0.3867                # optional: signal ratio S_in/S_out of a non-fluorescent reference valid for this pass
#     roi: [10, 30, 20, 40]      # optional [y0, y1, x0, x1]; omit if the files are crops of the panel
#     frames:
#       in:  "led/o1/a_150/cam_in/*.tif"
#       out: "led/o1/a_150/cam_out/*.tif"
# ```
#
# Without `rho`, the switched-off entry (`radiance: 0`) of the same panel and overpass supplies it (that cell then retrieves zero by construction and tests nothing, so the intercept is no longer a test); failing that, the in-flight `reference` of Week 1.7. Dark levels and radiometric coefficients come from your `calibration` entries, as in Week 1.7. The retrieval is the one of Week 1.7 in signal form, $\hat F = c_\text{in}\,(S_\text{in} - \rho\,S_\text{out})/(1 - \rho\,c_\text{in}/c_\text{out})$.
#
# ### The simulation used when there is no `led_series`
#
# It is built with `uqcourse.simulator` and is a **teaching model with assumed values**: two panels with a background reflectance of 0.40, five levels (0 to 3), three overpasses, a crop of $20 \times 20$ pixels and one frame per cell. The LED adds the same radiance to both bands. Its reported radiance is 2 % too high at every level (one realisation of a characterisation with a common uncertainty of 3 %) and scatters by 2 % from cell to cell. The band depth at the three overpasses differs from the one the analyst uses by $+0.06$, $-0.02$ and $-0.05$ % (the sun moved after the reference panel was measured: Week 1.8). Cameras, exposure and noise are those of the stand-in.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
manifest = data.load_manifest()

LED_LEVELS = (0.0, 0.75, 1.5, 2.25, 3.0)
LED_SCALE_ERROR, LED_U_INDEP, LED_U_COMMON = 0.02, 0.02, 0.03
DEPTH_DRIFT = {1: 6e-4, 2: -2e-4, 3: -5e-4}             # relative error of the band depth at each overpass (assumed)
T_EXP = 0.002

def simulate_led_series(seed=2141):
    """LED cells in the form the manifest loader returns, plus the calibration the analyst would hold."""
    rng_led = np.random.default_rng(seed)
    scene = Scene(F=0.0)                                 # the panel background does not fluoresce
    cams = {"in": Camera(response=1.5e5, dark=100.0), "out": Camera(response=1.45e5, dark=104.0)}
    coef = {cam: 1.0 / (c.response * T_EXP) for cam, c in cams.items()}
    rho_nominal = scene.depth * coef["out"] / coef["in"]
    entries = []
    for overpass, drift in DEPTH_DRIFT.items():
        depth = scene.depth * (1 + drift)
        for panel in ("led_a", "led_b"):
            for level in LED_LEVELS:
                reported = level * (1 + LED_SCALE_ERROR) * (1 + LED_U_INDEP * rng_led.standard_normal())
                L = {"in": scene.r * depth * scene.E_out / np.pi + level, "out": scene.r * scene.E_out / np.pi + level}
                entries.append(dict(panel=panel, overpass=overpass, radiance=float(reported), u_radiance=LED_U_INDEP * level,
                                    u_rel_common=LED_U_COMMON, rho=rho_nominal,
                                    frames={cam: cams[cam].expose(L[cam], T_EXP, rng_led, (1, 20, 20)) for cam in cams}))
    return entries, dict(dark={cam: c.dark for cam, c in cams.items()}, coef=coef)

def load_led_series(manifest):
    """Read the `led_series` entries of a real manifest. Returns ([], None) if there are none."""
    series = manifest.get("led_series") or []
    if not series:
        return [], None
    root = Path(manifest["_root"])
    levels = data.load_calibration(manifest)
    top = {lv.camera: lv for lv in levels if lv.level == levels[-1].level}
    cal = dict(dark={cam: top[cam].dark_level() for cam in ("in", "out")})
    cal["coef"] = {cam: top[cam].radiance_ref / (top[cam].roi_means().mean() - cal["dark"][cam]) for cam in ("in", "out")}
    entries = []
    for e in series:
        roi = e.get("roi")
        sl = (slice(roi[0], roi[1]), slice(roi[2], roi[3])) if roi else (slice(None), slice(None))
        frames = {}
        for cam in ("in", "out"):
            paths = sorted(root.glob(e["frames"][cam]))
            if not paths:
                raise FileNotFoundError(f"led_series: no files match {root / e['frames'][cam]}")
            frames[cam] = np.stack([data.read_tif(p)[0] for p in paths])[(slice(None),) + sl]
        entries.append(dict(panel=str(e.get("panel", "panel")), overpass=e.get("overpass", 1), radiance=float(e["radiance"]),
                            u_radiance=float(e.get("u_radiance", 0.0)), u_rel_common=float(e.get("u_rel_common", 0.0)),
                            rho=e.get("rho"), frames=frames))
    return entries, cal

led_entries, led_cal = load_led_series(manifest)
led_simulated = not led_entries
if led_simulated:
    led_entries, led_cal = simulate_led_series()
print(f"LED series: {'SIMULATED (no led_series in the manifest)' if led_simulated else 'from your manifest'};"
      f" {len(led_entries)} cells")

# %% [markdown]
# **B1. Cells, not pixels.** For each cell compute the per-pixel retrieval from the frame-mean signals, its mean $\hat F$ over the pixels and the standard uncertainty of that mean from the scatter between pixels. Keep the per-pixel values for one comparison below.

# %%
def signal_ratio_for(entry, entries, cal):
    """The non-fluorescent signal ratio to use for one LED cell: its own `rho`, else the switched-off cell, else the flight reference."""
    if entry.get("rho") is not None:
        return float(entry["rho"])
    off = [e for e in entries if e["panel"] == entry["panel"] and e["overpass"] == entry["overpass"] and e["radiance"] == 0.0]
    if off:
        return float((off[0]["frames"]["in"].mean() - cal["dark"]["in"]) / (off[0]["frames"]["out"].mean() - cal["dark"]["out"]))
    ref = data.load_reference_frames()
    if ref:
        return float((ref["frames"]["in"][(slice(None),) + ref["roi"]].mean() - cal["dark"]["in"])
                     / (ref["frames"]["out"][(slice(None),) + ref["roi"]].mean() - cal["dark"]["out"]))
    raise ValueError("led_series: give `rho`, a switched-off entry, or a flight `reference`")

def retrieve_cell(entry, entries, cal):
    """Per-pixel fluorescence of one cell, from frame-mean, dark-corrected signals."""
    # >>> SOLUTION
    rho = signal_ratio_for(entry, entries, cal)
    S_in = entry["frames"]["in"].mean(axis=0) - cal["dark"]["in"]
    S_out = entry["frames"]["out"].mean(axis=0) - cal["dark"]["out"]
    return cal["coef"]["in"] * (S_in - rho * S_out) / (1 - rho * cal["coef"]["in"] / cal["coef"]["out"])
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

cells = []
for e in led_entries:
    F_pix = retrieve_cell(e, led_entries, led_cal)
    cells.append(dict(panel=e["panel"], overpass=e["overpass"], x=e["radiance"], ux=e["u_radiance"], u_common=e["u_rel_common"] * e["radiance"],
                      F=float(F_pix.mean()), u_noise=float(F_pix.std(ddof=1) / np.sqrt(F_pix.size)), u_pixel=float(F_pix.std(ddof=1)),
                      n_pix=int(F_pix.size), F_pix=F_pix.ravel()))
xs, uxs, Fs, us = (np.array([c[k] for c in cells]) for k in ("x", "ux", "F", "u_noise"))
ucs = np.array([c["u_common"] for c in cells])
ovs = np.array([str(c["overpass"]) for c in cells])
n_pixels = int(sum(c["n_pix"] for c in cells))
own_led = dict(simulated=bool(led_simulated), n_cells=len(cells), n_pixels=n_pixels,
               n_panels=len({c["panel"] for c in cells}), n_overpasses=len(set(ovs)),
               u_pixel=float(np.mean([c["u_pixel"] for c in cells])), u_noise_cell=float(us.mean()))
own_led["levels_per_panel_and_pass"] = len(cells) / (own_led["n_panels"] * own_led["n_overpasses"])
print(f"{own_led['n_panels']} panels x {own_led['levels_per_panel_and_pass']:g} levels x {own_led['n_overpasses']} overpasses ="
      f" {len(cells)} cells, {n_pixels} pixels;"
      f" per-pixel scatter {own_led['u_pixel']:.3f}, noise of a cell mean {own_led['u_noise_cell']:.4f}")

# %% [markdown]
# **B2. The dose–response line.** Fit retrieved fluorescence against reported LED radiance:
#
# 1. weighted least squares with the pixel noise only (the LED taken as exact);
# 2. York with the LED's entry-to-entry uncertainty in $x$;
# 3. York for each overpass separately. Combine the slopes by their weighted mean. Take the mean of the intercepts, and its standard uncertainty from their **scatter between overpasses**;
# 4. add the LED's common relative uncertainty to the slope: it is not noise in the regressor and no fit can see it.

# %%
fit_wls = wls(xs, Fs, us)
# >>> SOLUTION
fit_york = york(xs, Fs, uxs, us)
per_pass = {ov: york(xs[ovs == ov], Fs[ovs == ov], uxs[ovs == ov], us[ovs == ov]) for ov in sorted(set(ovs))}
b_o, sb_o = np.array([f["b"] for f in per_pass.values()]), np.array([f["sb"] for f in per_pass.values()])
a_o, sa_o = np.array([f["a"] for f in per_pass.values()]), np.array([f["sa"] for f in per_pass.values()])
slope = float(np.sum(b_o / sb_o**2) / np.sum(1 / sb_o**2))
u_slope_fit = float(np.sum(1 / sb_o**2) ** -0.5)
u_rel_common = float(np.max([e["u_rel_common"] for e in led_entries]))
u_slope_total = float(np.hypot(u_slope_fit, slope * u_rel_common))
intercept = float(a_o.mean())
sd_between = float(a_o.std(ddof=1)) if len(a_o) > 1 else float("nan")
u_intercept = sd_between / np.sqrt(len(a_o)) if len(a_o) > 1 else float(sa_o[0])
# === STUB
#| fit_york = ...         # TODO: York over all cells
#| per_pass = ...         # TODO: {overpass label: York fit of that overpass}
#| slope = ...            # TODO: weighted mean of the per-overpass slopes
#| u_slope_fit = ...      # TODO: its standard uncertainty from the fits
#| u_rel_common = ...     # TODO: the LED's common relative uncertainty
#| u_slope_total = ...    # TODO: both combined
#| a_o, sa_o = ...        # TODO: per-overpass intercepts and their stated uncertainties
#| intercept = ...        # TODO: mean intercept
#| sd_between = ...       # TODO: standard deviation of the intercepts between overpasses
#| u_intercept = ...      # TODO: standard uncertainty of the mean intercept from that scatter
# <<< END
n_o = len(a_o)
t_o = float(stats.t.ppf(0.975, n_o - 1)) if n_o > 1 else float("nan")
own_led.update(wls=dict(b=fit_wls["b"], sb=fit_wls["sb"], a=fit_wls["a"], sa=fit_wls["sa"]),
               york_all=dict(b=fit_york["b"], sb=fit_york["sb"], a=fit_york["a"], sa=fit_york["sa"], S_reduced=fit_york["S"] / (len(cells) - 2)),
               per_pass={ov: dict(a=f["a"], sa=f["sa"], b=f["b"], sb=f["sb"], S_reduced=f["S"] / max(int(np.sum(ovs == ov)) - 2, 1))
                         for ov, f in per_pass.items()},
               slope=slope, u_slope_fit=u_slope_fit, u_rel_common=u_rel_common, u_slope_total=u_slope_total,
               zeta_slope_fit_only=(slope - 1) / u_slope_fit, zeta_slope=(slope - 1) / u_slope_total,
               intercept=intercept, sd_between_passes=sd_between, u_intercept=float(u_intercept),
               mean_sa_per_pass=float(sa_o.mean()), t_quantile=t_o)
print(f"WLS, LED exact:   slope {fit_wls['b']:.4f} +- {fit_wls['sb']:.4f}   intercept {fit_wls['a']:+.4f} +- {fit_wls['sa']:.4f}")
print(f"York, all cells:  slope {fit_york['b']:.4f} +- {fit_york['sb']:.4f}   intercept {fit_york['a']:+.4f} +- {fit_york['sa']:.4f}"
      f"   S/(n-2) = {own_led['york_all']['S_reduced']:.2f}")
for ov, f in per_pass.items():
    print(f"  overpass {ov}:     slope {f['b']:.4f} +- {f['sb']:.4f}   intercept {f['a']:+.4f} +- {f['sa']:.4f}"
          f"   S/(n-2) = {own_led['per_pass'][ov]['S_reduced']:.2f}")
print(f"slope {slope:.4f} +- {u_slope_fit:.4f} (fit) +- {slope * u_rel_common:.4f} (LED scale) = +- {u_slope_total:.4f};"
      f" (slope - 1)/u = {own_led['zeta_slope']:+.2f}, or {own_led['zeta_slope_fit_only']:+.2f} if the LED scale is forgotten")
print(f"intercept {intercept:+.4f}; scatter between the {n_o} overpasses {sd_between:.4f} (each fit states {sa_o.mean():.4f});"
      f" standard uncertainty of the mean {u_intercept:.4f}, 95 % half-width {t_o * u_intercept:.3f} with {n_o - 1} degrees of freedom")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for ov in sorted(set(ovs)):
    sel = ovs == ov
    ax[0].errorbar(xs[sel], Fs[sel], xerr=uxs[sel], yerr=us[sel], fmt="o", ms=3, label=f"overpass {ov}")
    ax[1].errorbar(xs[sel], Fs[sel] - xs[sel], yerr=us[sel], fmt="o", ms=3)
ax[0].plot([0, xs.max()], [0, xs.max()], "k", lw=0.6); ax[0].set_xlabel("LED radiance (reported)"); ax[0].set_ylabel("retrieved F"); ax[0].legend(fontsize=8)
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("LED radiance (reported)"); ax[1].set_ylabel("retrieved minus reported")
plt.tight_layout(); plt.show()

# %% [markdown]
# **B3. ζ at three levels.** Compute ζ of retrieved minus reported fluorescence
#
# 1. per **pixel**, with the per-pixel noise as the only uncertainty;
# 2. per **cell**, with the noise of the cell mean as the only uncertainty;
# 3. per **cell**, with the full budget of one comparison: noise, the LED's entry-to-entry and common uncertainty, and the overpass term estimated in B2 from the scatter of the intercepts.

# %%
# >>> SOLUTION
zeta_pixel = np.concatenate([(c["F_pix"] - c["x"]) / c["u_pixel"] for c in cells])
zeta_cell_noise = (Fs - xs) / us
u_pass = float(np.sqrt(max(sd_between**2 - np.mean(sa_o**2), 0.0))) if n_o > 1 else 0.0
zeta_cell_full = (Fs - xs) / np.sqrt(us**2 + uxs**2 + ucs**2 + u_pass**2)
# === STUB
#| zeta_pixel = ...        # TODO: one value per pixel
#| zeta_cell_noise = ...   # TODO: one value per cell, noise only
#| u_pass = ...            # TODO: overpass term: between-overpass variance of the intercepts minus what the fits explain
#| zeta_cell_full = ...    # TODO: one value per cell, full budget
# <<< END
own_led.update(zeta_pixel_sd=float(zeta_pixel.std()), zeta_pixel_mean=float(zeta_pixel.mean()),
               zeta_pixel_mean_in_se=float(zeta_pixel.mean() * np.sqrt(zeta_pixel.size)),
               zeta_cell_noise_sd=float(np.sqrt(np.mean(zeta_cell_noise**2))), zeta_cell_full_sd=float(np.sqrt(np.mean(zeta_cell_full**2))),
               u_pass=u_pass, frac_en_cell_full=float(np.mean(np.abs(zeta_cell_full) <= 2)))
print(f"per pixel ({zeta_pixel.size} values), noise only:  sd {own_led['zeta_pixel_sd']:.3f}, mean {own_led['zeta_pixel_mean']:+.4f}"
      f" = {own_led['zeta_pixel_mean_in_se']:+.1f} of its naive standard error")
print(f"per cell ({len(cells)} values), noise only:       rms {own_led['zeta_cell_noise_sd']:.2f}")
print(f"per cell ({len(cells)} values), full budget:      rms {own_led['zeta_cell_full_sd']:.2f}   (overpass term {u_pass:.3f});"
      f" |E_n| <= 1 in {own_led['frac_en_cell_full']:.0%}")
fig, ax = plt.subplots(1, 3, figsize=(11, 2.6))
for a, z, title in zip(ax, (zeta_pixel, zeta_cell_noise, zeta_cell_full), ("per pixel, noise only", "per cell, noise only", "per cell, full budget")):
    lim = max(4.0, float(np.abs(z).max()) * 1.05)
    a.hist(z, bins=np.linspace(-lim, lim, 41 if z.size > 100 else 15), density=True, color="0.7")
    g = np.linspace(-lim, lim, 201); a.plot(g, stats.norm.pdf(g), "k", lw=0.8); a.set_title(title, fontsize=9); a.set_xlabel("zeta")
plt.tight_layout(); plt.show()
results["own_led"] = own_led

# %% [markdown]
# **Stop and explain.** The per-pixel histogram is an almost perfect standard normal. The per-cell histogram with the same uncertainty source is several times too wide. Both are computed from the same data. Which one is the validation, and what did the other one test?

# %% [markdown] solution
# **Answer.** One pixel's noise is about 0.64; the errors that a validation is after (the LED's own error, the band depth of the pass) are a few hundredths. Per pixel they add about one percent to the variance, and the histogram cannot show them: it tests the *noise model of a pixel*, which was already known from Week 1.5, twelve thousand times. Averaging over the 400 pixels of a cell reduces the noise twenty-fold and leaves everything shared by the cell untouched, so at cell level the same errors are two to three times the stated uncertainty. The validation has 30 comparisons, not 12 000; for the intercept it has three. The one pixel-level number that does see the problem is the mean of ζ, which is many naive standard errors from zero, and that is the same statement again: the naive standard error counted pixels. The full budget brings the cell-level scores back to unit width, but note how it was obtained: the overpass term was *estimated from these data*, from three overpasses, so its agreement with the histogram is partly by construction. It becomes a test only when the term is predicted beforehand, from the sun's motion and the time since the reference (Week 1.8), and then compared.

# %% [markdown]
# **B4. The zero-fluorescence target.** The flight of Week 1.7 contains frames of a grey, non-fluorescent reference that fills the field of view; the true fluorescence is 0 in every pixel. The signal ratio $\rho$ differs from pixel to pixel (the filters shift with the angle of incidence).
#
# Split the frames: the first half builds the ratio map, the second half is the test. Retrieve $F$ on the **mean** of the test frames and compute the per-pixel ζ against 0 with three ratio maps:
#
# 1. one ratio for the whole frame, from the image centre;
# 2. the raw per-pixel ratio of the build frames;
# 3. a polynomial surface fitted to it (degree 6, the choice of Week 1.7).
#
# The uncertainty of the test mean comes from the scatter between frames, pooled over pixels and scaled with the signal (shot-noise limited: an **assumption**; replace it with your photon-transfer curve of Week 1.5). For the raw map, compute ζ twice: with the test noise only, and with the noise of the map added.

# %%
def fit_surface(z, degree=6):
    """Least-squares polynomial surface of total degree `degree` in normalised pixel coordinates (Week 1.7)."""
    ny, nx = z.shape
    yy, xx = np.mgrid[-1:1:ny * 1j, -1:1:nx * 1j]
    A = np.stack([(xx**i * yy**j).ravel() for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1)
    coef_, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
    return (A @ coef_).reshape(z.shape)

ref = data.load_reference_frames()
own_zero = dict(has_reference=bool(ref), enough_frames=False)
if ref and min(len(v) for v in ref["frames"].values()) >= 4:
    own_zero["enough_frames"] = True
    levels = data.load_calibration()
    top = {lv.camera: lv for lv in levels if lv.level == levels[-1].level}
    dark = {cam: top[cam].dark_level() for cam in ("in", "out")}
    coef = {cam: top[cam].radiance_ref / (top[cam].roi_means().mean() - dark[cam]) for cam in ("in", "out")}
    S = {cam: ref["frames"][cam][(slice(None),) + ref["roi"]].astype(float) - dark[cam] for cam in ("in", "out")}
    n_half = len(S["in"]) // 2
    build = {cam: S[cam][:n_half] for cam in S}
    test = {cam: S[cam][n_half:2 * n_half] for cam in S}
    # noise variance of one frame per pixel: pooled temporal variance, scaled with the signal
    var1 = {cam: S[cam].var(axis=0, ddof=1).mean() * S[cam].mean(axis=0) / S[cam].mean() for cam in S}
    k_gain = coef["in"] / coef["out"]

    def F_and_u(rho, extra_var_rho=0.0):
        """Retrieval on the test mean and its standard uncertainty; `extra_var_rho` adds the variance of the ratio map."""
        # >>> SOLUTION
        m_in, m_out = test["in"].mean(axis=0), test["out"].mean(axis=0)
        F = coef["in"] * (m_in - rho * m_out) / (1 - rho * k_gain)
        var = coef["in"] ** 2 * (var1["in"] / n_half + rho**2 * var1["out"] / n_half + m_out**2 * extra_var_rho) / (1 - rho * k_gain) ** 2
        return F, np.sqrt(var)
        # === STUB
        #| raise NotImplementedError("TODO")
        # <<< END

    b_in, b_out = build["in"].mean(axis=0), build["out"].mean(axis=0)
    rho_raw = b_in / b_out
    var_rho_raw = rho_raw**2 * (var1["in"] / n_half / b_in**2 + var1["out"] / n_half / b_out**2)
    cy, cx = rho_raw.shape[0] // 2, rho_raw.shape[1] // 2
    rho_centre = np.full_like(rho_raw, rho_raw[cy - 4:cy + 4, cx - 4:cx + 4].mean())
    rho_fit = fit_surface(rho_raw)
    variants = {"one ratio for the frame": F_and_u(rho_centre), "raw map, test noise only": F_and_u(rho_raw),
                "raw map, map noise included": F_and_u(rho_raw, var_rho_raw), "fitted map": F_and_u(rho_fit)}
    own_zero.update(n_build=int(n_half), n_test=int(n_half), n_pixels=int(rho_raw.size), u_pixel=float(np.median(variants["fitted map"][1])))
    print(f"{n_half} frames build the map, {n_half} test it; {rho_raw.size} pixels; uncertainty of one pixel of the test mean"
          f" {own_zero['u_pixel']:.3f}")
    print(f"{'ratio map':30s} {'mean F':>8s} {'sd zeta':>8s} {'|E_n| <= 1':>11s} {'mean zeta x sqrt(n)':>20s}")
    fig, ax = plt.subplots(1, 4, figsize=(14, 2.6))
    for a, (name, (F, u)) in zip(ax, variants.items()):
        z = (F / u).ravel()
        key = name.replace(",", "").replace(" ", "_")
        own_zero[key] = dict(mean_F=float(F.mean()), zeta_sd=float(z.std()), frac_en=float(np.mean(np.abs(z) <= 2)),
                             mean_zeta_scaled=float(z.mean() * np.sqrt(z.size)))
        print(f"{name:30s} {F.mean():8.3f} {z.std():8.3f} {own_zero[key]['frac_en']:11.3f} {own_zero[key]['mean_zeta_scaled']:20.2f}")
        lim = max(4.0, min(float(np.abs(z).max()), 40.0))
        a.hist(z, bins=np.linspace(-lim, lim, 61), density=True, color="0.7")
        g = np.linspace(-lim, lim, 401); a.plot(g, stats.norm.pdf(g), "k", lw=0.8); a.set_title(name, fontsize=9); a.set_xlabel("zeta")
    plt.tight_layout(); plt.show()
else:
    print("no in-flight reference with at least four frames in the manifest: B4 skipped")
results["own_zero"] = own_zero
results["standin"] = data.using_standin()

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - What is the uncertainty of your LED's radiance in the retrieval band, and which part of it is common to all levels and all days? Who characterised it, against what, and is that reference also the one your cameras were calibrated against?
# - Does the LED emit the same radiance in both bands, and the same radiance into the viewing directions of all pixels that see it?
# - How many panels, levels and overpasses do you have, and which errors are shared by a level, by a panel, by an overpass, by a day?
# - What is your zero-fluorescence target, how bright is it compared with vegetation in the two bands, and how do you know it does not fluoresce?
# - Where, in your campaign, is a footprint mismatch between a reference and the product, and what do you know about the field's variability at that scale?

# %% [markdown] solution
# **Pointers.** *LED.* With the simulated series the slope is 0.97 with a fit uncertainty below 0.01: taken alone, a departure from 1 of four standard uncertainties. It is the LED's own scale error, and with the common 3 % in the budget the slope is compatible with 1. A dose–response line therefore tests the retrieval's gain no better than the LED's scale is known, and if the LED was characterised with the spectrometer that calibrated the cameras, the shared part of the scale cancels from the comparison and is not tested at all (the narrow histogram of A1). The fit uncertainty of the slope counts cells; a level-specific characterisation error that repeats at every overpass would reduce the count to panels × levels. *Zero target and intercept.* The intercepts of the three overpasses scatter by more than twice what each fit states (0.049 against 0.019): the overpass is the unit for the offset, three overpasses give two degrees of freedom, and the 95 % half-width uses $t = 4.30$. The offset is the differential mode amplified by $G = rE_\text{in}/(\pi(1 - d))$, which is proportional to the brightness of the target: a black panel passes the zero test whatever the differential error, so the target should be about as bright as vegetation in these bands. *ζ on the reference.* With the stand-in: one ratio for the frame gives ζ with a standard deviation of several units (a missing term: the band depth is per pixel); the raw map with test noise only gives $\sqrt2$, because the map's own noise is as large as the noise of the test mean, and 1 once it is budgeted; the fitted map gives 1. The last column is the effective-sample-size check: if the mean of ζ times $\sqrt n$ is far outside $\pm2$, the pixels share an error. On real data expect that, and find out what is shared before reporting $n$. *Footprints.* The point spectrometer's field of view and height give its spot; the variogram of your own fluorescence map gives the field's covariance at that scale; A5 turns both into the term.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
