# %% [markdown]
# # Lab 3.2 — Errors in variables and data-centric uncertainty
#
# **Practice, 6.5 h.** Part A: attenuation when a model is fitted to noisy inputs; two small networks that learn the FLD mapping, one from clean and one from noisy radiances; the Semester 1 budget fed into a network by Jacobian propagation and by sampling; where first-order propagation through a network fails; planted label noise and its detection; a missing input as an input with a covariance. Part B: the budget of your own instrument as the input covariance of a network.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=3.2` marks it.
#
# Everything in Part A is a **teaching model**: synthetic scenes drawn from the simulator of Semester 1, small networks trained on them, and the effects table of Week 1.6 with its assumed sizes.

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import stats

from uqcourse import data
from uqcourse.labs import save_results
from uqcourse.simulator import Scene

torch.set_num_threads(1)                       # CPU only, one thread: reproducible and polite
torch.set_default_dtype(torch.float64)         # the retrieval is a small difference of large terms
rng = np.random.default_rng(32)
np.set_printoptions(precision=4, suppress=True)
results = {}

scene = Scene()
L_IN, L_OUT, E_IN, E_OUT = scene.inputs()
DEPTH = scene.depth
X0 = np.array([L_IN, L_OUT])                   # the default scene: (62.6155, 154.2887)
G = np.array([E_IN, E_OUT]) / np.pi            # radiance per unit reflectance in each band
BETA = np.array([1.0, -DEPTH]) / (1 - DEPTH)   # the FLD as a linear map: F = BETA @ (L_in, L_out)
print(f"FLD coefficients {BETA};  A = {BETA[0] * L_IN:.2f}, B = {-BETA[1] * L_OUT:.2f}, A - B = {BETA @ X0:.3f} = F")

# %% [markdown]
# ## A1. Attenuation in linear regression
#
# A retrieval is to be **learned** from examples: pairs of band radiances $\mathbf x = (L_\text{in}, L_\text{out})$ and a reference value of $F$. The population of scenes has reflectance $r \sim U(0.30, 0.50)$ and fluorescence $F \sim U(0, 3)$, so the true radiances are $\boldsymbol\xi = r\,\mathbf g + F\,\mathbf 1$ with $\mathbf g = (E_\text{in}, E_\text{out})/\pi$. The relation between true radiances and $F$ is exactly linear, $F = \boldsymbol\beta^\top\boldsymbol\xi$ with $\boldsymbol\beta = (1, -d)/(1 - d) = (1.667, -0.667)$.
#
# The training radiances are single pixels and carry the noise of Week 1.6: 0.5 % of the default scene's radiances, independent in the two bands, $\mathbf x = \boldsymbol\xi + \boldsymbol\delta$, $\boldsymbol\delta \sim \mathcal N(0, \Sigma_\delta)$. The reference values of $F$ are exact.
#
# The notes derive the limit of least squares on noisy inputs,
#
# $$\hat{\boldsymbol\beta} \to \Lambda\boldsymbol\beta, \qquad \Lambda = (\Sigma_\xi + \Sigma_\delta)^{-1}\Sigma_\xi ,$$
#
# and the moment correction $\hat{\boldsymbol\beta}_\text{corr} = (S_{xx} - \Sigma_\delta)^{-1}\mathbf s_{xy}$.
#
# 1. Implement the reliability matrix $\Lambda$ and the corrected estimator.
# 2. Fit least squares with intercept to 200 000 noisy examples. Compare the slopes with $\Lambda\boldsymbol\beta$ and with $\boldsymbol\beta$.
# 3. Compute the fitted model's response to a unit change of $F$ at fixed reflectance, $\hat{\boldsymbol\beta}^\top\mathbf 1$ (the truth is 1), and to a unit change of reflectance at fixed $F$, $\hat{\boldsymbol\beta}^\top\mathbf g$ (the truth is 0).

# %%
R_RANGE, F_RANGE = (0.30, 0.50), (0.0, 3.0)
U_NOISE = 0.005
SD_NOISE = U_NOISE * X0                        # additive noise of one pixel: (0.313, 0.771)
S_DELTA = np.diag(SD_NOISE**2)
VAR_R, VAR_F = (R_RANGE[1] - R_RANGE[0]) ** 2 / 12, (F_RANGE[1] - F_RANGE[0]) ** 2 / 12
S_XI = VAR_R * np.outer(G, G) + VAR_F * np.ones((2, 2))       # covariance of the true radiances over the population

def population(n, rng, r_range=R_RANGE, f_range=F_RANGE, g=G):
    """True radiances (n, 2) and fluorescence (n,) of n scenes."""
    r, F = rng.uniform(*r_range, n), rng.uniform(*f_range, n)
    return np.outer(r, g) + F[:, None], F

def ols(x, y):
    """Least squares with intercept. Returns (intercept, slopes)."""
    coef = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    return coef[0], coef[1:]

def reliability_matrix(S_xi, S_delta):
    """Lambda such that least squares on noisy inputs converges to Lambda @ beta."""
    # >>> SOLUTION
    return np.linalg.solve(S_xi + S_delta, S_xi)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def eiv_corrected(x, y, S_delta):
    """Moment-corrected slopes (S_xx - S_delta)^{-1} s_xy and the matching intercept."""
    # >>> SOLUTION
    S_xx = np.cov(x.T)
    s_xy = ((x - x.mean(0)) * (y - y.mean())[:, None]).sum(0) / (len(y) - 1)
    b = np.linalg.solve(S_xx - S_delta, s_xy)
    return y.mean() - x.mean(0) @ b, b
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

xi_tr, F_tr = population(200_000, rng)
x_tr = xi_tr + SD_NOISE * rng.standard_normal(xi_tr.shape)
LAM = reliability_matrix(S_XI, S_DELTA)
b_limit = LAM @ BETA
a_ols, b_ols = ols(x_tr, F_tr)
a_cor, b_cor = eiv_corrected(x_tr, F_tr, S_DELTA)
sigma_F = float(np.sqrt(BETA @ S_DELTA @ BETA))               # the pixel noise expressed in F: 0.733, as in Week 1.6
eig_xi = np.linalg.eigvalsh(S_XI)
results["a1"] = dict(
    corr_xi=float(S_XI[0, 1] / np.sqrt(S_XI[0, 0] * S_XI[1, 1])), eig_ratio=float(eig_xi[1] / eig_xi[0]),
    lam=LAM.tolist(), beta_limit=b_limit.tolist(), beta_ols=b_ols.tolist(), beta_corrected=b_cor.tolist(),
    response_F=float(b_ols.sum()), response_F_limit=float(b_limit.sum()), response_r=float(b_ols @ G),
    sigma_F=sigma_F, lam_scalar=float(VAR_F / (VAR_F + sigma_F**2)))
print(f"true radiances over the population: correlation {results['a1']['corr_xi']:.4f}, ratio of principal variances {results['a1']['eig_ratio']:.0f}")
print(f"noise of one pixel expressed in F: {sigma_F:.4f};  population sd of F: {np.sqrt(VAR_F):.4f}")
print(f"true coefficients        {BETA}")
print(f"least squares, noisy x   {b_ols}   limit Lambda beta {b_limit}")
print(f"moment-corrected         {b_cor}")
print(f"response to a unit change of F: {b_ols.sum():.4f} (limit {b_limit.sum():.4f}; scalar estimate"
      f" var F / (var F + sigma_F^2) = {results['a1']['lam_scalar']:.4f}); to a unit change of reflectance: {b_ols @ G:+.3f}")

# %% [markdown]
# **Is the attenuated model wrong?** It minimises the squared error on pixels as noisy as the training pixels. Deploy both models on inputs that are means of $N$ pixels (noise $\Sigma_\delta/N$) and compare their root-mean-square errors, by simulation and with
#
# $$\text{RMSE}^2_\text{fit}(N) = (\mathbf b - \boldsymbol\beta)^\top\Sigma_\xi(\mathbf b - \boldsymbol\beta) + \frac{\mathbf b^\top\Sigma_\delta\mathbf b}{N}, \qquad \text{RMSE}^2_\text{FLD}(N) = \frac{\boldsymbol\beta^\top\Sigma_\delta\boldsymbol\beta}{N} .$$
#
# Find the $N$ beyond which the model fitted to noisy pixels is the worse of the two.

# %%
def rmse_formula(b, n_avg):
    """Root-mean-square error of the linear model with slopes b on means of n_avg pixels (formula above)."""
    # >>> SOLUTION
    return float(np.sqrt((b - BETA) @ S_XI @ (b - BETA) + b @ S_DELTA @ b / n_avg))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

xi_te, F_te = population(100_000, rng)
z_te = rng.standard_normal(xi_te.shape)
results["a1"]["rmse"] = {}
print(f"{'N':>4s} {'fit to noisy pixels':>20s} {'formula':>8s} {'FLD':>8s} {'formula':>8s}")
for n_avg in (1, 2, 3, 4, 10, 100):
    x_te = xi_te + SD_NOISE / np.sqrt(n_avg) * z_te
    sim_fit = float(np.sqrt(np.mean((a_ols + x_te @ b_ols - F_te) ** 2)))
    sim_fld = float(np.sqrt(np.mean((x_te @ BETA - F_te) ** 2)))
    results["a1"]["rmse"][str(n_avg)] = dict(fit=sim_fit, fit_formula=rmse_formula(b_limit, n_avg), fld=sim_fld, fld_formula=rmse_formula(BETA, n_avg))
    print(f"{n_avg:4d} {sim_fit:20.4f} {rmse_formula(b_limit, n_avg):8.4f} {sim_fld:8.4f} {rmse_formula(BETA, n_avg):8.4f}")
# >>> SOLUTION
n_cross = float((BETA @ S_DELTA @ BETA - b_limit @ S_DELTA @ b_limit) / ((b_limit - BETA) @ S_XI @ (b_limit - BETA)))
# === STUB
#| n_cross = ...   # TODO: the N at which the two formulas are equal
# <<< END
results["a1"]["n_cross"] = n_cross
results["a1"]["rmse_floor"] = float(np.sqrt((b_limit - BETA) @ S_XI @ (b_limit - BETA)))
print(f"the two are equal at N = {n_cross:.2f}; the fit to noisy pixels never gets below {results['a1']['rmse_floor']:.3f}")

# %% [markdown]
# **Stop and explain.** The fitted coefficients are 42 % too small, and yet the fitted model beats the exact formula on single pixels. Reconcile the two statements. Then say what the fitted model does to a map in which the fluorescence of a stressed patch is lower by 1.0.

# %% [markdown] solution
# **Answer.** Least squares estimates the best linear *predictor* of $F$ from the noisy radiances, which is the conditional expectation when everything is Gaussian: it knows that an extreme value of $\boldsymbol\beta^\top\mathbf x$ is more likely noise than signal, and shrinks it towards the population mean by the factor $\lambda = 0.58$. That is the right thing to do for the mean squared error at the training noise level (0.56 against 0.73), and it is the partial pooling of Week 1.10. It is the wrong thing in three respects. (1) The coefficients are not the physical relation, so they do not transfer to another noise level: on means of three or more pixels the exact formula is better, and the fitted model never gets below 0.36, whatever the averaging. (2) The shrinkage target is the mean of the *training* population; in another field it pulls towards the wrong value. (3) Contrasts are compressed: a patch that is lower by 1.0 appears lower by 0.58, and the model responds to reflectance as well (about 0.4 per unit of $r$, that is 0.04 for a reflectance step of 0.1), so a reflectance pattern leaks into the fluorescence map. The model is a good predictor and a biased measurement. The moment correction recovers $\boldsymbol\beta$ because $\Sigma_\delta$ is known, which is the content of a measurement budget.

# %% [markdown]
# ## A2. Two networks and their Jacobians
#
# Now small networks (two inputs, two hidden tanh layers, one output) in place of the straight line:
#
# - `net_clean` is trained on **true** radiances from the simulator, as one trains an emulator of a retrieval. Its training design is deliberately wider than the population: $r \in [0.25, 0.55]$ and $F \in [-3, 6]$, four noise standard deviations beyond the physical range of $F$ on each side, so that noisy pixels of the population still fall inside it. (Negative fluorescence is unphysical; an emulator has to be right wherever its inputs can land.)
# - `net_noisy` is trained on **single noisy pixels** of the population with their reference values, as one trains on field data. It is narrower (16 units) and sees more examples (40 000), because its targets are noisy and a wide network would fit that noise.
#
# **Whitening.** Over the population the two radiances are correlated to 0.998, and the information about $F$ sits in the direction of small variance: the same structure that makes the FLD a small difference of large terms makes the regression badly conditioned (the variances along the two principal directions are in the ratio 1:2400). Gradient descent does not resolve that direction in any reasonable time, so the network's first layer is a fixed whitening transform computed from its training inputs. The Jacobians below are with respect to the **raw radiances**: automatic differentiation goes through the whitening.
#
# The network and its training loop are given. Write the two Jacobian functions:
# - `jacobian_at(net, x)`: for one input, with `torch.autograd.functional.jacobian`;
# - `batch_jacobian(net, X)`: for many inputs at once. The output for row $i$ depends only on row $i$ of the input, so the gradient of the **sum** of the outputs with respect to the whole input array holds one Jacobian per row, at the cost of one backward pass.

# %%
class FLDNet(torch.nn.Module):
    """Fixed whitening of the two radiances (from the training inputs), then a 2-width-width-1 tanh network."""

    def __init__(self, x, y, width):
        super().__init__()
        mu = x.mean(0)
        w, V = np.linalg.eigh(np.cov((x - mu).T))
        self.register_buffer("mu", torch.tensor(mu))
        self.register_buffer("W", torch.tensor((V / np.sqrt(w)).T))       # rows: principal directions, scaled to unit variance
        self.register_buffer("y_mean", torch.tensor(float(y.mean())))
        self.register_buffer("y_sd", torch.tensor(float(y.std())))
        self.body = torch.nn.Sequential(torch.nn.Linear(2, width), torch.nn.Tanh(), torch.nn.Linear(width, width),
                                        torch.nn.Tanh(), torch.nn.Linear(width, 1))

    def whiten(self, x):
        return (x - self.mu) @ self.W.T

    def forward(self, x):
        return self.y_mean + self.y_sd * self.body(self.whiten(x)).squeeze(-1)


def train_net(x, y, seed, steps=1500, lr=1e-2, width=32):
    """Full-batch Adam with a cosine schedule on the mean squared error. Deterministic for a given seed."""
    torch.manual_seed(seed)
    net = FLDNet(x, y, width)
    xt, yt = torch.tensor(x), torch.tensor(y)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((net(xt) - yt) ** 2)
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()

def predict(net, x):
    """Network output for inputs of shape (..., 2), evaluated in chunks to keep the memory small."""
    x = np.asarray(x, float)
    with torch.no_grad():
        out = torch.cat([net(chunk) for chunk in torch.as_tensor(x.reshape(-1, 2)).split(100_000)]).numpy()
    return out.reshape(x.shape[:-1])

def jacobian_at(net, x):
    """Gradient of the scalar output with respect to the two radiances, at one input x (numpy, shape (2,))."""
    # >>> SOLUTION
    return torch.autograd.functional.jacobian(net, torch.tensor(np.asarray(x, float))).numpy()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def batch_jacobian(net, X):
    """One Jacobian per row of X (numpy, shape (n, 2)), from a single backward pass."""
    # >>> SOLUTION
    Xt = torch.tensor(np.asarray(X, float), requires_grad=True)
    return torch.autograd.grad(net(Xt).sum(), Xt)[0].numpy()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

DESIGN_R, DESIGN_F = (0.25, 0.55), (-3.0, 6.0)                       # the emulator's training design
xi_c, F_c = population(2000, rng, DESIGN_R, DESIGN_F)
net_clean = train_net(xi_c, F_c, seed=0)
xi_n, F_n = population(40_000, rng)
x_n = xi_n + SD_NOISE * rng.standard_normal(xi_n.shape)
net_noisy = train_net(x_n, F_n, seed=1, steps=800, width=16)

J_clean = jacobian_at(net_clean, X0)
x_single = xi_te + SD_NOISE * z_te                                  # the test scenes of A1 as single noisy pixels
results["a2"] = dict(
    rmse_clean_on_clean=float(np.sqrt(np.mean((predict(net_clean, xi_te) - F_te) ** 2))),
    J_clean=J_clean.tolist(), euler_clean=float(J_clean @ X0), f_clean=float(predict(net_clean, X0)),
    J_dot_g=float(J_clean @ G), J_dot_one=float(J_clean.sum()),
    batch_matches=bool(np.allclose(batch_jacobian(net_clean, X0[None, :])[0], J_clean)),
    rmse_single={"fld": float(np.sqrt(np.mean((x_single @ BETA - F_te) ** 2))),
                 "net_clean": float(np.sqrt(np.mean((predict(net_clean, x_single) - F_te) ** 2))),
                 "ols_noisy": float(np.sqrt(np.mean((a_ols + x_single @ b_ols - F_te) ** 2))),
                 "net_noisy": float(np.sqrt(np.mean((predict(net_noisy, x_single) - F_te) ** 2)))})
print(f"net_clean on true radiances: rmse {results['a2']['rmse_clean_on_clean']:.4f}")
print(f"net_clean at the default scene: F = {results['a2']['f_clean']:.4f}, Jacobian {J_clean} (FLD: {BETA})")
print(f"   sum of J_i x_i = {J_clean @ X0:.3f}  (Euler's identity for the FLD gives F = 1.5);"
      f"  response to reflectance J.g = {J_clean @ G:+.3f} (terms {J_clean[0] * G[0]:+.1f} and {J_clean[1] * G[1]:+.1f}), to fluorescence J.1 = {J_clean.sum():.4f}")
print("rmse on single noisy pixels:", {k: round(v, 4) for k, v in results["a2"]["rmse_single"].items()})

# %% [markdown]
# **What the noisy network learned.** For each of $F = 0, 0.75, 1.5, 2.25, 3$ at $r = 0.40$, evaluate `net_noisy` at the true radiances and compute its response to a unit change of $F$, $\mathbf J^\top\mathbf 1$.
#
# The notes show that a flexible model trained on noisy inputs learns $\mathbb E[F \mid \mathbf x]$, and that with Gaussian noise its slope is the posterior variance over the noise variance (Tweedie's formula). Here the reflectance is hardly constrained by the prior, so the posterior of $F$ is close to $\mathcal N(\boldsymbol\beta^\top\mathbf x, \sigma_F^2)$ truncated to $[0, 3]$. Compute the mean and the slope that this predicts, with `scipy.stats.truncnorm`, and compare.

# %%
def truncated_posterior(y, sigma=sigma_F, lo=F_RANGE[0], hi=F_RANGE[1]):
    """Mean and variance of N(y, sigma^2) truncated to [lo, hi]: the posterior of F for a uniform prior."""
    # >>> SOLUTION
    dist = stats.truncnorm((lo - y) / sigma, (hi - y) / sigma, loc=y, scale=sigma)
    return float(dist.mean()), float(dist.var())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a2"]["noisy"] = {}
print(f"{'F':>5s} {'net_noisy':>10s} {'E[F|x]':>8s} {'response to F':>14s} {'Var[F|x]/sigma_F^2':>19s}")
for F_val in (0.0, 0.75, 1.5, 2.25, 3.0):
    x = 0.40 * G + F_val
    J = jacobian_at(net_noisy, x)
    m, v = truncated_posterior(F_val)
    results["a2"]["noisy"][str(F_val)] = dict(f=float(predict(net_noisy, x)), mean_theory=m, response_F=float(J.sum()),
                                              slope_theory=float(v / sigma_F**2), response_r=float(J @ G))
    print(f"{F_val:5.2f} {float(predict(net_noisy, x)):10.3f} {m:8.3f} {J.sum():14.3f} {v / sigma_F**2:19.3f}")
ideal = np.array([truncated_posterior(v)[0] for v in (x_single @ BETA)[:5000]])
results["a2"]["rms_noisy_vs_ideal"] = float(np.sqrt(np.mean((predict(net_noisy, x_single[:5000]) - ideal) ** 2)))
print(f"rms difference between net_noisy and the truncated-normal E[F | x] over 5000 test pixels: {results['a2']['rms_noisy_vs_ideal']:.3f}")

r_grid = np.array([0.32, 0.36, 0.40, 0.44, 0.48])
X_r = np.outer(r_grid, G) + 1.5
Jg = {name: (batch_jacobian(net, X_r) @ G).tolist() for name, net in (("net_clean", net_clean), ("net_noisy", net_noisy))}
results["a2"]["J_dot_g_by_r"] = dict(r=r_grid.tolist(), **Jg)
print("\nresponse to reflectance J.g at F = 1.5 (zero for the retrieval, and for E[F | x] away from the ends of the reflectance range):")
print(f"{'r':>10s}" + "".join(f"{r:8.2f}" for r in r_grid))
for name, v in Jg.items():
    print(f"{name:>10s}" + "".join(f"{val:+8.2f}" for val in v))

grid_F = np.linspace(-1.5, 4.5, 121)
plt.figure(figsize=(5, 3.2))
plt.plot(grid_F, predict(net_noisy, 0.40 * G + grid_F[:, None]), label="net_noisy")
plt.plot(grid_F, [truncated_posterior(v)[0] for v in grid_F], "--", label="E[F | x], truncated normal")
plt.plot(grid_F, a_ols + (0.40 * G + grid_F[:, None]) @ b_ols, ":", label="least squares on noisy x")
plt.plot(grid_F, grid_F, "k", lw=0.5, label="FLD")
plt.xlabel("FLD value of the input"); plt.ylabel("output"); plt.legend(fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** (1) `net_clean` fits the retrieval to 0.006 and reproduces its coefficients to about 1 %. Write $\mathbf x = r\,\mathbf g + F\,\mathbf 1$ and split the sum $\sum_i J_i x_i$ into two terms. What does each test, and why is the sum a better test of the network for the purpose of this week than its fit error? (2) `net_noisy` was trained on the same kind of noisy pixels as the least-squares fit of A1. Why is its response to $F$ not 0.58 everywhere? (3) The last table: what does `net_noisy`'s response to reflectance do to a common calibration error?

# %% [markdown] solution
# **Answer.** (1) The fit error tests the values of the function; propagation uses its derivatives, and a function fitted to 0.006 can have slopes that are off by a percent locally, because differentiation amplifies small ripples. The sum tests the derivatives against an exact property of the retrieval: the FLD is homogeneous of degree one in the radiances, so $\sum_i c_i x_i = F$ (Week 1.1). With $\mathbf x = r\,\mathbf g + F\,\mathbf 1$ the sum is $r\,(\mathbf J\mathbf g) + F\,(\mathbf J\mathbf 1)$. The first term is the response to reflectance and must vanish: two products of size 252 have to cancel, and here they do to a few hundredths, so the network has learned to be blind to reflectance to one part in $10^4$. The second is the response to fluorescence, 0.99 here, so the sum is 1.47 where the retrieval has 1.5, and the network answers a 2 % common calibration error with 0.029. The sum is the network's sensitivity to a common relative error of both radiances: it is the quantity that decides whether the largest entry of the budget cancels, it has a known right answer at every input, and it needs no reference data. (2) Least squares is restricted to a straight line, and the best straight line has slope $\Lambda\boldsymbol\beta$. The network is free to learn the conditional expectation itself, which for a population bounded by 0 and 3 is a sigmoid in the FLD value: steeper than the line in the middle (0.79, because in the middle the prior is locally flat and little shrinkage is warranted) and flat near the bounds (0.36, because a value near 0 is more likely a low $F$ pushed down by noise than a negative $F$). Attenuation by a constant factor is the special case of a Gaussian population; in general the factor is the local ratio of posterior variance to noise variance. The network's single-pixel error, 0.548, is below the straight line's 0.559 for that reason.
#
# (3) `net_noisy` is within 0.04 of the ideal conditional mean, and its slope along the direction that carries $F$ is right to a few hundredths. Its slope in the reflectance direction is another matter: it should vanish in the interior of the range, and it swings between about $-1$ and $+3$ per unit of reflectance from one place to the next, where `net_clean` stays within a few hundredths of zero. These are ripples of a few hundredths in the output, fitted to the noise of 40 000 targets; they are harmless for the prediction and not for the derivative. The response to a common relative error $\varepsilon$ is $\varepsilon\,[\,r\,\mathbf J\mathbf g + F\,\mathbf J\mathbf 1\,]$, and with $\mathbf J\mathbf g$ of order one the first term is as large as the second: the 2 % common calibration error, which the retrieval turns into 2 % of $F$, comes out of this network multiplied by anything between a half and twice that, depending on the pixel. The cancellation of the common mode rests on two sensitivities of size 250 agreeing to one part in a thousand, and a fit to noisy data does not deliver that. Remedies: train on simulations (`net_clean`); give the network inputs in which the invariance is built in; or penalise $\mathbf J\mathbf g$ during training.

# %% [markdown]
# ## A3. The Semester 1 budget as the input covariance
#
# The effects table of Week 1.6, as relative standard uncertainties of each radiance in percent:
#
# | Effect | in-band | out-of-band | between bands | between pixels |
# |---|---|---|---|---|
# | noise | 0.50 | 0.50 | independent | independent |
# | band-specific calibration | 0.15 | 0.15 | independent | common |
# | common calibration | 2.00 | 2.00 | common | common |
#
# 1. `input_covariance(x, effects)`: the $2\times2$ covariance of $(L_\text{in}, L_\text{out})$ of one pixel, in radiance units.
# 2. `propagate_jacobian(net, x, S)`: $u = \sqrt{\mathbf J\,S\,\mathbf J^\top}$ with the network's Jacobian at $\mathbf x$.
# 3. `propagate_sampling(net, x, S, n)`: draw $n$ inputs from $\mathcal N(\mathbf x, S)$, pass them through the network, return mean and standard deviation of the outputs.
#
# Apply them to `net_clean` at the default scene, for each effect alone, for the calibration (the two last rows) and for all three. For each, also compute the Jacobian propagation with the **off-diagonal element of $S$ set to zero**, and the analytic value $\sqrt{\boldsymbol\beta^\top S\boldsymbol\beta}$.

# %%
EFFECTS = [
    dict(name="noise", u_in=0.50, u_out=0.50, band_corr=0.0, pixel_corr=0.0),
    dict(name="band-specific calibration", u_in=0.15, u_out=0.15, band_corr=0.0, pixel_corr=1.0),
    dict(name="common calibration", u_in=2.00, u_out=2.00, band_corr=1.0, pixel_corr=1.0),
]

def input_covariance(x, effects):
    """Covariance of (L_in, L_out) of one pixel at radiances x, in radiance units, from an effects table in percent."""
    # >>> SOLUTION
    S = np.zeros((2, 2))
    for e in effects:
        s_in, s_out = x[0] * e["u_in"] / 100, x[1] * e["u_out"] / 100
        S += np.array([[s_in**2, e["band_corr"] * s_in * s_out], [e["band_corr"] * s_in * s_out, s_out**2]])
    return S
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def propagate_jacobian(net, x, S):
    """First-order standard uncertainty of the network output, and the Jacobian used."""
    # >>> SOLUTION
    J = jacobian_at(net, x)
    return float(np.sqrt(J @ S @ J)), J
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def propagate_sampling(net, x, S, n=200_000):
    """Mean and standard deviation of the network output for inputs drawn from N(x, S)."""
    # >>> SOLUTION
    out = predict(net, rng.multivariate_normal(x, S, n))
    return float(out.mean()), float(out.std())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

S_ALL = input_covariance(X0, EFFECTS)
S_CAL = input_covariance(X0, EFFECTS[1:])
results["a3"] = dict(corr_all=float(S_ALL[0, 1] / np.sqrt(S_ALL[0, 0] * S_ALL[1, 1])),
                     corr_cal=float(S_CAL[0, 1] / np.sqrt(S_CAL[0, 0] * S_CAL[1, 1])), rows={})
print(f"correlation of the two radiances: all effects {results['a3']['corr_all']:.4f}, calibration only {results['a3']['corr_cal']:.4f}\n")
print(f"{'effects':>28s} {'Jacobian':>9s} {'sampling':>9s} {'analytic':>9s} {'diagonal only':>14s}")
for label, eff in (("noise", EFFECTS[:1]), ("band-specific calibration", EFFECTS[1:2]), ("common calibration", EFFECTS[2:]),
                   ("calibration", EFFECTS[1:]), ("all", EFFECTS)):
    S = input_covariance(X0, eff)
    u_jac, J = propagate_jacobian(net_clean, X0, S)
    _, u_mc = propagate_sampling(net_clean, X0, S)
    # >>> SOLUTION
    u_diag = float(np.sqrt(J**2 @ np.diag(S)))
    # === STUB
    #| u_diag = ...   # TODO: the Jacobian propagation with the off-diagonal element of S dropped
    # <<< END
    results["a3"]["rows"][label] = dict(jacobian=u_jac, sampling=u_mc, analytic=float(np.sqrt(BETA @ S @ BETA)), diagonal=u_diag)
    print(f"{label:>28s} {u_jac:9.4f} {u_mc:9.4f} {np.sqrt(BETA @ S @ BETA):9.4f} {u_diag:14.4f}")
results["a3"]["overstatement_cal"] = results["a3"]["rows"]["calibration"]["diagonal"] / results["a3"]["rows"]["calibration"]["jacobian"]
print(f"\ncalibration: dropping the covariance overstates u(F) by a factor of {results['a3']['overstatement_cal']:.1f}")

# %% [markdown]
# **The mean of a field.** One hundred pixels of the population, each with its own reflectance and fluorescence; the quantity wanted is the mean of the network's outputs. The input is now a vector of 200 radiances, and the effects table says how its errors are correlated **between pixels** as well.
#
# 1. `field_covariance(X, effects)`: the $2N\times2N$ covariance of all radiances, ordered (pixel 0 in, pixel 0 out, pixel 1 in, …). For an effect with relative sizes $u_a$ in band $a$: $\mathrm{Cov}(x_{pa}, x_{qb}) = x_{pa}x_{qb}\,u_au_b\,\big[\rho_\text{band}\text{ or }\delta_{ab}\big]\big[\rho_\text{pixel}\text{ or }\delta_{pq}\big]$.
# 2. The Jacobian of the mean is the stack of the per-pixel Jacobians divided by $N$. Propagate: with the full matrix; with the between-pixel covariances dropped (each pixel's $2\times2$ block kept); and by sampling.
# 3. A frame has millions of pixels and the matrix cannot be built. `field_mean_uncertainty(J, X, effects)` computes the same number **without the matrix**, effect by effect: an effect that is independent between pixels adds the squares of the per-pixel terms, one that is common between pixels adds the terms first and squares the sum. Check it against the matrix.

# %%
def field_covariance(X, effects):
    """Covariance (2N x 2N) of the radiances of N pixels; X has shape (N, 2)."""
    # >>> SOLUTION
    n = len(X)
    S = np.zeros((2 * n, 2 * n))
    for e in effects:
        s = X * np.array([e["u_in"], e["u_out"]]) / 100                           # absolute sizes, (N, 2)
        band = np.array([[1.0, e["band_corr"]], [e["band_corr"], 1.0]])
        pix = np.full((n, n), e["pixel_corr"]) + (1 - e["pixel_corr"]) * np.eye(n)
        S += np.kron(pix, band) * np.outer(s.ravel(), s.ravel())
    return S
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def field_mean_uncertainty(J, X, effects):
    """Standard uncertainty of the mean output over N pixels, and its components by effect, without the matrix."""
    # >>> SOLUTION
    n, comp = len(X), {}
    for e in effects:
        t = J * X * np.array([e["u_in"], e["u_out"]]) / 100 / n                   # contribution of each (pixel, band), signed
        band = np.array([[1.0, e["band_corr"]], [e["band_corr"], 1.0]])
        if e["pixel_corr"] == 1.0:
            v = t.sum(0) @ band @ t.sum(0)                                        # add over pixels first, then square
        else:
            v = np.einsum("pa,ab,pb->", t, band, t)                               # square per pixel, then add
        comp[e["name"]] = float(np.sqrt(v))
    return float(np.sqrt(sum(v**2 for v in comp.values()))), comp
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

N_PIX = 100
X_pix, F_pix = population(N_PIX, rng)
J_pix = batch_jacobian(net_clean, X_pix)
S_field = field_covariance(X_pix, EFFECTS)
j_mean = J_pix.ravel() / N_PIX
u_field_full = float(np.sqrt(j_mean @ S_field @ j_mean))
blocks = np.kron(np.eye(N_PIX), np.ones((2, 2))) * S_field                       # the per-pixel 2 x 2 blocks only
u_field_blocks = float(np.sqrt(j_mean @ blocks @ j_mean))
draws = rng.multivariate_normal(X_pix.ravel(), S_field, 20_000, method="eigh").reshape(-1, N_PIX, 2)
u_field_mc = float(predict(net_clean, draws).mean(axis=1).std())
u_field_fast, comp_field = field_mean_uncertainty(J_pix, X_pix, EFFECTS)
results["a3"]["field"] = dict(full=u_field_full, pixels_independent=u_field_blocks, sampling=u_field_mc, fast=u_field_fast,
                              components=comp_field, understatement=u_field_full / u_field_blocks)
print(f"mean of {N_PIX} pixels: u = {u_field_full:.4f} with the full covariance, {u_field_mc:.4f} by sampling,"
      f" {u_field_fast:.4f} without the matrix")
print(f"   components: { {k: round(v, 4) for k, v in comp_field.items()} }")
print(f"   with the pixels treated as independent: {u_field_blocks:.4f}, too small by a factor of {u_field_full / u_field_blocks:.1f}")

# %% [markdown]
# **Stop and explain.** Dropping covariances made the single-pixel uncertainty thirteen times too large and the field-mean uncertainty three times too small. State the rule that predicts the direction of the error, and say which element of the covariance the result depends on most.

# %% [markdown] solution
# **Answer.** The sign of a cross term is the sign of $J_iJ_j\,\mathrm{Cov}(x_i, x_j)$. Between the two bands of one pixel the Jacobian entries have opposite signs and the covariance is positive, so the cross term is negative: the common calibration error cancels in the difference, and dropping the covariance puts back a variance of $2 \times 104 \times 103 \times 0.02^2 = 8.6$ that is not there (2.9 against 0.22: the mechanism of Week 1.1). Between pixels the Jacobians of the mean have the same sign band by band, so the cross terms are positive: errors shared by all pixels do not average down, and dropping them claims a $1/\sqrt N$ that does not exist (0.077 against 0.23). "Independent is conservative" is true only for sums of like-signed terms. The result depends most on the smallest entry of the table: the 0.15 % band-specific term, which is the only part of the calibration that does not cancel between the bands and the only large part that does not average between pixels. In terms of the matrix: on $1 - r$, the distance of the between-band correlation from one, here 0.0056. The network changes nothing in this: its Jacobian is the FLD's to 1 %, and the structure of the budget passes through it unchanged.

# %% [markdown]
# ## A4. Where first-order propagation through a network fails
#
# Three cases. In each, compare the Jacobian propagation with sampling, and with whatever truth is available.
#
# **Case 1: curvature on the scale of the input uncertainty.** `net_noisy` is a sigmoid in the FLD value, and the noise of one pixel spans a good part of it. At $F = 0.2$ and at $F = 1.5$ ($r = 0.40$), with the full budget as input covariance:
# - the first-order and the sampled standard deviation;
# - the shift of the sampled mean from the output at the centre, against the second-order prediction $\tfrac12\operatorname{tr}(H\Sigma)$ of Week 1.1, with $H$ from `torch.autograd.functional.hessian`.

# %%
def hessian_at(net, x):
    """Hessian of the scalar output with respect to the two radiances, at one input."""
    # >>> SOLUTION
    return torch.autograd.functional.hessian(net, torch.tensor(np.asarray(x, float))).numpy()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a4"] = {"curvature": {}, "extrapolation": {}}
print(f"{'F':>4s} {'Jacobian':>9s} {'sampling':>9s} {'ratio':>6s} {'mean shift':>11s} {'tr(H S)/2':>10s}")
for F_val in (0.2, 1.5):
    x = 0.40 * G + F_val
    S = input_covariance(x, EFFECTS)
    u_jac, _ = propagate_jacobian(net_noisy, x, S)
    m_mc, u_mc = propagate_sampling(net_noisy, x, S)
    # >>> SOLUTION
    bias2 = float(0.5 * np.trace(hessian_at(net_noisy, x) @ S))
    # === STUB
    #| bias2 = ...   # TODO: the second-order bias
    # <<< END
    shift = m_mc - float(predict(net_noisy, x))
    results["a4"]["curvature"][str(F_val)] = dict(jacobian=u_jac, sampling=u_mc, ratio=u_jac / u_mc, mean_shift=shift, bias_second_order=bias2)
    print(f"{F_val:4.1f} {u_jac:9.4f} {u_mc:9.4f} {u_jac / u_mc:6.2f} {shift:+11.4f} {bias2:+10.4f}")

# %% [markdown]
# **Case 2: outside the training range.** `net_clean` saw reflectances between 0.25 and 0.55. Apply it to brighter targets, $r = 0.4, 0.6, 0.8, 1.0$ at $F = 1.5$ (a road, a roof, a reference panel), with the calibration part of the budget. Report the network's output, its Jacobian, the two propagated uncertainties and the analytic $\sqrt{\boldsymbol\beta^\top S\boldsymbol\beta}$ of the exact retrieval.
#
# Then train two more networks on the same design with other seeds, and compare the three outputs and the three in-band sensitivities at each reflectance.

# %%
print(f"{'r':>4s} {'output':>7s} {'J_in':>7s} {'J_out':>7s} {'Jacobian':>9s} {'sampling':>9s} {'exact retrieval':>16s}")
for r_val in (0.4, 0.6, 0.8, 1.0):
    x = r_val * G + 1.5
    S = input_covariance(x, EFFECTS[1:])
    u_jac, J = propagate_jacobian(net_clean, x, S)
    _, u_mc = propagate_sampling(net_clean, x, S)
    u_true = float(np.sqrt(BETA @ S @ BETA))
    results["a4"]["extrapolation"][str(r_val)] = dict(output=float(predict(net_clean, x)), J=J.tolist(), jacobian=u_jac, sampling=u_mc, analytic=u_true)
    print(f"{r_val:4.1f} {float(predict(net_clean, x)):7.3f} {J[0]:7.3f} {J[1]:7.3f} {u_jac:9.4f} {u_mc:9.4f} {u_true:16.4f}")

nets_seed = [net_clean] + [train_net(xi_c, F_c, seed=s) for s in (10, 11)]
print(f"\nthree seeds, same data   {'outputs':>24s} {'J_in':>24s}")
for r_val in (0.4, 0.6, 0.8, 1.0):
    x = r_val * G + 1.5
    # >>> SOLUTION
    outs = [float(predict(n, x)) for n in nets_seed]
    j_in = [float(jacobian_at(n, x)[0]) for n in nets_seed]
    # === STUB
    #| outs = ...   # TODO: the three outputs at x
    #| j_in = ...   # TODO: the three in-band sensitivities at x
    # <<< END
    results["a4"]["extrapolation"][str(r_val)].update(outputs_seeds=outs, J_in_seeds=j_in, spread_outputs=float(np.ptp(outs)), spread_J_in=float(np.ptp(j_in)))
    print(f"r = {r_val:3.1f}                {str(np.round(outs, 3)):>24s} {str(np.round(j_in, 3)):>24s}")

# %% [markdown]
# **Case 3: the noise the network was trained on.** `net_noisy` is applied to single noisy pixels, and someone propagates the pixel noise $\Sigma_\delta$ through its Jacobian to get an uncertainty for its output. The notes show that this double-counts the attenuation: the spread of the output is $\mathbf J\Sigma_\delta\mathbf J^\top$, but the error of the output as an estimate of $F$ has variance $\mathrm{Var}[F \mid \mathbf x] = \mathbf J\,\Sigma_\delta\,\boldsymbol\beta$, with **one** factor of the network's Jacobian and one of the structural coefficients.
#
# On the 100 000 test pixels of A2: the root-mean-square error of `net_noisy`; the root-mean-square of the two uncertainties; and the coverage of the intervals `output ± 1.96 u` for each. For comparison, the coverage and width of the FLD applied to the same pixels with $u = \sigma_F$.

# %%
J_te = batch_jacobian(net_noisy, x_single)
out_te = predict(net_noisy, x_single)
# >>> SOLUTION
u_jj = np.sqrt(np.einsum("ni,ij,nj->n", J_te, S_DELTA, J_te))
u_jb = np.sqrt(np.clip(J_te @ S_DELTA @ BETA, 0.0, None))
# === STUB
#| u_jj = ...   # TODO: per pixel, sqrt(J S_delta J^T)
#| u_jb = ...   # TODO: per pixel, sqrt(J S_delta beta), clipped at zero before the root
# <<< END
err = out_te - F_te
results["a4"]["same_noise"] = dict(
    rmse=float(np.sqrt(np.mean(err**2))), rms_u_jj=float(np.sqrt(np.mean(u_jj**2))), rms_u_jb=float(np.sqrt(np.mean(u_jb**2))),
    coverage_jj=float(np.mean(np.abs(err) < 1.96 * u_jj)), coverage_jb=float(np.mean(np.abs(err) < 1.96 * u_jb)),
    coverage_fld=float(np.mean(np.abs(x_single @ BETA - F_te) < 1.96 * sigma_F)),
    coverage_gaussian_theory=float(2 * stats.norm.cdf(1.96 * np.sqrt(results["a1"]["lam_scalar"])) - 1))
s = results["a4"]["same_noise"]
print(f"net_noisy on single pixels: rmse {s['rmse']:.4f}")
print(f"   u from J S J^T   : rms {s['rms_u_jj']:.4f}, coverage of 95 % intervals {s['coverage_jj']:.3f}")
print(f"   u from J S beta  : rms {s['rms_u_jb']:.4f}, coverage {s['coverage_jb']:.3f}")
print(f"   FLD with sigma_F : rms {sigma_F:.4f}, coverage {s['coverage_fld']:.3f}")
print(f"   linear-Gaussian theory for J S J^T: coverage 2 Phi(1.96 sqrt(lambda)) - 1 = {s['coverage_gaussian_theory']:.3f}")

# %% [markdown]
# **Stop and explain.** In which of the three cases do Jacobian propagation and sampling disagree? In which do they agree and are both wrong? What, in each case, would have told you?

# %% [markdown] solution
# **Answer.** *Case 1* is the only one in which the two methods disagree: the Jacobian is the slope at one point of a sigmoid, and the input spread covers a range over which that slope changes by a factor of two. Near the lower bound the local slope is small and the first-order value is too low (ratio 0.92); in the middle the local slope is the largest there is and the first-order value is too high (1.20), with almost no shift of the mean because the curvature vanishes there by symmetry: the correction to the variance comes from the third derivative, the $c\,T\,u^4$ term of Week 1.1. Near the bound the mean shifts by 0.08, a quarter of the propagated uncertainty, and $\tfrac12\operatorname{tr}(H\Sigma)$ predicts that shift to about 15 %. The diagnostic is that comparison: a second-order bias that is not small against $u$ means the first-order number should be replaced by sampling.
#
# *Case 2*: the two methods agree to 1 % at every reflectance, and both are wrong, because both propagate through the network and the network is not the retrieval out there. The tanh units saturate and the learned sensitivities decay: at $r = 1$ the in-band sensitivity of the first network is 1.40 against 1.67, and its propagated uncertainty is 16 % below that of the exact retrieval. The three seeds show what kind of error this is. Inside the range their outputs agree to 0.002; at $r = 1$ they differ by 0.5, more than the propagated uncertainty, and their sensitivities are 1.40, 1.03 and 1.21. Nothing in the training data determines the function out there; the seed does. Agreement between Jacobian and sampling verifies the linearisation of *this function*; it says nothing about whether this function is the right one. What would have told you: the input lies five to seven training standard deviations from the training mean along the first whitened coordinate, which is a statement about the input alone and costs nothing to check; and independently trained networks disagree.
#
# *Case 3*: again the two methods would agree (both estimate the spread of the output) and again the number is not the uncertainty of $F$: intervals built from $\mathbf J\Sigma_\delta\mathbf J^\top$ cover in 85 % of cases, not 95 %. The network's output is a shrunk estimate; its error contains the shrinkage itself, which no propagation of input noise through the output can see. With Gaussian noise the right variance is $\mathbf J\Sigma_\delta\boldsymbol\beta$, which restores the coverage (0.956) with a root-mean-square uncertainty equal to the actual root-mean-square error (0.547 against 0.548), and still gives intervals a quarter narrower than the FLD's. What would have told you: a held-out set with reference values, on which coverage is counted. Propagation answers "how much does the output move when the input moves"; only in a model that has learned the structural relation is that the same as "how far is the output from the truth".

# %% [markdown]
# ## A5. Label noise, planted and detected
#
# Inputs are one side of the data; labels are the other. A classifier is to separate three surface classes from two features. The data are **synthetic** (three Gaussian clouds; the class names are for orientation only), so that the true class of every example is known. The annotators confuse neighbouring classes, asymmetrically:
#
# | true class | given label: soil | sparse canopy | dense canopy |
# |---|---|---|---|
# | soil | 0.95 | 0.05 | 0 |
# | sparse canopy | 0 | 0.65 | 0.35 |
# | dense canopy | 0 | 0.05 | 0.95 |
#
# **Confident learning** (Northcutt, Jiang & Chuang) finds likely label errors from the labels and a classifier alone:
#
# 1. Obtain **out-of-sample** predicted probabilities $\hat p_k(\mathbf x_i)$ for every example by $K$-fold cross-validation, training on the noisy labels.
# 2. Per-class threshold $t_k$: the mean of $\hat p_k$ over the examples **labelled** $k$.
# 3. Confident joint $C_{jk}$: the number of examples labelled $j$ for which class $k$ is confidently predicted, meaning $\hat p_k \ge t_k$, and $k$ has the largest $\hat p$ among the classes that pass their threshold. Examples for which no class passes are not counted.
# 4. Calibrate: scale each row of $C$ to the number of examples labelled $j$ and divide by $n$. The result estimates the joint distribution of given and true label; its off-diagonal mass estimates the fraction of wrong labels.
# 5. Flag the examples counted off the diagonal of $C$.
#
# Implement steps 1 to 5 and score the flags against the planted errors. Two simpler rules are scored alongside (flag where the classifier's most probable class differs from the label; flag the least self-confident examples, as many as step 4 estimates), and one that nobody can run on real data: the probability that a label is wrong computed from the true densities and the true confusion matrix, flagged above one half. That last row is the limit set by the overlap of the classes.

# %%
CLASS_NAMES = ("soil", "sparse canopy", "dense canopy")
CLASS_MEANS = np.array([[0.0, 0.0], [3.0, 1.5], [5.0, 3.5]])
CLASS_PRIOR = np.array([0.30, 0.35, 0.35])
T_NOISE = np.array([[0.95, 0.05, 0.00], [0.00, 0.65, 0.35], [0.00, 0.05, 0.95]])   # rows: true class; columns: given label

def make_classes(n, rng, noisy=True):
    """Features, true classes and given labels."""
    y = rng.choice(3, size=n, p=CLASS_PRIOR)
    X = CLASS_MEANS[y] + rng.standard_normal((n, 2))
    given = np.array([rng.choice(3, p=T_NOISE[k]) for k in y]) if noisy else y.copy()
    return X, y, given

def fit_classifier(X, labels, seed, steps=300):
    """A 2-16-3 tanh network trained by cross-entropy. Returns a function X -> predicted probabilities."""
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0)
    net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))
    Xt, yt = torch.tensor((X - mu) / sd), torch.tensor(labels)
    opt = torch.optim.Adam(net.parameters(), lr=0.03, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(Xt), yt).backward()
        opt.step()
    def predict_proba(X_new):
        with torch.no_grad():
            return torch.softmax(net(torch.tensor((X_new - mu) / sd)), dim=1).numpy()
    return predict_proba

def out_of_fold_probs(X, labels, k=5, seed=0):
    """Predicted probabilities for every example from a classifier that did not see it."""
    # >>> SOLUTION
    fold = np.random.default_rng(seed).permutation(len(X)) % k
    probs = np.zeros((len(X), 3))
    for f in range(k):
        held = fold == f
        probs[held] = fit_classifier(X[~held], labels[~held], seed + f)(X[held])
    return probs
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def confident_joint(labels, probs):
    """Thresholds, confident joint C[given, confident class], and for each example its confident class (-1 if none)."""
    # >>> SOLUTION
    k = probs.shape[1]
    t = np.array([probs[labels == j, j].mean() for j in range(k)])
    masked = np.where(probs >= t, probs, -np.inf)
    confident = np.where(np.isfinite(masked.max(1)), masked.argmax(1), -1)
    C = np.zeros((k, k), int)
    for j, c in zip(labels, confident):
        if c >= 0:
            C[j, c] += 1
    return t, C, confident
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def detection_scores(flag, is_error):
    """Precision, recall and F1 of a boolean flag against the planted errors."""
    # >>> SOLUTION
    tp = np.sum(flag & is_error)
    precision, recall = tp / max(flag.sum(), 1), tp / max(is_error.sum(), 1)
    return dict(precision=float(precision), recall=float(recall), f1=float(2 * precision * recall / max(precision + recall, 1e-12)), n_flagged=int(flag.sum()))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def auroc(score, is_error):
    """Probability that a random wrong label gets a higher score than a random right one (rank-sum form)."""
    ranks = stats.rankdata(score)
    n1, n0 = is_error.sum(), (~is_error).sum()
    return float((ranks[is_error].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

X_lab, y_true, y_given = make_classes(3000, rng)
is_error = y_given != y_true
probs = out_of_fold_probs(X_lab, y_given)
thresholds, C_joint, confident = confident_joint(y_given, probs)
# >>> SOLUTION
counts = np.bincount(y_given, minlength=3)
Q_hat = C_joint / C_joint.sum(1, keepdims=True) * counts[:, None] / len(y_given)       # joint of (given, true)
noise_hat = float(Q_hat.sum() - np.trace(Q_hat))
T_hat = (Q_hat / Q_hat.sum(0, keepdims=True)).T                                        # rows: true; columns: given
flag_cl = (confident >= 0) & (confident != y_given)
# === STUB
#| Q_hat = ...       # TODO: calibrated joint distribution of (given label, true label)
#| noise_hat = ...   # TODO: its off-diagonal mass
#| T_hat = ...       # TODO: estimated P(given | true), rows true and columns given, to compare with T_NOISE
#| flag_cl = ...     # TODO: examples counted off the diagonal of the confident joint
# <<< END
self_conf = probs[np.arange(len(y_given)), y_given]
n_est = int(round(noise_hat * len(y_given)))
flag_rank = np.zeros(len(y_given), bool)
flag_rank[np.argsort(self_conf)[:n_est]] = True                      # the n_est least self-confident examples
flag_argmax = probs.argmax(1) != y_given                             # baseline: the classifier disagrees with the label
# the limit: the probability that a label is wrong given features and label, from the true densities and the true confusion
joint = np.stack([stats.multivariate_normal(m, np.eye(2)).pdf(X_lab) for m in CLASS_MEANS], axis=1) * CLASS_PRIOR * T_NOISE[:, y_given].T
p_wrong = 1 - joint[np.arange(len(y_given)), y_given] / joint.sum(1)
flag_oracle = p_wrong > 0.5

results["a5"] = dict(
    noise_rate=float(is_error.mean()), noise_rate_estimated=noise_hat, thresholds=thresholds.tolist(),
    confident_joint=C_joint.tolist(), T_hat=T_hat.tolist(), T_true=T_NOISE.tolist(),
    T_empirical=[[float(np.mean(y_given[y_true == k] == j)) for j in range(3)] for k in range(3)],
    confident_learning=detection_scores(flag_cl, is_error), lowest_self_confidence=detection_scores(flag_rank, is_error),
    argmax_disagreement=detection_scores(flag_argmax, is_error), oracle=detection_scores(flag_oracle, is_error),
    auroc_self_confidence=auroc(1 - self_conf, is_error), auroc_oracle=auroc(p_wrong, is_error))
print(f"planted wrong labels: {is_error.sum()} of {len(y_given)} ({is_error.mean():.3f}); estimated fraction {noise_hat:.3f}")
print("confident joint (rows: given label; columns: confident class):\n", C_joint)
print("estimated P(given | true):\n", np.round(T_hat, 3))
for name in ("confident_learning", "lowest_self_confidence", "argmax_disagreement", "oracle"):
    s = results["a5"][name]
    print(f"{name:>24s}: flagged {s['n_flagged']:4d}, precision {s['precision']:.3f}, recall {s['recall']:.3f}, F1 {s['f1']:.3f}")
print(f"area under the ROC curve: 1 - self-confidence {results['a5']['auroc_self_confidence']:.3f}; true probability of a wrong label {results['a5']['auroc_oracle']:.3f}")

# %% [markdown]
# **What the noise costs, and what cleaning buys.** Train the classifier three times: on the noisy labels; on the noisy labels with the flagged examples removed; on the true labels. Evaluate each on 20 000 fresh examples, against their **true** classes and against **noisy** labels drawn with the same confusion.

# %%
X_test, y_test, y_test_given = make_classes(20_000, rng)
results["a5"]["accuracy"] = {}
print(f"{'training labels':>22s} {'n':>5s} {'against true classes':>21s} {'against noisy labels':>21s}")
for name, keep, lab in (("noisy", np.ones(len(y_given), bool), y_given), ("flagged removed", ~flag_cl, y_given),
                        ("true", np.ones(len(y_given), bool), y_true)):
    # >>> SOLUTION
    pred = fit_classifier(X_lab[keep], lab[keep], seed=100)(X_test).argmax(1)
    # === STUB
    #| pred = ...   # TODO: train on the kept examples with these labels, predict the class of X_test
    # <<< END
    acc_true, acc_noisy = float(np.mean(pred == y_test)), float(np.mean(pred == y_test_given))
    results["a5"]["accuracy"][name] = dict(n=int(keep.sum()), against_true=acc_true, against_noisy=acc_noisy)
    print(f"{name:>22s} {keep.sum():5d} {acc_true:21.4f} {acc_noisy:21.4f}")
bayes = float(np.mean((np.stack([stats.multivariate_normal(m, np.eye(2)).pdf(X_test) for m in CLASS_MEANS], axis=1) * CLASS_PRIOR).argmax(1) == y_test))
results["a5"]["bayes_accuracy"] = bayes
print(f"accuracy of the Bayes classifier against true classes: {bayes:.4f}")

# %% [markdown]
# **Stop and explain.** (1) Why must the probabilities be out-of-sample, and why per-class thresholds and not 0.5? (2) The flags are far from perfect even with the true posterior. What limits them? (3) Against noisy test labels, all three classifiers look alike and none reaches 0.80. What does that say about a validation set whose labels were never audited?

# %% [markdown] solution
# **Answer.** (1) A flexible classifier evaluated on its own training examples has fitted some of the wrong labels and is confident in them; the errors one is looking for are exactly the examples on which in-sample and out-of-sample predictions differ. The thresholds adapt to each class's own level of confidence: a class that receives many wrongly labelled examples, or is rare, has systematically lower predicted probabilities, and a fixed cut at 0.5 would flag it wholesale (or never). The mean self-confidence of a class is, under the method's assumption that the noise depends on the class and not on the features, an estimate of how confident the classifier is on a *correctly* labelled member.
#
# (2) Class overlap. Where two clouds overlap, a sparse-canopy example labelled dense is indistinguishable from a dense-canopy example labelled correctly: the features do not determine the class, and no method can tell a wrong label from an honest hard case there. The oracle row is that limit: even with the true densities and the true confusion matrix, one flag in eight is wrong and one error in six is missed. Confident learning comes within 0.06 of that F1 from the labels alone, and does better than either simpler rule; its estimate of the noise fraction (0.18 against 0.15 planted) is too high for the same reason, since confident predictions on the far side of an overlap are counted as errors. Label errors far from the boundary are found almost surely; those near it are not. This is the data-side version of the distinction between what more data can resolve and what it cannot: uncertainty about *which labels are wrong* is reducible only as far as the class overlap allows.
#
# (3) A classifier that is right about the true class is scored as wrong whenever the test label is wrong. With 15 % wrong test labels, a classifier at the Bayes accuracy of 0.91 scores 0.79, and the difference of two points between training on noisy and on cleaned labels, which is real against the truth, disappears: the three classifiers are within a quarter of a point of each other, in a different order. A measured accuracy is a statement about agreement with the reference, and the reference has its own error rate: that is the classification form of "a reference measurement without an uncertainty budget is a second opinion" (Week 1.6). Audit a sample of the validation labels before comparing models on them.

# %% [markdown]
# ## A6. A missing input is an input with a covariance
#
# For one pixel the in-band value is missing (a saturated or dropped reading); the out-of-band value is there. The scene is $r = 0.45$, $F = 2.5$. Three ways to proceed:
#
# 1. **Mean imputation**: fill in the population mean of $L_\text{in}$ and treat it as measured.
# 2. **Conditional imputation with its covariance**: under a Gaussian description of the population of inputs with mean $\boldsymbol\mu$ and covariance $\Sigma_\xi$, the missing value given the observed one has mean $\mu_\text{in} + \Sigma_\text{io}\Sigma_\text{oo}^{-1}(L_\text{out} - \mu_\text{out})$ and variance $\Sigma_\text{ii} - \Sigma_\text{io}^2/\Sigma_\text{oo}$. Impute the mean and propagate the variance through the Jacobian.
# 3. **Multiple imputation**: draw the missing value from that conditional distribution many times and pass each completed input through the network.
#
# Use `net_clean` and report the output and its uncertainty for each; for 1 also report the FLD's value.

# %%
x_true = 0.45 * G + 2.5
MU_XI = 0.40 * G + 1.5                                                # population mean of the radiances
# >>> SOLUTION
cond_mean = MU_XI[0] + S_XI[0, 1] / S_XI[1, 1] * (x_true[1] - MU_XI[1])
cond_var = S_XI[0, 0] - S_XI[0, 1] ** 2 / S_XI[1, 1]
# === STUB
#| cond_mean = ...   # TODO: conditional mean of L_in given the observed L_out
#| cond_var = ...    # TODO: its conditional variance
# <<< END
x_mean_imp = np.array([MU_XI[0], x_true[1]])
x_cond_imp = np.array([cond_mean, x_true[1]])
S_missing = np.array([[cond_var, 0.0], [0.0, 0.0]])
u_cond, _ = propagate_jacobian(net_clean, x_cond_imp, S_missing)
draws_in = cond_mean + np.sqrt(cond_var) * rng.standard_normal(50_000)
out_mi = predict(net_clean, np.column_stack([draws_in, np.full_like(draws_in, x_true[1])]))
results["a6"] = dict(
    cond_mean=float(cond_mean), cond_sd=float(np.sqrt(cond_var)), true_L_in=float(x_true[0]),
    mean_imputation_fld=float(x_mean_imp @ BETA), mean_imputation_net=float(predict(net_clean, x_mean_imp)),
    conditional=float(predict(net_clean, x_cond_imp)), u_conditional=u_cond,
    multiple_mean=float(out_mi.mean()), multiple_sd=float(out_mi.std()), prior_sd_F=float(np.sqrt(VAR_F)))
a6 = results["a6"]
print(f"true L_in {x_true[0]:.2f}; population mean {MU_XI[0]:.2f}; conditional on L_out: {cond_mean:.2f} +- {np.sqrt(cond_var):.2f}")
print(f"mean imputation:        FLD {a6['mean_imputation_fld']:+.2f}, network {a6['mean_imputation_net']:+.2f}, stated uncertainty 0")
print(f"conditional imputation: {a6['conditional']:.3f} +- {u_cond:.3f}   (truth 2.5; population sd of F {np.sqrt(VAR_F):.3f})")
print(f"multiple imputation:    {a6['multiple_mean']:.3f} +- {a6['multiple_sd']:.3f}")

# %% [markdown]
# **Stop and explain.** The conditional imputation returns, to two digits, the population mean of $F$ with the population's standard deviation. Is that a failure? And under what condition on *why* the value is missing is the conditional distribution the right one to use?

# %% [markdown] solution
# **Answer.** It is the correct answer to the question. One radiance determines the reflectance and says almost nothing about $F$; the information was in the in-band value, which is gone. The propagation says so: the output is the prior mean and the uncertainty is the prior width, and any downstream use that weights by uncertainty will give this pixel no weight. Mean imputation instead produces a radiance pair that no scene in the population could produce (the FLD reads it as $-12$; the network, far outside its training design, returns $-6$) with no uncertainty attached. A missing input handled as an input with a wide covariance stays honest; a missing input filled in as if measured is a fabricated measurement.
#
# The conditional distribution given the observed value is right when the missingness depends only on what is observed (missing at random): a dropped frame, or a rule that masks pixels by the out-of-band signal. If the in-band reading is missing *because of its own value* (saturation), the distribution of the missing value differs from that of the observed ones at the same $L_\text{out}$, and the missingness mechanism has to be modelled: here, a truncated conditional distribution above the saturation level.

# %% [markdown]
# ## Part B — The budget of your instrument as the input covariance
#
# **Own data, about 1.5 h.** The aim is the input covariance of one pixel of your flight, entry by entry, with a statement of where each entry comes from, and then its propagation through the exact retrieval and through a network.
#
# | Entry | Source here | Kind |
# |---|---|---|
# | noise, each band | scatter between flight frames, per pixel, pooled; divided by the number of frames averaged | measured (Type A) |
# | noise: independent between bands and pixels | true for shot and read noise of raw frames; **not** for resampled or mosaicked data | assumption |
# | common calibration, size | `u_rel_spectrometer` of the manifest | Type B, from the certificate |
# | common calibration: fully common between bands | both cameras against one spectrometer reading (Week 1.6) | **assumption**, and the risky one |
# | band-specific calibration, size | the larger of `U_BAND_ASSUMED` and the scatter of $c_\text{in}/c_\text{out}$ across levels | **assumption** unless the scatter is larger |
# | band depth | `irradiance` of the flight in the manifest, else the default scene's 0.40 | exact here; its uncertainty is Weeks 1.7 and 1.8 |
#
# The cell below builds the table from your calibration and flight. It assumes that pixel $(i, j)$ of both cameras sees the same ground. If your frames are not co-registered, replace the pixel by the mean over a region that both cameras cover.

# %%
print("using the synthetic stand-in" if data.using_standin() else f"using your data at {data.data_root()}")
U_BAND_ASSUMED = 0.15          # percent; Week 1.6's band-specific term. ASSUMPTION: replace with your own figure
U_COMMON_FALLBACK = 2.0        # percent; used only if the manifest gives no spectrometer uncertainty
U_NOISE_FALLBACK = 0.5         # percent; used only if the flight has a single frame per camera

manifest = data.load_manifest()
levels = data.load_calibration(manifest)
cams = sorted({lv.camera for lv in levels})
flights = manifest.get("flights", [])
own = dict(standin=data.using_standin(), complete=bool({"in", "out"} <= set(cams) and flights))
frames = data.load_flight_frames(flights[0]["name"], manifest, limit=6) if own["complete"] else {}
if own["complete"] and frames["in"].shape[-2:] != frames["out"].shape[-2:]:
    own["complete"] = False
    print("the frames of the two cameras differ in shape: co-register them (or crop both to a common region) before Part B")

def camera_coefficients(levels, cam):
    """Per-level coefficients L_ref / (signal - dark) of one camera, the ratio-of-means coefficient and the dark level."""
    # >>> SOLUTION
    lv = [l for l in levels if l.camera == cam]
    L = np.array([l.radiance_ref for l in lv])
    S = np.array([l.roi_means().mean() - l.dark_level() for l in lv])
    return L / S, float(L.sum() / S.sum()), float(lv[0].dark_level())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

if own["complete"]:
    flight = flights[0]
    c_levels, coef, dark = {}, {}, {}
    for cam in ("in", "out"):
        c_levels[cam], coef[cam], dark[cam] = camera_coefficients(levels, cam)
    ratio = c_levels["in"] / c_levels["out"]
    u_d_emp = float(100 * ratio.std(ddof=1) / ratio.mean()) if len(ratio) > 1 else float("nan")
    u_common = float(np.nanmean([lv.u_rel_radiance_ref for lv in levels]) * 100) if np.isfinite([lv.u_rel_radiance_ref for lv in levels]).any() else float("nan")
    own["common_assumed"] = bool(not np.isfinite(u_common))
    if own["common_assumed"]:
        u_common = U_COMMON_FALLBACK
    t_cal = next((lv.exposure_s for lv in levels if lv.exposure_s), None)
    t_flight = flight.get("exposure_s")
    own["exposure_assumed_equal"] = bool(t_cal is None or t_flight is None)
    scale = 1.0 if own["exposure_assumed_equal"] else t_cal / t_flight

    ny, nx = frames["in"].shape[-2:]
    step = int(np.ceil(np.sqrt(ny * nx / 20_000)))                   # at most about 20 000 pixels go through the network
    L_frames = {cam: coef[cam] * scale * (frames[cam][:, ::step, ::step] - dark[cam]) for cam in ("in", "out")}
    n_frames = L_frames["in"].shape[0]
    L_mean = {cam: L_frames[cam].mean(axis=0) for cam in ("in", "out")}
    own["noise_assumed"] = bool(n_frames < 2)
    # >>> SOLUTION
    if n_frames >= 2:
        u_noise = {cam: float(100 * np.sqrt(np.mean(L_frames[cam].var(axis=0, ddof=1))) / L_mean[cam].mean() / np.sqrt(n_frames))
                   for cam in ("in", "out")}
    else:
        u_noise = {"in": U_NOISE_FALLBACK, "out": U_NOISE_FALLBACK}
    u_band = max(U_BAND_ASSUMED, u_d_emp / np.sqrt(2)) if np.isfinite(u_d_emp) else U_BAND_ASSUMED
    # === STUB
    #| u_noise = ...   # TODO: dict per camera: relative noise in percent of the mean of the n_frames frames (pooled over pixels); the fallback if n_frames < 2
    #| u_band = ...    # TODO: the larger of U_BAND_ASSUMED and u_d_emp / sqrt(2) (a difference of two equal independent terms)
    # <<< END
    OWN_EFFECTS = [
        dict(name="noise", u_in=u_noise["in"], u_out=u_noise["out"], band_corr=0.0, pixel_corr=0.0),
        dict(name="band-specific calibration", u_in=u_band, u_out=u_band, band_corr=0.0, pixel_corr=1.0),
        dict(name="common calibration", u_in=u_common, u_out=u_common, band_corr=1.0, pixel_corr=1.0),
    ]
    X_own = np.column_stack([L_mean["in"].ravel(), L_mean["out"].ravel()])
    x_med = np.median(X_own, axis=0)
    S_own = input_covariance(x_med, OWN_EFFECTS)
    S_own_cal = input_covariance(x_med, OWN_EFFECTS[1:])
    own.update(n_levels=int(len(ratio)), n_frames=int(n_frames), pixel_step=step, u_noise_in=u_noise["in"], u_noise_out=u_noise["out"],
               u_d_emp=u_d_emp, u_band=float(u_band), band_assumed=bool(u_band == U_BAND_ASSUMED), u_common=float(u_common),
               x_median=x_med.tolist(), covariance=S_own.tolist(),
               corr_all=float(S_own[0, 1] / np.sqrt(S_own[0, 0] * S_own[1, 1])),
               corr_cal=float(S_own_cal[0, 1] / np.sqrt(S_own_cal[0, 0] * S_own_cal[1, 1])))
    print(f"{len(ratio)} calibration levels; scatter of c_in / c_out across levels: {u_d_emp:.4f} %")
    print(f"noise of the mean of {n_frames} frames: in {u_noise['in']:.3f} %, out {u_noise['out']:.3f} %"
          + ("  (ASSUMED: single frame)" if own["noise_assumed"] else "  (measured)"))
    print(f"band-specific calibration: {u_band:.3f} %" + ("  (ASSUMED)" if own["band_assumed"] else "  (from the scatter of the ratio)"))
    print(f"common calibration: {u_common:.2f} %" + ("  (ASSUMED: not in the manifest)" if own["common_assumed"] else "  (manifest, Type B)")
          + "; taken as fully common between the bands (ASSUMED)")
    print(f"input covariance of the median pixel {x_med} in radiance units:\n{S_own}")
    print(f"correlation of the two radiances: {own['corr_all']:.4f} with noise, {own['corr_cal']:.4f} for the calibration alone")
else:
    print("Part B needs a calibration of cameras named 'in' and 'out' and one flight with frames of equal shape in the manifest.")

# %% [markdown]
# **Propagation.** First through the exact retrieval with the flight's band depth, effect by effect, with and without the covariance. Then through a network: `train_net` on a clean synthetic design that spans the flight's own radiances (reflectance range from the 1st and 99th percentile of $\pi L_\text{out}/E_\text{out}$, widened by 20 %; fluorescence between $-2$ % and $+4$ % of the median continuum radiance, which for the default scene is the design of A2 and is an **assumption** about your target). The network is an emulator of the FLD for your illumination, not a model of your data; what is being rehearsed is the plumbing: per-pixel Jacobians for a whole frame, a check that the frame lies inside the training range, and the field mean with its between-pixel structure.

# %%
if own["complete"]:
    E_own = flight.get("irradiance")
    own["irradiance_assumed"] = bool(E_own is None)
    if E_own is None:
        print("the manifest gives no irradiance for this flight: a band depth of 0.40 and a median reflectance of 0.40 are ASSUMED")
        E_own = dict(E_out=float(np.pi * x_med[1] / 0.40), E_in=float(0.40 * np.pi * x_med[1] / 0.40))
    d_own = E_own["E_in"] / E_own["E_out"]
    beta_own = np.array([1.0, -d_own]) / (1 - d_own)
    g_own = np.array([E_own["E_in"], E_own["E_out"]]) / np.pi
    own["budget"] = {}
    print(f"band depth {d_own:.3f}\n{'effect':>28s} {'u(F), exact retrieval':>22s} {'diagonal only':>14s}")
    for label, eff in [(e["name"], [e]) for e in OWN_EFFECTS] + [("calibration", OWN_EFFECTS[1:]), ("all", OWN_EFFECTS)]:
        S = input_covariance(x_med, eff)
        own["budget"][label] = dict(full=float(np.sqrt(beta_own @ S @ beta_own)), diagonal=float(np.sqrt(beta_own**2 @ np.diag(S))))
        print(f"{label:>28s} {own['budget'][label]['full']:22.4f} {own['budget'][label]['diagonal']:14.4f}")

    r_px = np.pi * X_own[:, 1] / E_own["E_out"]
    r_range_own = (0.8 * float(np.percentile(r_px, 1)), 1.2 * float(np.percentile(r_px, 99)))
    f_range_own = (-0.02 * float(x_med[1]), 0.04 * float(x_med[1]))
    xi_own, F_own = population(2000, rng, r_range_own, f_range_own, g_own)
    net_own = train_net(xi_own, F_own, seed=2)
    with torch.no_grad():
        t_train = net_own.whiten(torch.tensor(xi_own)).numpy()
        t_px = net_own.whiten(torch.tensor(X_own)).numpy()
    # >>> SOLUTION
    in_range = np.all((t_px >= t_train.min(0)) & (t_px <= t_train.max(0)), axis=1)
    F_net, F_fld = predict(net_own, X_own), X_own @ beta_own
    J_own = batch_jacobian(net_own, X_own)
    u_px = {e["name"]: np.sqrt(np.einsum("ni,nij,nj->n", J_own, np.array([input_covariance(x, [e]) for x in X_own]), J_own)) for e in OWN_EFFECTS}
    u_mean, comp_mean = field_mean_uncertainty(J_own, X_own, OWN_EFFECTS)
    # === STUB
    #| in_range = ...           # TODO: per pixel, True if both whitened coordinates lie within the training range
    #| F_net, F_fld = ...       # TODO: the network's output and the exact retrieval, per pixel
    #| J_own = ...              # TODO: per-pixel Jacobians
    #| u_px = ...               # TODO: dict by effect name of per-pixel u(F) through the network
    #| u_mean, comp_mean = ...  # TODO: the field mean's uncertainty and its components (A3)
    # <<< END
    own.update(band_depth=float(d_own), frac_in_range=float(in_range.mean()), net_vs_fld_rms=float(np.sqrt(np.mean((F_net - F_fld)[in_range] ** 2))),
               F_mean=float(F_net.mean()), u_pixel_median={k: float(np.median(v)) for k, v in u_px.items()},
               u_field_mean=u_mean, u_field_components=comp_mean, n_pixels=int(len(X_own)),
               u_field_if_independent=float(np.sqrt(np.mean(sum(v**2 for v in u_px.values())) / len(X_own))))
    print(f"\nnetwork trained for r in [{r_range_own[0]:.3f}, {r_range_own[1]:.3f}], F in [{f_range_own[0]:.2f}, {f_range_own[1]:.2f}];"
          f" {100 * in_range.mean():.1f} % of the pixels lie inside its training range")
    print(f"network against the exact retrieval over those pixels: rms difference {own['net_vs_fld_rms']:.4f}")
    print(f"per-pixel u(F) through the network, median: { {k: round(v, 4) for k, v in own['u_pixel_median'].items()} }")
    print(f"mean F of the frame: {F_net.mean():.3f} +- {u_mean:.3f}  (components { {k: round(v, 4) for k, v in comp_mean.items()} })")
    print(f"   with all pixels treated as independent: +- {own['u_field_if_independent']:.4f}")
    truth_path = data.data_root() / flight["name"] / "truth_fluorescence.npy"
    if own["standin"] and truth_path.exists():
        truth = np.load(truth_path)[::step, ::step].ravel()
        z = (F_net - truth) / u_px["noise"]
        own.update(rmse_truth=float(np.sqrt(np.mean((F_net - truth) ** 2))), z_sd=float(z.std()), bias_truth=float(np.mean(F_net - truth)))
        print(f"stand-in only: rmse against the true map {own['rmse_truth']:.3f}; (output - truth) / u_noise has sd {own['z_sd']:.2f};"
              f" mean error {own['bias_truth']:+.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    shape = L_mean["in"].shape
    for a, img, title in zip(ax, (F_net.reshape(shape), np.sqrt(sum(v**2 for v in u_px.values())).reshape(shape)), ("F, network", "u(F) per pixel, all effects")):
        im = a.imshow(img); a.set_title(title); plt.colorbar(im, ax=a, fraction=0.04)
    plt.tight_layout(); plt.show()
results["own"] = own

# %% [markdown]
# **For your notes on your own instrument** (write in `attempt.md`).
# - Copy the table at the top of Part B and replace each "assumption" by what you know about your instrument. Which entry, if wrong by a factor of two, changes $u(F)$ by a factor of two?
# - Is the common calibration error common to the two bands for *your* calibration? List what would make it differ between the bands (Week 1.6, section 10).
# - Your frames go through a mosaicking step. Which rows of the table change their between-pixel structure after resampling?
# - If you train a network on your own data: are the training inputs single pixels, means, or simulations? What does A4 (case 3) say about the uncertainty you may attach to its output?

# %% [markdown] solution
# **Pointers.** The band-specific term decides the budget: it is the only calibration entry that does not cancel between the bands and the only large one that does not average over pixels, and on the stand-in it is an assumed number, because the stand-in's spectrometer error was generated as one common factor (the measured scatter of the ratio of coefficients is a few thousandths of a percent; on a real instrument that scatter is a lower bound for the term, since it cannot see what is common to all levels). Doubling it doubles the field-mean uncertainty; doubling the 2 % common term changes almost nothing; and treating the pixels as independent would state 0.005 where the budget says 0.22. On the stand-in the actual error of the field mean is far smaller than the stated uncertainty for the same reason: the budget contains an effect the stand-in does not have, which is the right outcome for a budget built on an assumption and a reminder to measure it. What makes "common" differ between bands: a spectrometer error that varies with wavelength, its wavelength scale acting on a sloped spectrum, stray light, and each camera's own non-linearity at the flight signal level. Mosaicking interpolates between neighbouring pixels and averages overlapping frames: the noise becomes correlated between neighbouring output pixels (structured, not independent), and the flat-field and filter-angle terms, which were fixed per detector pixel, are moved to different ground positions in each frame, so they neither stay common nor become independent. A network trained on single noisy pixels carries the attenuation of its training noise level; use it at that level, count its coverage on held-out reference data, and do not present the propagated input noise as its uncertainty.

# %% [markdown]
# ## Save the results

# %%
save_results(results)
