# %% [markdown]
# # Lab 3.5 — Ensembles, SWAG and last-layer Laplace at a stated training cost
#
# **Practice, 6.5 h.** Part A (from scratch): what an ensemble averages away and what its spread measures; why a pool of calibrated forecasts is not calibrated; what constant-step SGD samples; SWAG; last-layer Laplace. Part B: the three methods on a retrieval task, in distribution and under two shifts, at equal and unequal training cost, scored with `uqcourse.evaluation`; then the same steps with library functions. Part R: a small reproduction of Fort, Hu & Lakshminarayanan.
#
# **The data are synthetic.** The README names TorchGeo; its data sets cannot be downloaded in the environment where this lab was built, so the task is an equivalent generated here: fluorescence from six reflectance bands, with teaching formulas for canopy and target. They have plausible shapes and no validated numbers. Nothing in this lab was verified on real data.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`. The training loop is given: you wrote one in Week 3.3.
# 3. The last cell writes `results.json`; `make check WEEK=3.5` marks it.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from scipy.optimize import linear_sum_assignment

from uqcourse import evaluation as ev
from uqcourse.labs import save_results

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
np.set_printoptions(precision=4, suppress=True)
results = {}
T_START = time.time()

# %% [markdown]
# ## The task, the networks and the training loop (given)
#
# A pixel has chlorophyll content $C$, leaf area index $L$, soil brightness $s$ and sun zenith angle $\vartheta$. Its input $x$ is the reflectance in six bands (550 to 780 nm) and $\cos\vartheta$; its target is a fluorescence radiance $F = g(x)$ measured by a reference instrument with **known** noise $\sigma = 0.1$ mW m⁻² nm⁻¹ sr⁻¹. Since $\sigma$ is known and common to all methods, differences between methods are differences in what they say about the function.
#
# - **In distribution:** green canopy, $C$ from 25 to 60, sun zenith 25° to 50°.
# - **Strong shift:** senescent canopy in autumn, $C$ from 8 to 20, sun zenith 55° to 65°. **Mild shift:** half-way between the two.
#
# There are $R = 12$ independent training sets of $N = 150$ pixels. Standard errors in this lab are over training sets, the unit that is replicated. The network has two hidden layers of 50 tanh units. Training is minibatch SGD with momentum on the negative log posterior with prior precision $a = 1$, multiplied by $\sigma^2/N$: $\ \tfrac{1}{2B}\sum(y - f)^2 + \tfrac{a\sigma^2}{2N}\lVert\theta\rVert^2$. All networks of a stack are trained at once and independently.

# %%
SIGMA, A_PRIOR, N, R, M, WIDTH = 0.10, 1.0, 150, 12, 8, 50
ABSORB = np.array([0.015, 0.080, 0.020, 0.008, 0.002, 0.0])        # absorption per unit chlorophyll, by band
SOIL = np.array([0.10, 0.14, 0.16, 0.17, 0.18, 0.20])
LO_IN, HI_IN = np.array([25, 0.5, 0.6, 25.0]), np.array([60, 4.5, 1.4, 50.0])
LO_OUT, HI_OUT = np.array([8, 0.5, 0.6, 55.0]), np.array([20, 4.5, 1.4, 65.0])
Y0 = 1.8                                                            # centring of the target
SETS = {"in": 0.0, "mild": 0.5, "strong": 1.0}


def draw_pixels(n, rng, shift=0.0):
    """Latent state (C, L, s, zenith) of n pixels; shift 0 = training season, 1 = autumn."""
    u = rng.random((n, 4))
    return (1 - shift) * (LO_IN + (HI_IN - LO_IN) * u) + shift * (LO_OUT + (HI_OUT - LO_OUT) * u)


def bands(z):
    """Six reflectances and cos(zenith). A two-stream-like teaching formula."""
    C, L, s, th = z.T
    mu = np.cos(np.radians(th))
    q = np.sqrt(1 - 0.93 * np.exp(-ABSORB * C[:, None]))
    r_inf = (1 - q) / (1 + q)
    t = np.exp(-0.5 * q * L[:, None] * (1 + 1 / mu[:, None]))
    return np.column_stack([r_inf * (1 - t) + SOIL * s[:, None] * t, mu])


def fluorescence(z):
    """The noise-free target. A teaching formula: light absorbed times a saturating yield."""
    C, L, s, th = z.T
    mu = np.cos(np.radians(th))
    return 4.5 * mu * (1 - np.exp(-0.5 * L / mu)) * C / (C + 15)


rng = np.random.default_rng(35)
ref = bands(draw_pixels(20_000, rng))
X_MEAN, X_SD = ref.mean(0), ref.std(0)
scale_x = lambda b: torch.tensor((b - X_MEAN) / X_SD)

X, Y = [], []
for _ in range(R):
    z = draw_pixels(N, rng)
    X.append((bands(z) - X_MEAN) / X_SD)
    Y.append(fluorescence(z) - Y0 + SIGMA * rng.standard_normal(N))
X, Y = torch.tensor(np.array(X)), torch.tensor(np.array(Y))          # (R, N, 7), (R, N)
z = draw_pixels(200, rng)
X_VAL, y_val = scale_x(bands(z)), fluorescence(z) - Y0 + SIGMA * rng.standard_normal(200)
X_TEST, g_test, y_test = {}, {}, {}
for name, sh in SETS.items():
    z = draw_pixels(1000, rng, sh)
    X_TEST[name], g_test[name] = scale_x(bands(z)), fluorescence(z) - Y0
    y_test[name] = g_test[name] + SIGMA * rng.standard_normal(1000)


def init_nets(B, d, k, gen, h=WIDTH):
    """A stack of B networks d -> h -> h -> k as a list [W1, b1, W2, b2, W3, b3]; weights N(0, 1/fan-in)."""
    P = []
    for i, o in ((d, h), (h, h), (h, k)):
        P += [torch.randn(B, i, o, generator=gen) / i**0.5, torch.zeros(B, 1, o)]
    return P


def features(P, x):
    """Last hidden layer: (B, n, h)."""
    return torch.tanh(torch.tanh(x @ P[0] + P[1]) @ P[2] + P[3])


def outputs(P, x):
    return features(P, x) @ P[4] + P[5]


def predict(P, x):
    """Scalar output of each network of the stack: array (B, n)."""
    return outputs(P, x)[..., 0].numpy()


def squared_loss(out, y):
    return 0.5 * ((out[..., 0] - y) ** 2).mean(1).sum()


def train(P, X, Y, epochs, lr, gen, decay=A_PRIOR * SIGMA**2 / N, batch=25, momentum=0.9, constant=False,
          snapshots=False, loss_fn=squared_loss):
    """SGD with momentum on each network of the stack. Cosine decay of the step, or a constant step.
    With snapshots=True also returns the weights after every epoch."""
    P = [p.clone().requires_grad_() for p in P]
    V = [torch.zeros_like(p) for p in P]
    B, n = Y.shape
    per_epoch, k, snaps = n // batch, 0, []
    rows = torch.arange(B)[:, None]
    for _ in range(epochs):
        order = torch.argsort(torch.rand(B, n, generator=gen), 1)
        for j in range(per_epoch):
            i = order[:, j * batch:(j + 1) * batch]
            loss = loss_fn(outputs(P, X[rows, i]), Y[rows, i]) + 0.5 * decay * sum((p**2).sum() for p in P)
            G = torch.autograd.grad(loss, P)
            step = lr if constant else lr * 0.5 * (1 + np.cos(np.pi * k / (epochs * per_epoch)))
            k += 1
            with torch.no_grad():
                for p, v, g in zip(P, V, G):
                    v.mul_(momentum).add_(g)
                    p.sub_(step * v)
        if snapshots:
            snaps.append([p.detach().clone() for p in P])
    P = [p.detach() for p in P]
    return (P, snaps) if snapshots else P


pick = lambda P, idx: [p[idx] for p in P]                            # a sub-stack
repeat = lambda A, m: A.repeat_interleave(m, 0)

# %%
LR, EPOCHS, M_ENS = 0.05, 300, 5
gen = torch.Generator().manual_seed(350)
P_INIT = init_nets(R * M, 7, 1, gen)
t0 = time.time()
P_FULL = train(P_INIT, repeat(X, M), repeat(Y, M), EPOCHS, LR, gen)  # M networks for each of R training sets
f_full = {s: predict(P_FULL, X_TEST[s]).reshape(R, M, -1) for s in SETS}
FIRST = torch.arange(R) * M                                          # network 0 of each training set
n_par = sum(p[0].numel() for p in P_FULL)
train_rms = float(((outputs(P_FULL, repeat(X, M))[..., 0] - repeat(Y, M)) ** 2).mean().sqrt())
results["task"] = dict(n_par=n_par, train_rms=train_rms, sd_target=float(Y.std()),
                       mean_F={s: float(g_test[s].mean() + Y0) for s in SETS})
print(f"{R * M} networks of {n_par} weights trained in {time.time() - t0:.0f} s; rms training residual {train_rms:.3f} (noise {SIGMA})")

# %% [markdown]
# ## A1. What an ensemble averages away, and what its spread measures
#
# For members $f_1, \dots, f_M$, their mean $\bar f$ and a target $y$, the notes derive
# $(\bar f - y)^2 = \overline{(f_m - y)^2} - \overline{(f_m - \bar f)^2}$ (average error minus ambiguity).
#
# 1. Write `ambiguity`. Check the identity on the test set.
# 2. The expectation over training sets and initialisations is $\mathbb E(\bar f - g)^2 = b^2 + v_\text{data} + v_\text{init}/M$. Write `bias_variance`, with unbiased estimates of the three terms at each test point from the array `f[r, m, i]`. Members of one training set differ in initialisation and minibatch order; $v_\text{data}$ is the variance over training sets of the *expected* member.
# 3. Compare, per test set, the error of the ensemble mean with $\sqrt{v_\text{init}}$, which is what the members' spread estimates.

# %%
def ambiguity(f, y):
    """f: (M, n) members, y: (n,). Returns (error of the mean, mean error of the members, ambiguity), averaged over n."""
    # >>> SOLUTION
    fbar = f.mean(0)
    return float(((fbar - y) ** 2).mean()), float(((f - y) ** 2).mean()), float(((f - fbar) ** 2).mean())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def bias_variance(f, g):
    """f: (R, M, n), g: (n,) noise-free target. Unbiased estimates (b2, v_data, v_init), averaged over n."""
    # >>> SOLUTION
    R_, M_, _ = f.shape
    v_init = f.var(1, ddof=1).mean(0)                                # within a training set
    means = f.mean(1)                                                # (R, n): variance v_data + v_init / M
    v_means = means.var(0, ddof=1)
    b2 = (means.mean(0) - g) ** 2 - v_means / R_
    return float(b2.mean()), float((v_means - v_init / M_).mean()), float(v_init.mean())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


results["a1"] = {}
e_bar, e_mem, amb = ambiguity(f_full["in"][0], y_test["in"])
results["a1"]["identity"] = dict(e_bar=e_bar, e_mem=e_mem, amb=amb)
print(f"identity, training set 0: {e_bar:.6f} = {e_mem:.6f} - {amb:.6f}   (difference {e_bar - e_mem + amb:.1e})")
print(f"{'':8s}{'rms bias':>9s}{'sd data':>9s}{'sd init':>9s} | rms error:{'one net':>9s}{f'M = {M}':>8s}{'M -> inf':>9s} | {'data + bias share':>18s}")
for s in SETS:
    b2, vd, vi = bias_variance(f_full[s], g_test[s])
    err1 = np.sqrt(((f_full[s] - g_test[s]) ** 2).mean())
    errM = np.sqrt(((f_full[s].mean(1) - g_test[s]) ** 2).mean())
    share = (b2 + vd) / (b2 + vd + vi)
    results["a1"][s] = dict(b2=b2, v_data=vd, v_init=vi, err1=float(err1), errM=float(errM), floor=float(np.sqrt(b2 + vd)), share=share)
    print(f"{s:8s}{np.sqrt(max(b2, 0)):9.3f}{np.sqrt(vd):9.3f}{np.sqrt(vi):9.3f} | {'':10s}{err1:9.3f}{errM:8.3f}{np.sqrt(b2 + vd):9.3f} | {share:18.2f}")

# %% [markdown]
# **Stop and explain.** Which part of the error does a larger ensemble remove? If you read the spread of the members as the standard uncertainty of $\bar f$, by what factor are you wrong in each test set? What change to the training of the members would make the spread contain $v_\text{data}$?

# %% [markdown] solution
# **Answer.** More members remove $v_\text{init}/M$ and nothing else. Bias and the variance due to the particular 150 pixels are common to all members of a training set. Together they are 75 to 82 % of the mean squared error of one network here, so the error of eight members is already close to the limit of infinitely many. The spread estimates $\sqrt{v_\text{init}}$, which is smaller than the error of the mean by a factor of 2.2 in distribution and about 2 under either shift. It measures how repeatable the training is, not how well the function is known. To bring the data into it, each member must see different data: a bootstrap sample, or its own noisy copy of the targets with a pull towards its own initial weights (Week 3.4, sample-then-optimise). Neither brings in the bias, which is the largest term under the strong shift.

# %% [markdown]
# ## A2. A pool of calibrated forecasts is not calibrated
#
# An event happens, $Y = 1$, if $A + B + \varepsilon > 0$ with $A, B, \varepsilon$ independent standard normal. Forecaster 1 sees only $A$ and forecaster 2 only $B$. Each states its exact conditional probability, $P_1 = \Phi(A/\sqrt2)$, $P_2 = \Phi(B/\sqrt2)$: both are calibrated. The pool is $\bar P = (P_1 + P_2)/2$.
#
# The notes show that the regression slope of $Y$ on $\bar P$ is $1 + \mathbb E[\text{ambiguity}]/\mathbb V[\bar P]$. Estimate the slope, the calibration error (`ev.ece_debiased`) and the logarithmic score (`ev.log_score_binary`) for the forecasters and the pool.

# %%
def slope_and_prediction(P, y):
    """P: (M, n) member probabilities. Returns (slope of y on the pool, 1 + mean ambiguity / variance of the pool)."""
    # >>> SOLUTION
    pbar = P.mean(0)
    amb = ((P - pbar) ** 2).mean()
    return float(np.cov(y, pbar)[0, 1] / pbar.var(ddof=1)), float(1 + amb / pbar.var())
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


rng_a2 = np.random.default_rng(352)
za, zb, ze = rng_a2.standard_normal((3, 400_000))
y_ev = (za + zb + ze > 0).astype(float)
P_mem = np.stack([stats.norm.cdf(za / 2**0.5), stats.norm.cdf(zb / 2**0.5)])
slope, slope_pred = slope_and_prediction(P_mem, y_ev)
member_slope = [float(np.cov(y_ev, p)[0, 1] / p.var(ddof=1)) for p in P_mem]
pool = P_mem.mean(0)
near = abs(pool - 0.75) < 0.02
results["a2"] = a = dict(slope=slope, slope_pred=slope_pred, member_slope=member_slope, var_member=float(P_mem[0].var()),
                         ece_member=ev.ece_debiased(P_mem[0], y_ev), ece_pool=ev.ece_debiased(pool, y_ev),
                         ls_member=float(ev.log_score_binary(P_mem[0], y_ev).mean()), ls_pool=float(ev.log_score_binary(pool, y_ev).mean()),
                         freq_at_075=float(y_ev[near].mean()))
print(f"slope of Y on the forecast: members {member_slope[0]:.3f}, {member_slope[1]:.3f}; pool {slope:.3f} (predicted {slope_pred:.3f})")
print(f"calibration error (root of the debiased square): member {a['ece_member']:.4f}, pool {a['ece_pool']:.4f}")
print(f"log score: member {a['ls_member']:.4f}, pool {a['ls_pool']:.4f};  when the pool says 0.75 the event happens in {a['freq_at_075']:.2f}")

# %% [markdown]
# **Stop and explain.** The pool is miscalibrated and has the better logarithmic score. How can both be true? In which direction is the pool wrong, and what would repair it?

# %% [markdown] solution
# **Answer.** The pool combines two sources of information, so its forecasts separate events from non-events better than either member; but it states less than it knows. Each member leans towards one half because it ignores the other's evidence, and the average of two cautious statements is no bolder than they are. Here the gain in information outweighs the loss of calibration in the score. The error is under-confidence: the slope is 2, and when the pool says 0.75 the event happens in 98 % of the cases. A monotone recalibration on held-out cases (Week 2.8) repairs it. Networks of a deep ensemble are often over-confident to begin with, and then the same pull towards the centre improves calibration. Whether pooling helps calibration depends on the members.

# %% [markdown]
# ## A3. What constant-step SGD samples
#
# SWAG reads the cloud of SGD iterates as a posterior. Test that on a model with a known posterior: freeze the features of one trained network and run plain SGD (no momentum) on the last layer. Loss per pixel $\mathcal L(\mathbf w) = \tfrac{1}{2N}\lVert\mathbf y - \Phi\mathbf w\rVert^2 + \tfrac{a\sigma^2}{2N}\lVert\mathbf w\rVert^2$, Hessian $H$ with eigenvalues $h_k$. The posterior variance along eigenvector $k$ is $\sigma^2/(Nh_k)$.
#
# Write the stationary variance of SGD with step $\eta$ along each eigenvector, when the minibatch gradient has variance $c_k$ there, independent between steps (notes, Result 4). The simulation is given, with minibatches drawn independently and with the usual reshuffling of each epoch.

# %%
def sgd_stationary_variance(eta, h, c):
    # >>> SOLUTION
    return eta * c / (h * (2 - eta * h))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


Phi = np.column_stack([features(pick(P_FULL, FIRST[:1]), X[0])[0].numpy(), np.ones(N)])
y0 = Y[0].numpy()
p_last, shrink = Phi.shape[1], A_PRIOR * SIGMA**2 / N
H = Phi.T @ Phi / N + shrink * np.eye(p_last)
w_hat = np.linalg.solve(H, Phi.T @ y0 / N)
h_eig, U = np.linalg.eigh(H)
h_eig, U = h_eig[::-1], U[:, ::-1]
per_pixel = Phi * (Phi @ w_hat - y0)[:, None]                        # gradient of each pixel at the optimum
ETA, BATCH, SGD_EPOCHS = 0.05, 25, 1000
c_k = ((per_pixel - per_pixel.mean(0)) @ U).var(0) / BATCH
v_theory = sgd_stationary_variance(ETA, h_eig, c_k)
v_post = SIGMA**2 / (N * h_eig)


def run_sgd(shuffled, chains=100, seed=353):
    """Mean squared deviation from the optimum along each eigenvector, over the second half of the run."""
    r_, acc, n_acc = np.random.default_rng(seed), 0.0, 0
    W = np.tile(w_hat, (chains, 1))
    for e in range(SGD_EPOCHS):
        idx = np.argsort(r_.random((chains, N)), 1) if shuffled else r_.integers(0, N, (chains, N))
        for j in range(N // BATCH):
            i = idx[:, j * BATCH:(j + 1) * BATCH]
            F_ = Phi[i]
            res_ = (F_ @ W[:, :, None])[:, :, 0] - y0[i]
            W = W - ETA * ((res_[:, None, :] @ F_)[:, 0] / BATCH + shrink * W)
        if e >= SGD_EPOCHS // 2 and e % 10 == 0:
            acc, n_acc = acc + (((W - w_hat) @ U) ** 2).mean(0), n_acc + 1
    return acc / n_acc


v_iid, v_shuf = run_sgd(False), run_sgd(True)
k_show = [0, 1, 2, 4, 7, 10]                                         # the slowest of these relaxes well within the run
results["a3"] = dict(h=h_eig[k_show], iid=v_iid[k_show], shuffled=v_shuf[k_show], theory=v_theory[k_show], posterior=v_post[k_show],
                     h_min=float(h_eig[-1]), steps=SGD_EPOCHS * (N // BATCH))
print(f"{'k':>3s}{'h_k':>10s}{'posterior':>12s}{'theory':>11s}{'SGD, iid':>11s}{'reshuffled':>12s}{'sd ratio iid/post':>19s}")
for k in k_show:
    print(f"{k:3d}{h_eig[k]:10.4f}{v_post[k]:12.2e}{v_theory[k]:11.2e}{v_iid[k]:11.2e}{v_shuf[k]:12.2e}{np.sqrt(v_iid[k] / v_post[k]):19.3f}")

# %% [markdown]
# **Stop and explain.** The posterior variance grows by orders of magnitude down the table; the SGD variance hardly changes. Why? What does this predict for the spread of SWAG on inputs unlike the training data? What does reshuffling do?

# %% [markdown] solution
# **Answer.** The gradient noise comes from the residuals multiplied by the features, and the curvature comes from the same features: $c_k$ is nearly proportional to $h_k$, so $c_k/h_k$ is nearly constant and the iterates form a nearly round cloud, with a radius set by step and batch size. The posterior is narrow where the curvature is large and wide where it is small: its variance grows 280-fold down the table, while that of SGD stays within a factor of 1.5. SGD noise is weak in the directions the data hardly touch, and these are the directions that matter for unlike inputs. The spread of SWAG should respond little to a shift. Reshuffling makes the noise of an epoch nearly cancel, because every pixel is used exactly once; the cloud shrinks by a factor of 5 in variance along the stiffest direction and by a factor of several hundred along the last three. Reading the iterates as the posterior needs independent minibatches, a tuned step, and gradient noise that does not follow the curvature. None of the three holds here.

# %% [markdown]
# ## A4. SWAG from scratch
#
# From $T$ snapshots $\theta_1, \dots, \theta_T$ (one per epoch at constant step): the mean $\theta_\text{SWA}$; the diagonal $\Sigma_\text{diag} = \overline{\theta^2} - \theta_\text{SWA}^2$; the last $K$ deviations $D$ with columns $\theta_i - \theta_\text{SWA}$. A sample is
# $$\tilde\theta = \theta_\text{SWA} + \tfrac{1}{\sqrt2}\Sigma_\text{diag}^{1/2}\mathbf z_1 + \tfrac{1}{\sqrt{2(K - 1)}}\,D\,\mathbf z_2 .$$
# (Maddox et al. take deviations from the running mean; this lab uses the final mean, which makes the algebra of the notes exact.)
#
# Write `swag_fit` and `swag_sample` for stacks of networks. First test them on a small Gaussian cloud: the covariance of the samples must be half the diagonal plus half the sample covariance.

# %%
def swag_fit(snaps, K):
    """snaps: list of T weight lists. Returns (mean, diag, D), each a list over the weight arrays; D[i] has a leading axis K."""
    # >>> SOLUTION
    stacks = [torch.stack([s[i] for s in snaps]) for i in range(len(snaps[0]))]
    mean = [s.mean(0) for s in stacks]
    diag = [((s - m) ** 2).mean(0) for s, m in zip(stacks, mean)]
    return mean, diag, [s[-K:] - m for s, m in zip(stacks, mean)]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def swag_sample(fit, gen):
    """One weight sample for every network of the stack. Each network has its own z2 of length K, shared by all its weights."""
    # >>> SOLUTION
    mean, diag, D = fit
    K, B = D[0].shape[:2]
    z2 = torch.randn(K, B, generator=gen)
    return [m + (d / 2).sqrt() * torch.randn(m.shape, generator=gen)
            + torch.einsum("kb,kb...->b...", z2, dev) / (2 * (K - 1)) ** 0.5 for m, d, dev in zip(mean, diag, D)]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


gen_a4 = torch.Generator().manual_seed(354)
L_true = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.5, 1.0]])
cloud = torch.randn(20, 3, generator=gen_a4) @ L_true.T
fit_toy = swag_fit([[c[None]] for c in cloud], K=20)
draws = torch.cat([swag_sample(fit_toy, gen_a4)[0] for _ in range(40_000)])
S_emp = torch.cov(cloud.T)
target_cov = 0.5 * 19 / 20 * torch.diag(torch.diag(S_emp)) + 0.5 * S_emp
corr = lambda C: float(C[0, 1] / (C[0, 0] * C[1, 1]) ** 0.5)
results["a4"] = dict(err=float((torch.cov(draws.T) - target_cov).abs().max()), corr_cloud=corr(S_emp), corr_swag=corr(torch.cov(draws.T)))
print(f"largest error of the covariance {results['a4']['err']:.3f}; correlation of weights 1 and 2: cloud {corr(S_emp):.3f}, SWAG samples {corr(torch.cov(draws.T)):.3f}")

# %% [markdown]
# ### The step size of SWAG, chosen on validation data
#
# Budget 300 epochs: 200 to reach a solution, then 100 at constant step with one snapshot per epoch, $K = 20$, 30 samples. The step of the collection phase sets the size of the cloud, so it is a tuning parameter of the uncertainty. Choose it by the logarithmic score on the validation set (in distribution: the only data you would have).

# %%
def run_swag(P_start, X_, Y_, epochs, lr, gen, inputs, K=20, S=30):
    """Collect snapshots at constant step, fit SWAG. Returns the sampled outputs {name: (S, B, n)}, the fit and the snapshots."""
    _, snaps = train(P_start, X_, Y_, epochs, lr, gen, constant=True, snapshots=True)
    fit = swag_fit(snaps, min(K, epochs))
    draws_ = [swag_sample(fit, gen) for _ in range(S)]
    return {s: np.stack([predict(q, x) for q in draws_]) for s, x in inputs.items()}, fit, snaps


INPUTS = dict(X_TEST, val=X_VAL)
P_200 = train(pick(P_INIT, FIRST), X, Y, 200, LR, gen)
swag_runs, val_score, swag_spread = {}, {}, {}
for lr_s in (0.01, 0.05, 0.1, 0.2, 0.4):
    f_s, fit_s, snaps_s = run_swag(P_200, X, Y, 100, lr_s, torch.Generator().manual_seed(355), INPUTS)
    if not np.isfinite(f_s["val"]).all():
        print(f"step {lr_s:5.2f}: diverged")
        continue
    val_score[lr_s] = float(ev.log_score_gaussian(f_s["val"].mean(0), np.sqrt(SIGMA**2 + f_s["val"].var(0, ddof=1)), y_val).mean())
    swag_runs[lr_s] = (f_s, fit_s, snaps_s)
    swag_spread[lr_s] = {s: float(np.sqrt(f_s[s].var(0, ddof=1).mean())) for s in SETS}
    print(f"step {lr_s:5.2f}: validation log score {val_score[lr_s]:7.3f}; rms spread " + ", ".join(f"{s} {v:.3f}" for s, v in swag_spread[lr_s].items()))
LR_SWAG = min(val_score, key=val_score.get)
results["a4"].update(lr_swag=LR_SWAG, val_score={str(k): v for k, v in val_score.items()}, spread={str(k): v for k, v in swag_spread.items()})
print("chosen step:", LR_SWAG)

# %% [markdown]
# **Stop and explain.** Compare the growth of the spread from "in" to "strong" with the growth of the error in A1. Is this what A3 predicted? Why can the validation set not reveal it?

# %% [markdown] solution
# **Answer.** The size of the spread is a setting: a step 20 times larger gives a spread 9 times larger, and the largest step diverges. At the chosen step the spread grows by a factor of 1.3 from "in" to "strong", while the error of one network grows by a factor of 5.8. This is A3 in a non-linear network: the iterates move in the directions the training data excite. The validation set cannot reveal it, because in distribution the tuned spread (0.064) is as large as the error (0.063).

# %% [markdown]
# ## A5. Last-layer Laplace from scratch
#
# Treat the trained hidden layers as a fixed feature map $\boldsymbol\phi(x)$, with a 1 appended for the bias. The network is then Bayesian linear regression (Week 1.9): $V_N = (aI + \Phi^\top\Phi/\sigma^2)^{-1}$, and the variance of $f$ at $x_\ast$ is $\boldsymbol\phi_\ast^\top V_N\boldsymbol\phi_\ast$. Use the trained network's own output as the mean, as is usual.
#
# 1. Write `last_layer_posterior` and `last_layer_variance` for a stack of networks.
# 2. Write `evidence_precision`: the fixed point $a = \gamma/\mathbf m_N^\top\mathbf m_N$ of Week 1.9, with known $\sigma$.
# 3. Compare with the full linearised (GLM) variance of Week 3.4 at the same $a$, given below in its function-space form.

# %%
def with_bias(F_):
    return torch.cat([F_, torch.ones_like(F_[..., :1])], -1)


def last_layer_posterior(F_, Y_, a):
    """F_: (B, N, p) features, a: number or (B,). Returns m_N (B, p) and V_N (B, p, p)."""
    a = torch.as_tensor(a, dtype=F_.dtype).expand(len(F_))
    # >>> SOLUTION
    V = torch.linalg.inv(a[:, None, None] * torch.eye(F_.shape[-1]) + F_.transpose(1, 2) @ F_ / SIGMA**2)
    return (V @ (F_.transpose(1, 2) @ Y_[..., None]))[..., 0] / SIGMA**2, V
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def last_layer_variance(P, X_, Y_, x_new, a=A_PRIOR):
    """Variance of f at x_new for each network of the stack: array (B, n)."""
    # >>> SOLUTION
    _, V = last_layer_posterior(with_bias(features(P, X_)), Y_, a)
    F_new = with_bias(features(P, x_new))
    return ((F_new @ V) * F_new).sum(-1).numpy()
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def evidence_precision(F_, Y_, n_iter=200):
    """Maximise the evidence over the prior precision of the last layer, sigma known. Returns (a, gamma), each (B,)."""
    # >>> SOLUTION
    a = torch.ones(len(F_))
    for _ in range(n_iter):
        m, V = last_layer_posterior(F_, Y_, a)
        gamma = F_.shape[-1] - a * torch.diagonal(V, 0, 1, 2).sum(-1)
        a = gamma / (m**2).sum(-1)
    return a, gamma
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def full_glm_variance(P1, X1, x_new, a=A_PRIOR):
    """Week 3.4, Result 2(b): all weights, one network (a stack of length 1)."""
    f_one = lambda p, x: outputs(p, x[None, None])[0, 0, 0]
    jac = torch.func.vmap(torch.func.grad(f_one), (None, 0))
    J, Js = (torch.cat([j.reshape(len(x), -1) for j in jac(P1, x)], 1) for x in (X1, x_new))
    c = Js @ J.T / a
    return ((Js**2).sum(1) / a - (c * torch.linalg.solve(J @ J.T / a + SIGMA**2 * torch.eye(len(X1)), c.T).T).sum(1)).numpy()


P_ONE = pick(P_FULL, FIRST)
F_tr = with_bias(features(P_ONE, X))
a_ev, gam_ev = evidence_precision(F_tr, Y)
_, V1 = last_layer_posterior(F_tr, Y, A_PRIOR)
gam_1 = p_last - A_PRIOR * torch.diagonal(V1, 0, 1, 2).sum(-1)
results["a5"] = dict(gamma=float(gam_1.mean()), a_ev=[float(a_ev.min()), float(np.median(a_ev)), float(a_ev.max())], gamma_ev=float(gam_ev.mean()))
print(f"prior precision 1: {float(gam_1.mean()):.1f} of {p_last} last-layer weights determined; "
      f"evidence: a = {np.median(a_ev):.1f} (median; {float(a_ev.min()):.1f} to {float(a_ev.max()):.1f}), {float(gam_ev.mean()):.1f} determined")
v_glm = {}
print(f"rms sd of f {'':4s}{'last layer':>11s}{'evidence a':>12s}{'all weights':>12s}{'error of f':>12s}   share of points with last-layer variance above the full one")
for s in SETS:
    v_ll, v_lle = last_layer_variance(P_ONE, X, Y, X_TEST[s]), last_layer_variance(P_ONE, X, Y, X_TEST[s], a_ev)
    v_glm[s] = np.stack([full_glm_variance(pick(P_ONE, slice(r, r + 1)), X[r], X_TEST[s]) for r in range(R)])
    err = np.sqrt(((f_full[s][:, 0] - g_test[s]) ** 2).mean())
    viol = float((v_ll > v_glm[s] * (1 + 1e-8)).mean())
    results["a5"][s] = dict(ll=float(np.sqrt(v_ll.mean())), ll_ev=float(np.sqrt(v_lle.mean())), full=float(np.sqrt(v_glm[s].mean())), err=float(err), violations=viol)
    print(f"{s:16s}{np.sqrt(v_ll.mean()):11.3f}{np.sqrt(v_lle.mean()):12.3f}{np.sqrt(v_glm[s].mean()):12.3f}{err:12.3f}   {viol:.3f}")
ray = X_TEST["strong"].mean(0)
far = {k: float(np.sqrt(last_layer_variance(P_ONE, X, Y, k * ray[None]).mean())) for k in (1, 3, 10, 100, 1000)}
results["a5"]["far"] = {str(k): v for k, v in far.items()}
print("last-layer sd along the ray through the centre of the strong shift, at multiples of its distance:", {k: round(v, 2) for k, v in far.items()})

# %% [markdown]
# **Stop and explain.** The last-layer variance is nowhere above the full one. Is that luck? What happens to it far away, and why? The evidence prefers a different prior precision from the one used in training: what does it do to the band under shift?

# %% [markdown] solution
# **Answer.** It is a theorem (notes, Result 6): at equal prior precision, freezing the lower layers removes a positive semi-definite part of the prior kernel, and a posterior variance cannot grow when that happens. Far away the tanh features saturate, $\boldsymbol\phi$ tends to a fixed vector and the variance to a constant: the method cannot express "further". The evidence is computed from the training set and prefers a precision near 30, because 21.6 determined weights with small values fit these data. The larger precision narrows the band from 0.065 to 0.042 in distribution and from 0.357 to 0.148 under the strong shift. Where the data are silent the width is a statement of the prior, and no quantity computed in distribution can check it.

# %% [markdown]
# ## B1. The comparison, at a stated cost
#
# Every method is scored with the same predictive form, $\mathcal N\big(\text{mean},\ \sigma^2 + \text{variance of } f\big)$, with the mean and variance over members or samples. Training cost is counted in **passes of a network through its training set** (epochs), summed over networks. Three budgets: 300 (equal cost), 60 (equal cost, tight) and 1500 (five times the cost). For 300: one network for 300 epochs; five members for 60 each; SWAG 200 + 100; last-layer Laplace after 300.
#
# Write `combine` (mean and variance of $f$ from members with their own variances: law of total variance), `scoreboard_row`, and the paired differences. Read the table before you read the next cell.

# %%
def combine(f, v=0.0):
    """f: (M, ...) member means, v: member variances of f (same shape, or 0). Mean and variance of f over the mixture."""
    # >>> SOLUTION
    return f.mean(0), f.var(0, ddof=1) + np.mean(v + 0 * f, axis=0)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def scoreboard_row(mean, var, s):
    """Scores on test set s for a mean and variance of f of shape (R, n). 'ls' and 'crps' hold one mean score per training set."""
    # >>> SOLUTION
    sd, y, q = np.sqrt(SIGMA**2 + var), y_test[s], stats.norm.ppf(0.975)
    return dict(ls=ev.log_score_gaussian(mean, sd, y).mean(1), crps=ev.crps_gaussian(mean, sd, y).mean(1),
                cov=ev.coverage(mean - q * sd, mean + q * sd, y)["coverage"],
                rmse=float(np.sqrt(((mean - g_test[s]) ** 2).mean())), spread=float(np.sqrt(var.mean())))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def members(P, x):
    """Outputs of a stack of R * M_ENS networks as (M_ENS, R, n)."""
    return predict(P, x).reshape(R, M_ENS, -1).transpose(1, 0, 2)


gen_b = torch.Generator().manual_seed(356)
FIVE = (torch.arange(R)[:, None] * M + torch.arange(M_ENS)).ravel()   # members 0..4 of each training set
X5, Y5 = repeat(X, M_ENS), repeat(Y, M_ENS)
P_5x300 = pick(P_FULL, FIVE)
P_5x60 = train(pick(P_INIT, FIVE), X5, Y5, 60, LR, gen_b)
P_5x12 = train(pick(P_INIT, FIVE), X5, Y5, 12, LR, gen_b)
P_60 = pick(P_5x60, torch.arange(R) * M_ENS)
f_swag60, _, _ = run_swag(train(pick(P_INIT, FIRST), X, Y, 40, LR, gen_b), X, Y, 20, LR_SWAG, gen_b, X_TEST)
f_multi, _, _ = run_swag(train(pick(P_INIT, FIVE), X5, Y5, 200, LR, gen_b), X5, Y5, 100, LR_SWAG, gen_b, X_TEST)

one = lambda P: {s: (predict(P, x), np.zeros((R, len(x)))) for s, x in X_TEST.items()}
ens = lambda P: {s: combine(members(P, x)) for s, x in X_TEST.items()}
lap = lambda P, a=A_PRIOR: {s: (predict(P, x), last_layer_variance(P, X, Y, x, a)) for s, x in X_TEST.items()}
v5 = {s: last_layer_variance(P_5x300, X5, Y5, x).reshape(R, M_ENS, -1).transpose(1, 0, 2) for s, x in X_TEST.items()}
pred = {                                                             # (cost, method) -> {set: (mean, variance of f)}
    (60, "one network"): one(P_60), (60, "ensemble 5 x 12"): ens(P_5x12),
    (60, "SWAG 40 + 20"): {s: combine(f_swag60[s]) for s in SETS}, (60, "last-layer Laplace"): lap(P_60),
    (300, "one network"): one(P_ONE), (300, "ensemble 5 x 60"): ens(P_5x60),
    (300, "SWAG 200 + 100"): {s: combine(swag_runs[LR_SWAG][0][s]) for s in SETS}, (300, "last-layer Laplace"): lap(P_ONE),
    (300, "last-layer, evidence a"): lap(P_ONE, a_ev), (300, "full GLM"): {s: (predict(P_ONE, X_TEST[s]), v_glm[s]) for s in SETS},
    (1500, "ensemble 5 x 300"): ens(P_5x300),
    (1500, "5 x SWAG"): {s: combine(f_multi[s].reshape(30, R, M_ENS, -1).transpose(0, 2, 1, 3).reshape(30 * M_ENS, R, -1)) for s in SETS},
    (1500, "5 x last-layer Laplace"): {s: combine(members(P_5x300, X_TEST[s]), v5[s]) for s in SETS}}

table = {key: {s: scoreboard_row(*pred[key][s], s) for s in SETS} for key in pred}
se = lambda d: float(np.std(d, ddof=1) / len(d) ** 0.5)
results["b1"] = {f"{c}|{m}": {s: dict(ls=float(q["ls"].mean()), ls_se=se(q["ls"]), crps=float(q["crps"].mean()), cov=q["cov"],
                                      rmse=q["rmse"], spread=q["spread"]) for s, q in t.items()} for (c, m), t in table.items()}
for s in SETS:
    print(f"\n{s.upper():8s}{'cost':>6s}  {'method':24s}{'log score':>17s}{'CRPS':>8s}{'coverage':>10s}{'error of mean':>15s}{'spread':>8s}")
    for key, t in results["b1"].items():
        q, (c, m) = t[s], key.split("|")
        print(f"{'':8s}{c:>6s}  {m:24s}{q['ls']:9.3f} ± {q['ls_se']:.3f}{q['crps']:8.4f}{q['cov']:10.3f}{q['rmse']:15.3f}{q['spread']:8.3f}")

# %% [markdown]
# Two methods trained on the same data have correlated scores, so compare them in pairs: the mean difference in logarithmic score and its standard error over the 12 training sets. Negative: the first is better.

# %%
PAIRS = {"ens - one, 60": ((60, "ensemble 5 x 12"), (60, "one network")), "ens - one, 300": ((300, "ensemble 5 x 60"), (300, "one network")),
         "SWAG - one, 300": ((300, "SWAG 200 + 100"), (300, "one network")), "last - one, 300": ((300, "last-layer Laplace"), (300, "one network")),
         "ens - SWAG, 300": ((300, "ensemble 5 x 60"), (300, "SWAG 200 + 100")), "ens - last, 300": ((300, "ensemble 5 x 60"), (300, "last-layer Laplace")),
         "ens 1500 - 300": ((1500, "ensemble 5 x 300"), (300, "ensemble 5 x 60")), "5 x last - ens": ((1500, "5 x last-layer Laplace"), (1500, "ensemble 5 x 300"))}
results["b1_pairs"] = {}
print(f"{'':18s}" + "".join(f"{s:>19s}" for s in SETS))
for name, (k1, k2) in PAIRS.items():
    # >>> SOLUTION
    diffs = {s: table[k1][s]["ls"] - table[k2][s]["ls"] for s in SETS}
    # === STUB
    #| diffs = ...   # TODO: {set: array of 12 paired differences}
    # <<< END
    results["b1_pairs"][name] = {s: [float(d.mean()), se(d)] for s, d in diffs.items()}
    print(f"{name:18s}" + "".join(f"{d.mean():11.3f} ± {se(d):.3f}" for d in diffs.values()))

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
SHOW = ["300|one network", "300|SWAG 200 + 100", "300|ensemble 5 x 60", "300|last-layer Laplace", "300|full GLM", "1500|ensemble 5 x 300", "1500|5 x last-layer Laplace"]
for ax, (s, title) in zip(axes, (("in", "In distribution"), ("mild", "Mild shift"), ("strong", "Strong shift"))):
    for i, key in enumerate(SHOW):
        q = results["b1"][key][s]
        ax.plot([q["rmse"], q["spread"]], [i, i], color="0.8", zorder=1)
        ax.scatter(q["rmse"], i, color="#1f6f8b", zorder=2, label="error of the mean" if i == 0 else None)
        ax.scatter(q["spread"], i, color="#d1603d", marker="s", zorder=2, label="stated spread of f" if i == 0 else None)
    ax.set_title(title); ax.set_xlabel("rms, mW m⁻² nm⁻¹ sr⁻¹"); ax.set_xlim(left=-0.01)
    ax.set_yticks(range(len(SHOW)), ["{1} ({0})".format(*k.split("|")) for k in SHOW])
axes[0].invert_yaxis(); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.**
# 1. At equal cost, which method do you choose if flights stay in distribution, and how large is the gain over one network?
# 2. Does the ensemble's advantage survive the tight budget? What did five times the cost buy?
# 3. Which statement about "the best method under shift" does this table support, and which does it not?

# %% [markdown] solution
# **Answer.** 1. Last-layer Laplace or SWAG. Each improves the logarithmic score of one network by about 0.04 nats per pixel, and the two cannot be told apart. Five members at 60 epochs bring no resolvable gain ($-0.006 \pm 0.024$). The full GLM predictive is too wide in distribution and scores worse than a single network.
# 2. No. With 12 epochs per member the ensemble is worse than one network trained for 60, by $0.137 \pm 0.021$ in distribution: the under-trained members are wrong in similar ways, so their mean has an error of 0.095 and their spread is 0.039. Under the strong shift it is still the better of the two; under the mild shift its lead is not resolved. Five times the cost improves the ensemble by $0.046 \pm 0.014$ in distribution and $0.97 \pm 0.28$ under the strong shift; for the mild shift no difference is resolved. These are single comparisons out of 24 in this table; Week 4.13 shows that the two gains do not survive a correction for that number.
# 3. Supported: on this task, with the prior precision used in training, last-layer Laplace has the best logarithmic score at cost 300 under the strong shift, and its stated spread (0.357) is comparable with its error (0.426). The ensemble has the more accurate mean (0.363) and states a third of its error. Adding the two (cost 1500) is best under the strong shift. Not supported: "last-layer Laplace is the best method under shift". Its width there is set by the prior: with the precision chosen by the evidence, coverage falls from 0.89 to 0.54 and its score is no better than the ensemble's. Nothing available in distribution says which precision is right. It is also one task, one network size and one direction of shift.

# %% [markdown]
# ## B2. Does recalibration in distribution carry over?
#
# Multiply the predictive standard deviation of a method by one factor, fitted on the 200 validation pixels with `ev.fit_sigma_scale` (Week 2.8), and look at the coverage of 95 % intervals again. One factor per training set.

# %%
val_pred = {"one network": (predict(P_ONE, X_VAL), np.zeros((R, 200))), "ensemble 5 x 60": combine(members(P_5x60, X_VAL)),
            "SWAG 200 + 100": combine(swag_runs[LR_SWAG][0]["val"]),
            "last-layer Laplace": (predict(P_ONE, X_VAL), last_layer_variance(P_ONE, X, Y, X_VAL))}
results["b2"] = {}
print(f"{'':20s}{'factor':>8s}   coverage before -> after (nominal 0.95)")
for m, (mv, vv) in val_pred.items():
    # >>> SOLUTION
    factor = np.array([ev.fit_sigma_scale(mv[r], np.sqrt(SIGMA**2 + vv[r]), y_val) for r in range(R)])
    # === STUB
    #| factor = ...   # TODO: array of R factors
    # <<< END
    out = {}
    for s in SETS:
        mean, var = pred[300, m][s]
        out[s] = [float((abs(y_test[s] - mean) < 1.96 * k * np.sqrt(SIGMA**2 + var)).mean()) for k in (1.0, factor[:, None])]
    results["b2"][m] = dict(factor=float(factor.mean()), **out)
    print(f"{m:20s}{factor.mean():8.3f}   " + "   ".join(f"{s} {u_:.3f} -> {w_:.3f}" for s, (u_, w_) in out.items()))

# %% [markdown]
# **Stop and explain.** What does recalibration repair, and what does it leave?

# %% [markdown] solution
# **Answer.** It repairs the average width in distribution: one network and the ensemble, with coverage near 0.91, reach 0.95. It leaves the error under shift, because the factor was learned where the errors are small: the coverage of one network goes from 0.32 to 0.37 and that of the ensemble from 0.44 to 0.56 under the strong shift. A single factor rescales the band and cannot change where it opens. SWAG needs no factor, since its step was tuned on the same validation set, and fails in the same way.

# %% [markdown]
# ## B3. The same with library functions
#
# Two checks of your code against code you did not write.
#
# - `torch.optim.swa_utils.AveragedModel` keeps the running mean of the weights of a `torch.nn.Module`. Feed it the SWAG snapshots of one network: it must return your $\theta_\text{SWA}$.
# - Last-layer Laplace with known $\sigma$ is Gaussian-process regression on the features with a linear kernel (Week 3.4, Result 2b). Use `GaussianProcessRegressor` of scikit-learn with the kernel $a^{-1}\,\boldsymbol\phi\cdot\boldsymbol\phi'$, no optimiser and `alpha` equal to $\sigma^2$.

# %%
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct
from torch.optim.swa_utils import AveragedModel


def to_module(P, b=0):
    """Network b of a stack as a torch.nn.Sequential."""
    layers = []
    for i in (0, 2, 4):
        lin = torch.nn.Linear(P[i].shape[1], P[i].shape[2])
        with torch.no_grad():
            lin.weight.copy_(P[i][b].T); lin.bias.copy_(P[i + 1][b, 0])
        layers += [lin, torch.nn.Tanh()]
    return torch.nn.Sequential(*layers[:-1])


_, fit_lib, snaps_lib = swag_runs[LR_SWAG]
first = slice(0, 1)
# >>> SOLUTION
averaged = AveragedModel(to_module(snaps_lib[0]))
for s_ in snaps_lib:
    averaged.update_parameters(to_module(s_))
with torch.no_grad():
    diff_swa = float((averaged(X_TEST["in"])[:, 0] - outputs(pick(fit_lib[0], first), X_TEST["in"])[0, :, 0]).abs().max())
gp = GaussianProcessRegressor(ConstantKernel(1 / A_PRIOR) * DotProduct(sigma_0=0.0, sigma_0_bounds="fixed"), alpha=SIGMA**2, optimizer=None)
gp.fit(F_tr[0].numpy(), y0)
_, sd_gp = gp.predict(with_bias(features(pick(P_ONE, first), X_TEST["strong"]))[0].numpy(), return_std=True)
diff_ll = float(abs(sd_gp - np.sqrt(last_layer_variance(pick(P_ONE, first), X[:1], Y[:1], X_TEST["strong"])[0])).max())
# === STUB
#| diff_swa = ...   # TODO: largest difference between the outputs of the averaged model and of your mean weights
#| diff_ll = ...    # TODO: largest difference between the two last-layer standard deviations on the strong shift
# <<< END
results["b3"] = dict(diff_swa=diff_swa, diff_ll=diff_ll)
print(f"weight average: largest difference {diff_swa:.1e};  last-layer sd: largest difference {diff_ll:.1e}")

# %% [markdown]
# **On your own machine (untested).** The package `laplace-torch` (Daxberger et al.) implements the last-layer and Kronecker-factored variants for any `nn.Module`. The calls below follow its documented interface from memory. They were not run, since the package is not installed here: check them against the version you install.
#
# ```python
# from laplace import Laplace                       # pip install laplace-torch
# la = Laplace(net, "regression", subset_of_weights="last_layer", hessian_structure="kron", sigma_noise=0.1, prior_precision=1.0)
# la.fit(train_loader)
# la.optimize_prior_precision(method="marglik")     # the evidence of A5
# f_mu, f_var = la(x_test)
# ```
#
# For images, take a data set and a pretrained encoder from TorchGeo, freeze the encoder and use its output as $\boldsymbol\phi$. Split by region or season, not at random.

# %% [markdown]
# ## Part R — Reproduction: diversity in function space (Fort, Hu & Lakshminarayanan)
#
# **The claim.** Independently initialised networks disagree with each other much more than samples drawn around one solution do at the same accuracy; and the loss along the straight line between two independent solutions rises far above its value at the ends. They showed it for larger networks on image benchmarks. Here: small networks on two synthetic land-cover tasks.
#
# - **Texture:** $8 \times 8$ patches of one band, five classes (rows in two directions, orchard grid, unstructured, smooth gradient), 1000 training patches.
# - **Spectrum:** single pixels with six noisy bands and the sun angle, five cover classes with overlapping ranges, 500 training pixels.
#
# **The measure.** The fraction of test cases where two networks predict different classes, divided by the error rate $1 - \text{accuracy}$ (both averaged over the group). Around one solution use (i) random Gaussian perturbations of growing radius, (ii) SWAG at growing constant steps, (iii) the snapshots themselves. Write `diversity`.

# %%
CLASSES, WIDTH_R, M_R = 5, 30, 10
COVER = np.array([(10, 40, 0.0, 0.6), (35, 60, 1.0, 3.5), (8, 25, 1.0, 3.5), (35, 60, 3.0, 6.0), (20, 40, 0.4, 1.8)])   # ranges of C and L


def spectrum_task(n, rng):
    c, u = rng.integers(0, CLASSES, n), rng.random((n, 4))
    lo, hi = COVER[c][:, [0, 2]], COVER[c][:, [1, 3]]
    b = bands(np.column_stack([lo + (hi - lo) * u[:, :2], 0.6 + 0.8 * u[:, 2], 25 + 25 * u[:, 3]]))
    b[:, :6] += 0.01 * rng.standard_normal((n, 6))
    return (b - X_MEAN) / X_SD, c


def texture_task(n, rng, size=8):
    c, (i, j) = rng.integers(0, CLASSES, n), np.mgrid[:size, :size]
    out = np.empty((n, size, size))
    for m in range(n):
        w, ph, t = 2 * np.pi / rng.uniform(2.5, 4.5), rng.uniform(0, 2 * np.pi, 2), rng.uniform(0, 2 * np.pi)
        slow = 2 * np.pi / rng.uniform(8, 16) * (i * np.cos(t) + j * np.sin(t))
        out[m] = [2**0.5 * np.cos(w * i + ph[0]), 2**0.5 * np.cos(w * j + ph[0]), 2 * np.cos(w * i + ph[0]) * np.cos(w * j + ph[1]),
                  rng.standard_normal((size, size)), 2**0.5 * np.cos(slow + ph[0])][c[m]] + 0.5 * rng.standard_normal((size, size))
    return out.reshape(n, -1), c


def diversity(labels, y):
    """labels: (M, n) predicted classes. Returns (mean accuracy, mean pairwise disagreement / mean error rate)."""
    # >>> SOLUTION
    acc = (labels == y).mean()
    d = np.mean([(labels[i] != labels[j]).mean() for i in range(len(labels)) for j in range(i)])
    return float(acc), float(d / (1 - acc))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END


def group(Q, x, y):
    """Accuracy, normalised disagreement, and accuracy of the averaged probabilities for a stack of classifiers."""
    pr = torch.softmax(outputs(Q, x), -1).numpy()
    acc, nd = diversity(pr.argmax(-1), y)
    return dict(acc=acc, nd=nd, pooled=float((pr.mean(0).argmax(-1) == y).mean()))


def class_loss(out, y):
    """Mean cross-entropy per network, summed over the stack."""
    return torch.nn.functional.cross_entropy(out.reshape(-1, CLASSES), y.reshape(-1), reduction="sum") / y.shape[1]


def path_loss(Pa, Pb, x, y, n=21):
    """Training loss on the straight line between two networks."""
    return np.array([float(class_loss(outputs([(1 - t) * p + t * q for p, q in zip(Pa, Pb)], x), y[None])) for t in np.linspace(0, 1, n)])


def align(Pa, Pb, x):
    """Permute and sign-flip the hidden units of Pb to match those of Pa. tanh is odd, so the function of Pb does not change."""
    Pb = [p.clone() for p in Pb]
    act = lambda P: (torch.tanh(x @ P[0] + P[1])[0], features(P, x)[0])
    for layer, i in enumerate((0, 2)):
        C = np.corrcoef(act(Pa)[layer].numpy().T, act(Pb)[layer].numpy().T)[:WIDTH_R, WIDTH_R:]
        rows, cols = linear_sum_assignment(-abs(C))
        sign = torch.tensor(np.sign(C[rows, cols]))
        Pb[i], Pb[i + 1], Pb[i + 2] = Pb[i][:, :, cols] * sign, Pb[i + 1][:, :, cols] * sign, Pb[i + 2][:, cols] * sign[:, None]
    return Pb


flat = lambda P: torch.cat([p.reshape(len(p), -1) for p in P], 1)
cosine = lambda u_, v_: float(torch.nn.functional.cosine_similarity(u_, v_).mean())
join = lambda stacks: [torch.cat([q[i] for q in stacks]) for i in range(6)]
results["r"], paths = {}, {}
for name, task, n_tr in (("texture", texture_task, 1000), ("spectrum", spectrum_task, 500)):
    rng_r, gen_r = np.random.default_rng(357), torch.Generator().manual_seed(358)
    (x_tr, c_tr), (x_te, c_te) = task(n_tr, rng_r), task(4000, rng_r)
    x_tr, c_tr, x_te = torch.tensor(x_tr), torch.tensor(c_tr), torch.tensor(x_te)
    fit_to = lambda P, epochs, lr, **kw: train(P, x_tr.expand(len(P[0]), -1, -1), c_tr.expand(len(P[0]), -1), epochs, lr, gen_r,
                                               decay=1e-3, batch=50, loss_fn=class_loss, **kw)
    P_ind = fit_to(init_nets(M_R, x_tr.shape[1], CLASSES, gen_r, WIDTH_R), 60, LR)
    o = dict(independent=group(P_ind, x_te, c_te), base=float((outputs(pick(P_ind, slice(0, 1)), x_te).argmax(-1).numpy() == c_te).mean()), cos_independent=cosine(flat(P_ind)[:1], flat(P_ind)[1:]), random={}, swag={}, snapshots={}, left={})
    P_base = pick(P_ind, slice(0, 1))
    for rad in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3):                    # radius in units of the sd of each weight matrix; biases unchanged
        o["random"][str(rad)] = group([p + rad * p.std() * torch.randn((M_R,) + p.shape[1:], generator=gen_r) if p.shape[1] > 1
                                       else p.expand(M_R, -1, -1) for p in P_base], x_te, c_te)
    for lr_s in (0.02, 0.05, 0.1, 0.15, 0.3):
        _, sn = fit_to(P_base, 60, lr_s, constant=True, snapshots=True)
        fit_r = swag_fit(sn, 20)
        o["swag"][str(lr_s)] = group(join([swag_sample(fit_r, gen_r) for _ in range(M_R)]), x_te, c_te)
        o["snapshots"][str(lr_s)] = group(join(sn[5::6]), x_te, c_te)
        line_loss = path_loss(P_base, sn[-1], x_tr, c_tr)             # has the trajectory left the basin it started in?
        o["left"][str(lr_s)] = dict(cos=cosine(flat(P_base), flat(sn[-1])), rise=float(line_loss.max() - max(line_loss[0], line_loss[-1])))
    Pa, Pb = P_base, pick(P_ind, slice(1, 2))
    Pc = align(Pa, Pb, x_tr)
    paths[name] = (path_loss(Pa, Pb, x_tr, c_tr), path_loss(Pa, Pc, x_tr, c_tr))
    o.update(align_error=float((outputs(Pb, x_te) - outputs(Pc, x_te)).abs().max()), cos_aligned=cosine(flat(Pa), flat(Pc)),
             ends=float(paths[name][0][[0, -1]].mean()), barrier=float(paths[name][0].max()), barrier_aligned=float(paths[name][1].max()))
    stays = lambda fam, k: fam == "random" or o["left"][k]["rise"] < 0.005   # no barrier between first and last network: same basin
    o["best_local"] = {fam: max((g_ for k, g_ in o[fam].items() if g_["acc"] >= o["base"] - 0.01 and stays(fam, k)), key=lambda g_: g_["nd"]) for fam in ("random", "swag", "snapshots")}
    results["r"][name] = o
    line = lambda g_: f"{g_['acc']:.3f}/{g_['nd']:.2f}/{g_['pooled']:.3f}"
    print(f"\n{name.upper()}  (accuracy / disagreement over error / accuracy of the pool)\n  independent  {line(o['independent'])}   (network in the centre of the local groups: {o['base']:.3f})")
    for fam in ("random", "swag", "snapshots"):
        print(f"  {fam:11s}" + "  ".join(f"{k}: {line(g_)}" for k, g_ in o[fam].items()))
        print(f"  {'':11s}most diverse in the basin, at no more than 0.01 below its centre: {line(o['best_local'][fam])}")
    print("  first against last network of the trajectory (cosine / rise of the training loss on the line): " + "  ".join(f"{k}: {v['cos']:.2f}/{v['rise']:.3f}" for k, v in o["left"].items()))
    print(f"  cosine of weights: independent {o['cos_independent']:.3f}, after matching units {o['cos_aligned']:.3f}")
    print(f"  training loss: ends {o['ends']:.3f}, highest on the line {o['barrier']:.3f}, after matching units {o['barrier_aligned']:.3f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
for ax, (name, o) in zip(axes, results["r"].items()):
    for fam, col, mk in (("random", "0.55", "o"), ("swag", "#d1603d", "s"), ("snapshots", "#e0a030", "^")):
        ax.plot([g_["acc"] for g_ in o[fam].values()], [g_["nd"] for g_ in o[fam].values()], mk + "-", color=col, ms=5, lw=1, label=f"from one solution: {fam}")
    ax.scatter(o["independent"]["acc"], o["independent"]["nd"], marker="*", s=180, color="#1f6f8b", zorder=3, label="independent networks")
    ax.set_title(name.capitalize()); ax.set_xlabel("mean accuracy"); ax.set_ylim(0, 1.6)
axes[0].set_ylabel("disagreement / error rate"); axes[1].legend(fontsize=7, loc="upper right")
t = np.linspace(0, 1, 21)
axes[2].plot(t, paths["texture"][0], color="#1f6f8b", label="straight line"); axes[2].plot(t, paths["texture"][1], "--", color="#1f6f8b", label="after matching units")
axes[2].set_title("Texture: between two solutions"); axes[2].set_xlabel("position on the line"); axes[2].set_ylabel("training loss"); axes[2].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Stop and explain.** On which task does the claim reproduce? What is different about the other? What does the matching of hidden units say about distances in weight space, and about disagreement in function space? Where do the snapshots at the largest step belong?

# %% [markdown] solution
# **Answer.** It reproduces on the texture task. Independent networks disagree on 1.16 times their error rate; the most diverse group that stays in the basin of one network reaches 0.48 at the same accuracy. Pooling follows: from 0.846 to 0.906 for independent networks, from 0.845 to 0.852 for SWAG samples. The loss on the straight line rises from 0.014 to 1.48.
#
# On the spectrum task the barrier is there (0.22 to 1.27) and the excess diversity is not: independent networks disagree on 0.19 times their error rate, which small random perturbations of one network match at nearly the same accuracy, and pooling gains nothing. There the errors come from overlapping classes. The networks have different weights and nearly the same function.
#
# Matching units raises the cosine similarity from about 0 to 0.37 and 0.58 and removes most of the barrier on the spectrum task, without changing any output: part of the distance between two networks is the labelling of their hidden units. Disagreement is computed from outputs and is not affected by it.
#
# On the texture task, the snapshots at the largest step have left the basin: the loss rises on the line from the first to the last, and their accuracy is higher than that of the start. Their pool (0.921) is better than that of ten independent networks. That does not contradict the claim, which is about samples around one solution; it is the idea behind snapshot ensembles. This part uses one draw of each task and one central network, so small differences mean nothing.

# %% [markdown]
# ## For your notes on your own pipeline
#
# - Write down the training cost in epochs, the number of stored networks and the forward passes per pixel of the three methods, for the network you use and an orthomosaic of your size. Which of the three numbers limits you?
# - Which shift do you expect between flights (season, sun angle, species), and which of your held-out flights represents it?
# - Your reference has an uncertainty. Is it in $\sigma$? Could an ensemble whose members all see the same reference values show it?

# %% [markdown] solution
# **Pointers.** Epochs are spent once and can be spent in parallel; forward passes are spent on every pixel of every mosaic, and last-layer Laplace needs one pass plus one matrix product per pixel. Hold out whole flights, not pixels: neighbouring pixels of one frame share illumination and calibration. An error common to the whole reference set is a shared bias. It is in none of the spreads of this lab and belongs in the budget of Week 1.6 as a separate term.

# %% [markdown]
# ## Save the results

# %%
print(f"total {time.time() - T_START:.0f} s")
save_results(results)
