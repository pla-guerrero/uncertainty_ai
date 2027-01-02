# %% [markdown]
# # Lab 4.11 — LLM uncertainty II: guarantees, abstention, agents
#
# **Practice, 6.5 h.** Part A (from scratch): a small entailment verifier; the claim-level conformal filter; what a shifted calibration set and an imperfect annotator do to its guarantee. Part B (with MAPIE where it helps): withholding whole answers; errors along an agent's trajectory; repeated checks with a stopping rule.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`.
# 3. The last cell writes `results.json`; `make check WEEK=4.11` marks it.
#
# **No language model is used.** Weights cannot be downloaded in this environment, so the outputs are *sets of claims drawn from a stated stochastic model* whose truth is known. The sentences, the archive and the error rates are invented. The numbers say how the methods behave under these assumptions. They say nothing about any real model.
#
# Suggested split: A1 1.25 h, A2 1.5 h, A3 0.75 h, A4 0.5 h, B1 0.75 h, B2 and B3 1.25 h, B4 0.5 h.

# %%
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")        # the machine is shared: one thread

import warnings
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from scipy import stats
from sklearn.metrics import roc_auc_score

from uqcourse.evaluation import clopper_pearson
from uqcourse.labs import save_results

torch.set_num_threads(1)
rng = np.random.default_rng(411)
results = {}
sigmoid = lambda x: 1 / (1 + np.exp(-x))

# %% [markdown]
# ## The world: prompts, claims, archive (given)
#
# A prompt asks for a description of field plots. The "language model" answers with 3 to 8 claims such as *corn grows on plot-b2*. For prompt $i$:
#
# - topic: **agronomy** (crop, sowing month, irrigation) or **instruments** (sensor, filter, reference panel); difficulty $z_i \sim \mathcal N(0, 1)$;
# - each claim is true with probability $\mathrm{logit}^{-1}(2.3 - 0.8\,[\text{instruments}] - 0.9\,z_i)$, independently given the prompt. A false claim names a wrong value.
#
# For each claim a passage of three sentences is retrieved from an **archive**. The archive is not the truth. With probability 0.08 (agronomy) or 0.20 (instruments) its entry is outdated; if the claim is false, an outdated entry repeats the claim's wrong value with probability 0.8 (the model and the archive share a misconception). With probability 0.05 or 0.15 the relevant sentence is missing. The rest of the passage is about other plots or attributes. Every value has a common and a rare name.

# %%
PLOTS = [f"plot-{c}{d}" for c in "abcd" for d in "123"]
VALUES = {
    "crop": [("wheat", "winter-wheat"), ("maize", "corn"), ("barley", "spring-barley"), ("rapeseed", "canola"), ("potato", "potatoes"), ("beet", "sugar-beet")],
    "month": [("march", "early-spring"), ("april", "mid-spring"), ("may", "late-spring"), ("september", "early-autumn"), ("october", "mid-autumn"), ("november", "late-autumn")],
    "water": [("sprinklers", "overhead-irrigation"), ("drip-lines", "trickle-irrigation"), ("furrows", "surface-irrigation"), ("a-pivot", "centre-pivot"), ("rain", "no-irrigation"), ("a-hose", "manual-watering")],
    "sensor": [("frame-camera", "snapshot-imager"), ("line-scanner", "pushbroom-imager"), ("spectrometer", "point-sensor"), ("thermal-camera", "infrared-imager"), ("lidar", "laser-scanner"), ("radiometer", "broadband-sensor")],
    "filter": [("narrow-filter", "one-nm-filter"), ("wide-filter", "ten-nm-filter"), ("red-filter", "670-filter"), ("green-filter", "550-filter"), ("blue-filter", "450-filter"), ("far-red-filter", "760-filter")],
    "panel": [("grey-panel", "50-percent-panel"), ("white-panel", "90-percent-panel"), ("dark-panel", "5-percent-panel"), ("tarp", "canvas-target"), ("sand-bed", "gravel-target"), ("lamp", "active-target")],
}
TEMPLATES = {
    "crop": ["{p} carries {v}", "{v} grows on {p}", "the crop on {p} is {v}"],
    "month": ["{p} was sown in {v}", "sowing on {p} took place in {v}", "the seed went into {p} in {v}"],
    "water": ["{p} is watered by {v}", "water reaches {p} from {v}", "{v} supplies {p}"],
    "sensor": ["{p} was imaged with the {v}", "the {v} flew over {p}", "data of {p} come from the {v}"],
    "filter": ["the images of {p} used the {v}", "the {v} was mounted over {p}", "{p} was seen through the {v}"],
    "panel": ["the reference at {p} was the {v}", "the {v} stood next to {p}", "{p} was calibrated against the {v}"],
}
ATTR = list(VALUES)                       # the first three are agronomy, the last three instruments
TOPICS = ("agronomy", "instruments")
VOCAB = ["<pad>"] + PLOTS + [w for a in ATTR for pair in VALUES[a] for w in pair] + \
        sorted({t for a in ATTR for s in TEMPLATES[a] for t in s.split() if "{" not in t})
ID = {w: i for i, w in enumerate(VOCAB)}
LEN, RARE_NAME = 8, 0.15

def sentence(rng, plot, attr, value):
    s = TEMPLATES[attr][rng.integers(3)].replace("{p}", PLOTS[plot]).replace("{v}", VALUES[attr][value][int(rng.random() < RARE_NAME)])
    t = [ID[w] for w in s.split()]
    return t + [0] * (LEN - len(t))

def another(rng, n, x):
    return int((x + rng.integers(1, n)) % n)

def passage(rng, plot, attr, value, present):
    """Three sentences: the relevant one (if present), the same attribute of another plot, other attributes of this plot."""
    s = [sentence(rng, plot, attr, value)] if present else []
    s.append(sentence(rng, another(rng, 12, plot), attr, rng.integers(6)))
    while len(s) < 3:
        s.append(sentence(rng, plot, ATTR[another(rng, 6, ATTR.index(attr))], rng.integers(6)))
    return s

def training_pairs(rng, n):
    """(passages, claims, entailed): 95 % agronomy, 5 % instruments; entailment by the passage, not truth in the world."""
    P, H, Y = [], [], []
    for _ in range(n):
        a = ATTR[rng.integers(3) + 3 * (rng.random() < 0.05)]
        plot, v, same, present = rng.integers(12), rng.integers(6), rng.random() < 0.5, rng.random() < 0.85
        P.append(passage(rng, plot, a, v, present))
        H.append(sentence(rng, plot, a, v if same else another(rng, 6, v)))
        Y.append(float(same and present))
    return torch.tensor(P), torch.tensor(H), torch.tensor(Y)

def prompts(rng, topic, extra_errors=0.0):
    """Model outputs for an array of topics (0/1). `extra_errors` lowers the logit of a claim being true."""
    N = len(topic)
    z, m = rng.normal(size=N), rng.integers(3, 9, N)
    pid = np.repeat(np.arange(N), m)
    g = topic[pid]
    true = rng.random(len(pid)) < sigmoid(2.3 - 0.8 * g - 0.9 * z[pid] - extra_errors)
    stale = rng.random(len(pid)) < np.array([0.08, 0.20])[g]
    missing = rng.random(len(pid)) < np.array([0.05, 0.15])[g]
    P, H, arch = [], [], np.zeros(len(pid), bool)
    for j in range(len(pid)):
        a, plot, v = ATTR[rng.integers(3) + 3 * g[j]], rng.integers(12), rng.integers(6)
        claimed = v if true[j] else another(rng, 6, v)
        entry = v
        if stale[j]:
            entry = claimed if (not true[j] and rng.random() < 0.8) else another(rng, 6, v)
        arch[j] = entry == claimed                   # the archive entry agrees with the claim
        P.append(passage(rng, plot, a, entry, not missing[j]))
        H.append(sentence(rng, plot, a, claimed))
    return dict(topic=topic, m=m, pid=pid, true=true, archive=arch, P=torch.tensor(P), H=torch.tensor(H))

words = lambda t: " ".join(VOCAB[i] for i in t if i)
_demo = prompts(np.random.default_rng(3), np.array([0]))
for j in range(3):
    print(f"claim: {words(_demo['H'][j].tolist()):45s} true: {_demo['true'][j]}\n   archive: " + " | ".join(words(s) for s in _demo["P"][j].tolist()))

# %% [markdown]
# ## A1. The verifier
#
# The verifier sees a passage and a claim and returns a logit $v$, large if the passage supports the claim. Use a small decomposable-attention network (the idea of Parikh et al., 2016): for each of the three sentences, align every claim token with the sentence tokens by attention, compare the token with its aligned mixture, sum, and score; combine the sentences by log-sum-exp ("at least one sentence supports it").
#
# 1. Implement `aligned`, the soft alignment of one set of tokens to another.
# 2. Train (given) and report, per topic, the area under the ROC curve for two targets: *the archive supports the claim* and *the claim is true*.

# %%
def aligned(A, x, mask):
    """Attention mixture. A (..., i, j): similarities of token i to token j; x (..., j, d): vectors of the tokens j;
    mask (..., j): True for real tokens, False for padding. Returns (..., i, d); weights sum to one over the real tokens."""
    # >>> SOLUTION
    return A.masked_fill(~mask[..., None, :], -1e9).softmax(-1) @ x
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

class Verifier(nn.Module):
    def __init__(self, d=24, h=32):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.compare = nn.Sequential(nn.Linear(2 * d, h), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, P, H):
        p, h = self.emb(P), self.emb(H)[:, None].expand(-1, 3, -1, -1)
        mp, mh = P > 0, (H > 0)[:, None].expand(-1, 3, -1)
        A = h @ p.transpose(-1, -2)
        u = (self.compare(torch.cat([h, (h - aligned(A, p, mp)) ** 2], -1)) * mh[..., None]).sum(-2)
        w = (self.compare(torch.cat([p, (p - aligned(A.transpose(-1, -2), h, mh)) ** 2], -1)) * mp[..., None]).sum(-2)
        return self.out(torch.cat([u, w], -1))[..., 0].logsumexp(1)

_x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
_c = aligned(torch.zeros(2, 3), _x, torch.tensor([True, True, False]))
assert torch.allclose(_c, torch.full((2, 2), 0.5)), "equal similarities: the mean of the real tokens, without the padding"

def train_verifier(rng, n=24_000, epochs=6):
    torch.manual_seed(1)
    P, H, Y = training_pairs(rng, n)
    net = Verifier()
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(epochs):
        for i in torch.randperm(n).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(net(P[i], H[i]), Y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return net

def verify(net, w):
    with torch.no_grad():
        v = torch.cat([net(a, b) for a, b in zip(w["P"].split(4096), w["H"].split(4096))]).numpy().astype(float)
    return v + 1e-6 * rng.normal(size=len(v))        # break ties: two claims can be the same sentence with the same passage

net = train_verifier(rng)
pool = prompts(rng, np.repeat([0, 1], 10_000))       # 10 000 prompts of each topic, used for calibration draws and for testing
pool["v"] = verify(net, pool)
results["a1"] = {}
for g, name in enumerate(TOPICS):
    q = pool["topic"][pool["pid"]] == g
    r = dict(true_frac=float(pool["true"][q].mean()), auc_archive=float(roc_auc_score(pool["archive"][q], pool["v"][q])),
             auc_truth=float(roc_auc_score(pool["true"][q], pool["v"][q])),
             false_archive_agrees=float(pool["archive"][q & ~pool["true"]].mean()))
    results["a1"][name] = r
    print(f"{name:12s} true claims {r['true_frac']:.3f}   AUROC: archive agrees {r['auc_archive']:.3f}, claim true {r['auc_truth']:.3f}"
          f"   false claims the archive agrees with {r['false_archive_agrees']:.3f}")

# %% [markdown]
# **Stop and explain.** Why is the area for truth so much lower than that for agreement with the archive, and would a larger verifier close the gap?

# %% [markdown] solution
# **Answer.** The verifier is trained to judge whether the passage supports the claim, and it does that well, less well for instruments, which were 5 % of its training pairs. Truth is another question: an outdated archive entry contradicts true claims, and it agrees with false ones when the misconception is shared. No verifier that reads only the passage can see this. A larger one would come closer to agreement with the archive and leave that part of the gap. The guarantee below does not need a good verifier, but what remains of the answers does.

# %% [markdown]
# ## A2. The conformal filter
#
# The filter at setting $\lambda$ keeps $F_\lambda = \{j : v_j > \lambda\}$. The score of a prompt is $S_i = \inf\{\lambda : F_\lambda \text{ contains no claim annotated false}\}$.
#
# 1. Implement `prompt_scores`: $S_i$ from the claim logits and the annotations ($-\infty$ if no claim is annotated false).
# 2. Implement `conformal_threshold`: $\hat\lambda = S_{(k)}$, $k = \lceil (n+1)(1-\alpha) \rceil$, and $+\infty$ if $k > n$.
# 3. Here annotation = truth. Deployment: 20 % instruments. Draw 1000 calibration sets of $n = 500$ prompts, compute for each the **coverage** (share of test prompts whose kept claims are all correct), and compare mean and standard deviation with $k/(n+1)$ and the Beta law of Week 2.11.
# 4. Report at the mean what is left: share of true claims kept, share of empty answers, and the error rate *among answers that are not empty*. Compare with the rule "keep if the verifier's probability exceeds 0.9", and with a score of pure noise.

# %%
def prompt_scores(v, ok, pid, N):
    """Score of each of the N prompts: v (claims,), ok (claims,) True if annotated correct, pid (claims,) prompt index."""
    # >>> SOLUTION
    s = np.full(N, -np.inf)
    np.maximum.at(s, pid[~ok], v[~ok])
    return s
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def conformal_threshold(s, alpha):
    # >>> SOLUTION
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    return np.inf if k > n else np.sort(s)[k - 1]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

assert prompt_scores(np.array([2.0, 1.0, 3.0]), np.array([True, False, True]), np.array([0, 0, 1]), 2).tolist() == [1.0, -np.inf]
assert conformal_threshold(np.arange(1, 10.0), 0.1) == 9 and conformal_threshold(np.arange(1, 9.0), 0.1) == np.inf

rng = np.random.default_rng(4112)
NP = len(pool["topic"])
OF = [np.flatnonzero(pool["topic"] == g) for g in (0, 1)]          # the 10 000 prompts of each topic

def draw(rng, n, rare):
    """n calibration prompts, each about instruments with probability `rare`."""
    k = rng.binomial(n, rare)
    return np.r_[rng.choice(OF[0], n - k, replace=False), rng.choice(OF[1], k, replace=False)]

def errors(s_true, lam, cal):
    """Per topic: share of the prompts NOT in the calibration set `cal` that keep a false claim. lam: one threshold or one per topic."""
    lam = np.broadcast_to(lam, 2)
    out = []
    for g in (0, 1):
        c = cal[pool["topic"][cal] == g]
        out.append((np.sum(s_true[OF[g]] > lam[g]) - np.sum(s_true[c] > lam[g])) / (len(OF[g]) - len(c)))
    return np.array(out)

def mix(e, rare):
    return (1 - rare) * e[0] + rare * e[1]

ALPHA, N_CAL, RARE = 0.10, 500, 0.20
S_true = prompt_scores(pool["v"], pool["true"], pool["pid"], NP)
lams, cov = np.zeros(1000), np.zeros(1000)
for r_ in range(1000):
    i = draw(rng, N_CAL, RARE)
    lams[r_] = conformal_threshold(S_true[i], ALPHA)
    cov[r_] = 1 - mix(errors(S_true, lams[r_], i), RARE)
k = int(np.ceil((N_CAL + 1) * (1 - ALPHA)))
beta = stats.beta(k, N_CAL + 1 - k)
results["a2"] = dict(k=k, cov_mean=float(cov.mean()), cov_sd=float(cov.std()), beta_mean=float(beta.mean()), beta_sd=float(beta.std()),
                     below=float(np.mean(cov < 1 - ALPHA)), lam=float(lams.mean()),
                     unfiltered=float(1 - mix(errors(S_true, -np.inf, np.array([], int)), RARE)))
print(f"no filter: {results['a2']['unfiltered']:.3f} of the answers are free of false claims")
print(f"coverage over calibration sets: mean {cov.mean():.4f}, sd {cov.std():.4f};  Beta({k}, {N_CAL + 1 - k}): {beta.mean():.4f}, {beta.std():.4f}")
print(f"calibration sets with coverage below 0.90: {results['a2']['below']:.2f};  mean threshold {lams.mean():.2f} (logit)")

# %%
weight = np.where(pool["topic"] == 1, RARE, 1 - RARE) / 10_000        # weights that give the pool the deployment mix

def utility(v, lam, ok, weight):
    """What a threshold leaves: share of correct claims kept, empty answers, error overall and among non-empty answers."""
    keep = v > lam
    pid, N = pool["pid"], NP
    cw = weight[pid]
    # >>> SOLUTION
    kept = np.bincount(pid, keep, N)
    bad = np.bincount(pid, keep & ~ok, N) > 0
    out = dict(kept_true=float((cw * (keep & ok)).sum() / (cw * ok).sum()), empty=float(weight[kept == 0].sum()),
               error=float(weight[bad].sum()), error_nonempty=float(weight[bad].sum() / weight[kept > 0].sum()))
    # === STUB
    #| out = dict(kept_true=..., empty=..., error=..., error_nonempty=...)   # TODO, all weighted with `weight` (prompts) or `cw` (claims)
    # <<< END
    return out

noise = rng.normal(size=len(pool["v"]))                    # a verifier that knows nothing
S_noise = prompt_scores(noise, pool["true"], pool["pid"], NP)
lam_noise = np.mean([conformal_threshold(S_noise[draw(rng, N_CAL, RARE)], ALPHA) for _ in range(200)])
lam05 = np.mean([conformal_threshold(S_true[draw(rng, N_CAL, RARE)], 0.05) for _ in range(200)])
for name, v_, l_ in (("conformal, alpha = 0.10", pool["v"], lams.mean()), ("conformal, alpha = 0.05", pool["v"], lam05),
                     ("probability above 0.9", pool["v"], np.log(9)), ("noise as verifier, 0.10", noise, lam_noise)):
    u = utility(v_, l_, pool["true"], weight)
    results["a2"][name] = u
    print(f"{name:25s} error {u['error']:.3f}  among non-empty {u['error_nonempty']:.3f}  empty {u['empty']:.3f}  true claims kept {u['kept_true']:.3f}")

# %% [markdown]
# **A rate in place of an event.** One false claim in eight may be tolerable. Take the loss "false claims kept, divided by claims emitted", which is non-increasing in $\lambda$, and control its mean at 0.02 with the rule of Week 2.13. Then compute for the same threshold the mean of the more natural quantity "false claims kept, divided by claims *kept*", and check on the grid whether that quantity is monotone for every prompt.

# %%
GRID = np.linspace(-14, 14, 113)
pid, m = pool["pid"], pool["m"]
n_kept = np.zeros((NP, len(GRID)), np.int16); n_false = np.zeros_like(n_kept)
for j, l_ in enumerate(GRID):
    keep = pool["v"] > l_
    n_kept[:, j] = np.bincount(pid, keep, NP); n_false[:, j] = np.bincount(pid, keep & ~pool["true"], NP)
loss_emitted = n_false / m[:, None]
fdp = n_false / np.maximum(n_kept, 1)

def crc_index(L, alpha, B=1.0):
    """Index of the smallest grid value with (sum of losses + B) / (n + 1) <= alpha; L (n, grid). The last index if none."""
    # >>> SOLUTION
    ok = (L.sum(0) + B) / (len(L) + 1) <= alpha
    return int(np.argmax(ok)) if ok.any() else L.shape[1] - 1
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

idx = [crc_index(loss_emitted[draw(rng, N_CAL, RARE)], 0.02) for _ in range(300)]
mean_over_test = lambda L: weight @ L                      # whole pool; the 2.5 % used for calibration hardly matter
r_em, r_fdp = mean_over_test(loss_emitted)[idx].mean(), mean_over_test(fdp)[idx].mean()
nonmono = float(weight @ (np.diff(fdp, axis=1).max(1) > 1e-9))
results["a2"]["crc"] = dict(lam=float(GRID[idx].mean()), emitted=float(r_em), kept=float(r_fdp), fdp_nonmonotone=nonmono)
print(f"risk control at 0.02: threshold {GRID[idx].mean():.2f}, false/emitted {r_em:.4f}, false/kept {r_fdp:.4f}; "
      f"prompts for which false/kept rises somewhere with the threshold: {nonmono:.2f}")

# %% [markdown]
# **Stop and explain.** (1) The pure-noise verifier satisfies the guarantee. What does the guarantee then certify? (2) Which of the two error columns should be printed next to an answer that a user reads?

# %% [markdown] solution
# **Answer.** (1) That the *procedure* leaves a false claim in at most about 10 % of the answers, which a procedure can achieve by deleting. With noise as the score, 14 % of the true claims survive and 45 % of the answers are empty. A guarantee must be reported together with what it leaves. (2) The one for non-empty answers. An empty answer counts as correct in the guarantee, and a user who sees a claim is not in that case. With the trained verifier few answers are empty and the two columns agree closely; with noise the difference is large (0.10 against 0.18). Conformal calibration controls the first column only.

# %% [markdown]
# ## A3. A shifted calibration set
#
# Two shifts, with the verifier unchanged:
#
# - **Mix.** The annotated prompts were collected early: 20 % instruments. Users now ask about instruments in 70 % of the cases. What happens within a topic is unchanged.
# - **Model update.** Same mix (20 %), but the new model makes more errors: the logit of a claim being true is lower by 1.
#
# 1. Measure the error rate after each shift, and the share of each topic's answers in error.
# 2. Implement `weighted_threshold` (Week 2.12): calibration prompt $i$ gets the weight $w(g_i)$, the test prompt $w(g)$, with $w$ the ratio of topic shares, and the test prompt's mass sits at $+\infty$.
# 3. Calibrate each topic on its own prompts (Mondrian, Week 2.12).

# %%
def weighted_threshold(s, w, w_test, alpha):
    """Smallest value at which the weighted distribution function (test mass at +inf) reaches 1 - alpha."""
    # >>> SOLUTION
    o = np.argsort(s)
    c = np.cumsum(w[o]) / (w.sum() + w_test)
    j = np.searchsorted(c, 1 - alpha - 1e-12)
    return np.inf if j == len(s) else s[o][j]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

_s = rng.normal(size=200)
assert weighted_threshold(_s, np.ones(200), 1.0, 0.1) == conformal_threshold(_s, 0.1), "equal weights: the ordinary rule"

rng = np.random.default_rng(4113)
NEW = 0.70
ratio = np.array([(1 - NEW) / (1 - RARE), NEW / RARE])
err = {"no shift": [], "mix, as calibrated": [], "mix, weighted": [], "mix, per topic": []}
by_topic = {"plain": [], "per topic": []}
for _ in range(400):
    i = draw(rng, N_CAL, RARE)
    s, g_ = S_true[i], pool["topic"][i]
    l0 = conformal_threshold(s, ALPHA)
    lw = [weighted_threshold(s, ratio[g_], ratio[g], ALPHA) for g in (0, 1)]
    lt = [conformal_threshold(s[g_ == g], ALPHA) for g in (0, 1)]
    e0, ew, et = (errors(S_true, l, i) for l in (l0, lw, lt))
    err["no shift"].append(mix(e0, RARE)); err["mix, as calibrated"].append(mix(e0, NEW))
    err["mix, weighted"].append(mix(ew, NEW)); err["mix, per topic"].append(mix(et, NEW))
    by_topic["plain"].append(e0); by_topic["per topic"].append(et)
neff = float(np.mean([(w_ := ratio[pool["topic"][draw(rng, N_CAL, RARE)]]).sum() ** 2 / (w_ ** 2).sum() for _ in range(200)]))
results["a3"] = {k_: float(np.mean(v_)) for k_, v_ in err.items()}
results["a3"].update(n_eff=neff, topic_plain=np.mean(by_topic["plain"], 0).tolist(), topic_own=np.mean(by_topic["per topic"], 0).tolist(), tv_mix=NEW - RARE)
for k_, v_ in err.items():
    print(f"{k_:22s} error {np.mean(v_):.3f}  (sd over calibration sets {np.std(v_):.3f})")
print(f"error by topic (agronomy, instruments): one threshold {np.round(results['a3']['topic_plain'], 3)}, own thresholds {np.round(results['a3']['topic_own'], 3)}")
print(f"effective number of calibration prompts after weighting: {neff:.0f} of {N_CAL}")

# %%
new = prompts(rng, (rng.random(8000) < RARE).astype(int), extra_errors=1.0)
new["v"] = verify(net, new)
S_new = prompt_scores(new["v"], new["true"], new["pid"], 8000)
err_new = np.array([np.mean(S_new > l_) for l_ in lams])
# total variation distance of the two score distributions, which bounds the loss: estimated on bins
both = np.r_[S_true, S_new]
edges = np.r_[-np.inf, np.quantile(both[np.isfinite(both)], np.linspace(0, 1, 31)[1:-1]), np.inf]
def hist(s, w):                                           # the prompts without a false claim (score -inf) form a bin of their own
    fin = np.isfinite(s)
    return np.r_[w[~fin].sum(), np.histogram(s[fin], edges, weights=w[fin])[0]]
tv = 0.5 * np.abs(hist(S_true, weight) - hist(S_new, np.full(8000, 1 / 8000))).sum()
results["a3"].update(update=float(err_new.mean()), update_tv=float(tv),
                     update_topics=[float(np.mean(S_new[new["topic"] == g] > lams.mean())) for g in (0, 1)],
                     update_true=float(new["true"].mean()))
print(f"model update: true claims {new['true'].mean():.3f}, error {err_new.mean():.3f}; bound 0.10 + d_TV = {0.1 + tv:.3f};  topic shares unchanged, so the weights of A3 are all 1")

# %% [markdown]
# **Stop and explain.** Why does weighting repair the first shift and have nothing to offer for the second? What would you need to detect the second, and what to repair it?

# %% [markdown] solution
# **Answer.** In the first case the topic is an input that is known for every prompt, and the distribution of the score *given the topic* has not moved: the likelihood ratio is a function of the topic, and with the ratio known the weighted quantile restores the guarantee. The price is an effective sample of about 196 prompts in place of 500. In the second case the topic shares are as before, so the ratio of inputs is 1 everywhere, and what changed is the distribution of errors given the input: a concept shift. Unlabelled prompts do not show it. The outputs may (the distribution of verifier logits moves, because the archive contradicts more claims), which is a reason for an alarm but not a measurement of the error rate, as the archive is not the truth. The repair is annotation of outputs of the new model. A calibration set belongs to a model version, a prompt distribution, a verifier and an archive, and expires with any of them.

# %% [markdown]
# ## A4. An imperfect annotator
#
# The guarantee speaks of the annotations. Calibrate with three annotators, none of whom ever flags a true claim, and measure the error against the truth:
#
# - **careful**: annotation = truth;
# - **tired**: overlooks each false claim with probability 0.3, independently of everything;
# - **archive first**: accepts a claim if the archive agrees with it, and goes to the field only if it does not.
#
# Report also the error against the annotator's own rule, and compare the tired one with the bound $\alpha/(1 - \eta)$ of the notes, section 4.

# %%
rng = np.random.default_rng(4114)
ETA = 0.3
ann = {"careful": pool["true"],
       # >>> SOLUTION
       "tired": pool["true"] | (rng.random(len(pool["true"])) < ETA),
       "archive first": pool["true"] | pool["archive"]}
       # === STUB
       #| "tired": ...,            # TODO: True where the claim is annotated correct
       #| "archive first": ...}    # TODO
       # <<< END
results["a4"] = {}
for name, ok in ann.items():
    S_ann = prompt_scores(pool["v"], ok, pool["pid"], NP)
    rec = []
    for _ in range(600):
        i = draw(rng, N_CAL, RARE)
        l_ = conformal_threshold(S_ann[i], ALPHA)
        rec.append((mix(errors(S_ann, l_, i), RARE), mix(errors(S_true, l_, i), RARE), l_))
    e_ann, e_true, l_ = (float(x) for x in np.mean(rec, 0))
    miss = float(ok[~pool["true"]].mean())
    kept_false = lambda l: (pool["v"] > l) & ~pool["true"]
    miss_kept, miss_sure = (float(np.average(ok[kept_false(l)], weights=weight[pool["pid"]][kept_false(l)])) for l in (l_, np.log(9)))
    results["a4"][name] = dict(miss=miss, miss_kept=miss_kept, miss_sure=miss_sure, by_annotation=e_ann, by_truth=e_true, lam=l_)
    print(f"{name:14s} overlooks {miss:.3f} of the false claims   error by own rule {e_ann:.3f}   against the truth {e_true:.3f}   threshold {l_:.2f}\n"
          f"               overlooked among false claims kept: {miss_kept:.3f};  among those with verifier probability above 0.9: {miss_sure:.3f}")
results["a4"]["bound"] = ALPHA / (1 - ETA)
print(f"bound for the tired annotator: {ALPHA / (1 - ETA):.3f}")

# %% [markdown]
# **Stop and explain.** "Archive first" overlooks fewer false claims than the tired annotator and does more harm. Why? Could the calibration data reveal it?

# %% [markdown] solution
# **Answer.** What matters is the probability of overlooking a claim *that the filter keeps*. The tired annotator's lapses are spread evenly over the false claims, most of which the verifier removes anyway. The archive-first annotator misses exactly those false claims which the archive repeats, and to these the verifier, reading the same archive, tends to give a high logit. Of the false claims it finds with a verifier probability above 0.9, 92 % are overlooked. The bound of the notes needs a limit on the chance of overlooking a claim that holds *whatever its logit*; 0.13 is an average and not such a limit. Here the share of overlooked claims among the false ones that remain grows with the strictness of the filter: 0.36 at the annotator's own threshold. The calibration data look perfect: the error by the annotator's own rule is 10 %. Annotation from an independent source can reveal it, on a subsample if need be (Week 2.14 and the prediction-powered estimate of Week 2.13).

# %% [markdown]
# ## B1. Withholding whole answers
#
# Now an answer is given in full or not at all: give it if its weakest claim has $v > \lambda$. An answer is *wrong* if it contains a false claim. Two targets:
#
# - **joint**: $P(\text{given and wrong}) \le 0.10$. The loss is non-increasing in $\lambda$: the quantile rule of A2 applies, with the score $S_i = \min_j v_j$ for wrong answers and $-\infty$ for correct ones.
# - **selective**: $P(\text{wrong} \mid \text{given}) \le 0.15$, with confidence 0.9 over calibration sets. Learn-then-test (Week 2.13): thresholds are fixed beforehand from the verifier logits of 2000 pilot prompts without labels, as those that give 10 %, 12.5 %, … 60 % of the answers. In this order, from the most cautious down, test with the exact binomial p-value and stop at the first failure.
#
# Implement `ltt_selective`, and compare with `BinaryClassificationController` of MAPIE (risk `"precision"`: the share of correct answers among those given).

# %%
import mapie
from mapie.risk_control import BinaryClassificationController

rng = np.random.default_rng(4115)
v_min = np.full(NP, np.inf); np.minimum.at(v_min, pool["pid"], pool["v"])
wrong = np.isfinite(S_true)
TARGET, DELTA = 0.15, 0.10
pilot = draw(rng, 2000, RARE)
ORDER = np.quantile(v_min[pilot], 1 - np.arange(0.10, 0.601, 0.025))      # most cautious first; no label was used

def ltt_selective(v_min, wrong, thresholds, target, delta):
    """Last threshold certified by fixed-sequence testing of H: P(wrong | v_min >= threshold) > target. None if the first fails."""
    best = None
    for l_ in thresholds:
        given = v_min >= l_
        # >>> SOLUTION
        if stats.binom.cdf(wrong[given].sum(), given.sum(), target) > delta:
            break
        best = float(l_)
        # === STUB
        #| raise NotImplementedError("TODO")
        # <<< END
    return best

def on_test(rule):                                         # rule: boolean over all prompts
    return float(weight[rule].sum()), float(weight[rule & wrong].sum())

S_joint = np.where(wrong, v_min, -np.inf)
i = draw(rng, 2000, RARE)
l_joint = conformal_threshold(S_joint[i], 0.10)
giv, bad = on_test(v_min > l_joint)
l_sel = ltt_selective(v_min[i], wrong[i], ORDER, TARGET, DELTA)
giv2, bad2 = on_test(v_min >= l_sel)
results["b1"] = dict(base_wrong=float(weight[wrong].sum()), joint=dict(lam=float(l_joint), given=giv, joint_error=bad, selective_error=bad / giv),
                     selective=dict(lam=l_sel, given=giv2, joint_error=bad2, selective_error=bad2 / giv2))
print(f"every answer given: {results['b1']['base_wrong']:.3f} wrong")
print(f"joint target:     lambda {l_joint:.2f}, given {giv:.3f}, given and wrong {bad:.3f}, wrong among given {bad / giv:.3f}")
print(f"selective target: lambda {l_sel:.2f}, given {giv2:.3f}, given and wrong {bad2:.3f}, wrong among given {bad2 / giv2:.3f}")

# %%
runs = []
for _ in range(400):
    j = draw(rng, 2000, RARE)
    l_ = ltt_selective(v_min[j], wrong[j], ORDER, TARGET, DELTA)
    runs.append((np.nan, np.nan) if l_ is None else (on_test(v_min >= l_)[0], on_test(v_min >= l_)[1] / on_test(v_min >= l_)[0]))
runs = np.array(runs)
viol = float(np.mean(runs[:, 1] > TARGET))
proba = lambda X: np.column_stack([1 - sigmoid(X[:, 0]), sigmoid(X[:, 0])])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ctl = BinaryClassificationController(proba, "precision", 1 - TARGET, confidence_level=1 - DELTA,
                                         list_predict_params=sigmoid(ORDER), fwer_method="bonferroni_holm")
    ctl.calibrate(v_min[i, None], (~wrong[i]).astype(int))
valid = np.ravel(ctl.valid_predict_params)
lib = float(np.min(np.log(valid / (1 - valid)))) if len(valid) else None
results["b1"].update(violations=viol, none=float(np.mean(np.isnan(runs[:, 1]))), given_mean=float(np.nanmean(runs[:, 0])),
                     sel_err_mean=float(np.nanmean(runs[:, 1])), mapie=lib, mapie_version=mapie.__version__, mapie_n_valid=len(valid))
print(f"400 calibration sets: wrong among given {np.nanmean(runs[:, 1]):.3f} on average, above {TARGET} in {viol:.3f} of them; given {np.nanmean(runs[:, 0]):.3f}; nothing certified {results['b1']['none']:.3f}")
print(f"MAPIE {mapie.__version__}, Holm over {len(ORDER)} thresholds: smallest certified threshold {lib}, own fixed sequence {l_sel}")

# %% [markdown]
# **Stop and explain.** The joint rule keeps its promise and still gives the reader a larger error than 10 %. Which guarantee belongs on a dashboard, and which next to an answer? What does the claim filter of A2 offer that neither does?

# %% [markdown] solution
# **Answer.** The joint guarantee divides by all prompts, including those for which nothing was given: it belongs on the operator's dashboard ("one request in ten ends in a wrong answer"). The reader holds an answer and needs the error among answers given, which is the joint error divided by the share given. That ratio is not monotone in $\lambda$, hence learn-then-test, with a safety margin for the calibration sample. Both rules withhold an entire answer because of one weak claim. The filter deletes the claim: with the same joint target of 0.10 it delivers a non-empty answer almost always, at the price of answers that are incomplete without the calibration saying so; the interface must show that something was removed.

# %% [markdown]
# ## B2. How errors compound along a trajectory
#
# An agent takes $T = 12$ steps. Trajectory $i$ has a difficulty $Z \sim \mathcal N(0, 1)$. Given $Z$ and no earlier error, step $t$ is wrong with probability $\mathrm{logit}^{-1}(-3.6 + 1.2Z)$; after an earlier error the logit rises by 2 (errors propagate). The trajectory succeeds if no step is wrong.
#
# 1. Simulate 200 000 trajectories. Compute the success rate, the marginal error rates $p_t$, and the hazards $h_t = P(\text{step } t \text{ wrong} \mid \text{no error before})$.
# 2. Compute four numbers from the rates alone: the product $\prod_t(1 - p_t)$, the product of hazards, and the two Fréchet bounds.
# 3. A step benchmark places the agent in a correct context on a *random* task and measures one error rate $p_1$. Compare $(1 - p_1)^{12}$ with the truth.
# 4. Show that the lower Fréchet bound can be attained: construct 12 steps with the error rate $p = 0.05$ each and success rate $1 - 12p$.

# %%
rng = np.random.default_rng(4116)
T = 12
def trajectories(rng, n, spread=1.2, carry=2.0):
    """Difficulty z (n,) and step errors E (n, T)."""
    z = rng.normal(size=n)
    E = np.zeros((n, T), bool); failed = np.zeros(n, bool)
    for t in range(T):
        E[:, t] = rng.random(n) < sigmoid(-3.6 + spread * z + carry * failed)
        failed |= E[:, t]
    return z, E

z, E = trajectories(rng, 200_000)
# >>> SOLUTION
success = float((~E.any(1)).mean())
p_t = E.mean(0)
clean = np.column_stack([np.ones(len(E), bool), ~np.logical_or.accumulate(E, 1)[:, :-1]])      # no error before step t
h_t = (E & clean).sum(0) / clean.sum(0)
prod_marg, prod_haz = float(np.prod(1 - p_t)), float(np.prod(1 - h_t))
frechet = [float(max(0, 1 - p_t.sum())), float(1 - p_t.max())]
bench = float((1 - p_t[0]) ** T)
U = rng.random(200_000)                                     # disjoint errors: step t is wrong if U falls into the t-th interval of length p
E_neg = (U[:, None] >= 0.05 * np.arange(T)) & (U[:, None] < 0.05 * (np.arange(T) + 1))
neg = float((~E_neg.any(1)).mean())
# === STUB
#| success = ...      # TODO
#| p_t, h_t = ..., ...        # TODO: arrays of length T
#| prod_marg, prod_haz = ..., ...   # TODO
#| frechet = [..., ...]       # TODO: lower and upper bound on the success rate
#| bench = ...                # TODO: (1 - p_1)^T
#| neg = ...                  # TODO: success rate of the construction in item 4
# <<< END
results["b2"] = dict(success=success, p_first=float(p_t[0]), p_last=float(p_t[-1]), h_first=float(h_t[0]), h_last=float(h_t[-1]),
                     prod_marginal=prod_marg, prod_hazard=prod_haz, frechet=frechet, bench=bench, neg=neg, neg_indep=float(0.95 ** T))
print(f"success {success:.3f};  marginal error rates {p_t[0]:.3f} -> {p_t[-1]:.3f};  hazards {h_t[0]:.3f} -> {h_t[-1]:.3f}")
print(f"product of (1 - marginals) {prod_marg:.3f};  of (1 - hazards) {prod_haz:.3f};  Frechet [{frechet[0]:.3f}, {frechet[1]:.3f}];  benchmark (1 - p_1)^12 {bench:.3f}")
print(f"disjoint errors, p = 0.05: success {neg:.3f} against {0.95 ** T:.3f} under independence")

# %% [markdown]
# **Stop and explain.** Why do the hazards fall along the trajectory although every trajectory has a constant hazard until its first error? In which direction is the benchmark wrong here, and when would it be wrong in the other direction?

# %% [markdown] solution
# **Answer.** Selection. The trajectories that are still free of errors at step 12 are the easy ones. The product of hazards is exact for any dependence, since it is the chain rule. The benchmark uses the first hazard twelve times and is pessimistic here: 0.56 against 0.65. The product of the marginals is more pessimistic still, because the propagated errors, which change nothing for a trajectory that has already failed, inflate $p_t$. It would be optimistic if steps became harder with the length of the context (rising hazards), which a benchmark of single steps in short contexts does not see, or if the errors excluded one another.

# %% [markdown]
# ## B3. A calibration set of trajectories
#
# A monitor gives every step a confidence $v_t$ before it is executed: $v_t = 2 - 2.5E_t - 0.4Z + \varepsilon_t$, $\varepsilon_t \sim \mathcal N(0, 1)$. Rule: execute while $v_t > \lambda$; at the first $v_t \le \lambda$ stop and ask a human. Harm: a wrong step is executed. Target: $P(\text{harm}) \le 0.10$ per trajectory.
#
# 1. Implement `trajectory_scores`: $S_i = \inf\{\lambda : \text{no wrong step of trajectory } i \text{ is executed}\}$. (If $t^\ast$ is the first wrong step, the score depends on $v_1, \dots, v_{t^\ast}$ only.)
# 2. Calibrate (a) on trajectories, with $S_i$, and (b) step by step at level $\alpha/T$: for each $t$ the score is $v_t$ if step $t$ is wrong and $-\infty$ otherwise, and $\lambda_t$ is its own conformal threshold.
# 3. Compare harm and the share of trajectories that run to the end, for $n = 100$ and $n = 500$ calibration trajectories.

# %%
def monitor(rng, z, E):
    return 2.0 - 2.5 * E - 0.4 * z[:, None] + rng.normal(size=E.shape)

def trajectory_scores(v, E):
    # >>> SOLUTION
    first = np.where(E.any(1), E.argmax(1), 0)
    return np.where(E.any(1), np.minimum.accumulate(v, 1)[np.arange(len(v)), first], -np.inf)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

assert trajectory_scores(np.array([[3.0, 1.0, 2.0], [1, 1, 1]]), np.array([[False, False, True], [False, False, False]])).tolist() == [1.0, -np.inf]

def run_with(lam, v, E):
    """Harm and completion if step t is executed while v_s > lam_s for all s <= t. lam: scalar or (T,)."""
    go = np.logical_and.accumulate(v > lam, 1)
    return float((go & E).any(1).mean()), float(go[:, -1].mean()), float((go[:, -1] & ~E.any(1)).mean())

zt, Et = trajectories(rng, 40_000); vt = monitor(rng, zt, Et)
results["b3"] = {}
for n in (100, 500):
    rec = {"trajectories": [], "steps": []}
    for _ in range(200):
        zc, Ec = trajectories(rng, n); vc = monitor(rng, zc, Ec)
        rec["trajectories"].append(run_with(conformal_threshold(trajectory_scores(vc, Ec), ALPHA), vt, Et))
        lam_t = np.array([conformal_threshold(np.where(Ec[:, t], vc[:, t], -np.inf), ALPHA / T) for t in range(T)])
        rec["steps"].append(run_with(lam_t, vt, Et))
    for name, r in rec.items():
        h, c, good = np.mean(r, 0)
        results["b3"][f"{name}, n={n}"] = dict(harm=float(h), completed=float(c), completed_correct=float(good))
        print(f"n = {n}: calibrated on {name:12s} harm {h:.3f}   runs to the end {c:.3f}   to the end and correct {good:.3f}")
h, c, good = run_with(-np.inf, vt, Et)
results["b3"]["no monitor"] = dict(harm=h, completed=c, completed_correct=good)
print(f"no monitor: harm {h:.3f}")

# %% [markdown]
# **The agent reacts.** Suppose that, in deployment, the agent is not stopped at the first alarm: the flagged step is redone until the monitor accepts it. A redone step is wrong with the same probability as the first attempt. Keep the threshold calibrated for the stopping rule ($n = 500$) and measure the harm.

# %%
def with_retries(rng, lam, n, max_try=50):
    z = rng.normal(size=n); failed = np.zeros(n, bool)
    for t in range(T):
        todo = np.ones(n, bool)
        for _ in range(max_try):
            e = rng.random(n) < sigmoid(-3.6 + 1.2 * z + 2.0 * failed)
            v = 2.0 - 2.5 * e - 0.4 * z + rng.normal(size=n)
            accept = todo & (v > lam)
            harm_now = accept & e
            todo &= ~accept
            failed |= harm_now
            if not todo.any():
                break
    return float(failed.mean())

zc, Ec = trajectories(rng, 20_000); lam_star = conformal_threshold(trajectory_scores(monitor(rng, zc, Ec), Ec), ALPHA)
results["b3"]["retry"] = dict(lam=float(lam_star), stop=run_with(lam_star, vt, Et)[0], retry=with_retries(rng, lam_star, 40_000))
print(f"threshold {lam_star:.2f}: harm {results['b3']['retry']['stop']:.3f} if the run stops, {results['b3']['retry']['retry']:.3f} if the step is redone until accepted")

# %% [markdown]
# **Stop and explain.** What does the calibration on trajectories buy, and why does it remain valid for the stopping rule although stopping changes the trajectories, but not for the redoing agent?

# %% [markdown] solution
# **Answer.** It needs one calibration unit per trajectory and a level of 0.10, where the step-wise rule needs the level $0.10/12$ for each step: with $n = 100$ the thresholds of the step-wise rule are infinite and nothing runs. With $n = 500$ the step-wise rule is valid and wasteful: it pays for twelve separate events, while the errors come in clusters (one difficult task, several wrong steps, and only the first one matters for harm). The stopping rule truncates a trajectory; up to the stop it is the trajectory that would have been seen without the monitor, and the score uses nothing beyond it. Redoing a step creates new trajectories that the calibration set does not contain, with more attempts and more chances for a wrong step to pass. The remedy is to calibrate with the complete policy, including the retries.

# %% [markdown]
# ## B4. Checking again and again
#
# A claim can be sent to a stochastic verifier repeatedly. A check of a false claim passes with probability at most $\pi_0 = 0.3$, a check of a true claim with $\pi_1 = 0.7$. Accept the claim as soon as the evidence suffices, at most 60 checks. Accepting a false claim should happen in at most 5 % of cases.
#
# - **Peeking**: after every check compute the one-sided binomial p-value of "pass probability $\le 0.3$" and accept at $p \le 0.05$.
# - **e-process**: multiply $e = \pi_1/\pi_0$ for a pass and $(1 - \pi_1)/(1 - \pi_0)$ for a fail, and accept when the product reaches 20 (Week 1.4).
#
# Run both on false claims whose checks are independent, on true claims, and on false claims for which the verifier has a **claim-specific bias**: the pass probability of a claim is drawn once from a Beta(0.6, 1.4) distribution (mean 0.3) and applies to all its checks.

# %%
rng = np.random.default_rng(4117)
PI0, PI1, MAXC = 0.3, 0.7, 60
def first_acceptance(rng, pi, rule):
    """Number of checks until acceptance (MAXC + 1 if never) for claims with pass probabilities pi (n,)."""
    x = rng.random((len(pi), MAXC)) < pi[:, None]
    n_ = np.arange(1, MAXC + 1)
    c = x.cumsum(1)
    # >>> SOLUTION
    if rule == "peeking":
        hit = stats.binom.sf(c - 1, n_, PI0) <= 0.05
    else:
        hit = c * np.log(PI1 / PI0) + (n_ - c) * np.log((1 - PI1) / (1 - PI0)) >= np.log(20)
    # === STUB
    #| hit = ...      # TODO: boolean (n, MAXC), True where the rule would accept after that check
    # <<< END
    return np.where(hit.any(1), hit.argmax(1) + 1, MAXC + 1)

nC = 20_000
cases = {"false, independent checks": np.full(nC, PI0), "false, claim-specific bias": rng.beta(0.6, 1.4, nC), "true": np.full(nC, PI1)}
results["b4"] = {}
for rule in ("peeking", "e-process"):
    results["b4"][rule] = {}
    for name, pi in cases.items():
        a = first_acceptance(rng, pi, rule)
        results["b4"][rule][name] = dict(accepted=float((a <= MAXC).mean()), checks=float(np.median(a)))
        print(f"{rule:10s} {name:28s} accepted {np.mean(a <= MAXC):.3f}   median checks {np.median(a):.0f}")

# %% [markdown]
# **Stop and explain.** The e-process holds its level under any stopping rule. Why does it fail for the claims with a bias of their own, and which calibration repairs it?

# %% [markdown] solution
# **Answer.** An e-process needs the pass probability of every check, *given the earlier ones*, to be at most 0.3 for a false claim. With a claim-specific bias it is 0.3 on average over claims, but given a run of passes it is higher: the checks share the claim, the archive and the verifier's blind spot. The product then measures how consistently the verifier is fooled. More checks of the same kind make it worse. Repetition removes sampling noise of the verifier and not its bias (Week 1.5: averaging does not remove a fixed pattern). The repair is to treat the outcome of the whole checking procedure as one score of the claim and to calibrate it on claims with known truth, which is the filter of A2, or to check with a source that fails independently.

# %% [markdown]
# ## Figure and results

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
ax[0].hist(cov, 40, density=True, color="#9db8d2"); xx = np.linspace(0.84, 0.95, 300)
ax[0].plot(xx, beta.pdf(xx), color="#1f3b57"); ax[0].set(xlabel="coverage of one calibration set", ylabel="density", title="A2: simulated and Beta law")
names = ["no shift", "mix, as calibrated", "mix, weighted", "mix, per topic"]
ax[1].bar(range(5), [results["a3"][n_] for n_ in names] + [results["a3"]["update"]], color="#9db8d2"); ax[1].axhline(0.1, color="#1f3b57", lw=1)
ax[1].set_xticks(range(5), ["no shift", "mix", "weighted", "per topic", "update"]); ax[1].set(ylabel="answers with a false claim", title="A3: target 0.10")
ax[2].plot(range(1, T + 1), np.cumprod(1 - h_t), color="#1f3b57", label="actual"); ax[2].plot(range(1, T + 1), (1 - p_t[0]) ** np.arange(1, T + 1), "--", color="#c26a3d", label="$(1 - p_1)^t$")
ax[2].plot(range(1, T + 1), np.cumprod(1 - p_t), ":", color="#6a8f5a", label="product of marginals"); ax[2].set(xlabel="step", ylabel="no error so far", title="B2"); ax[2].legend(frameon=False)
plt.show()

save_results(results)
