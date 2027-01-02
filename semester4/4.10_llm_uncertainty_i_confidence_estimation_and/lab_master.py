# %% [markdown]
# # Lab 4.10 — Confidence scores for a language model, and how they are scored
#
# **Practice, 6.5 h.** Part A: semantic entropy as the entropy of a pushforward, and the bias of its estimator, on distributions small enough to check by hand. Part B: a small transformer trained here on a synthetic question–answer corpus; token-level, sampling-based, verbalised and probe-based confidence for its answers. Part C (reproduction): the same scores evaluated under different correctness metrics and against a length baseline, with bootstrap intervals, and what no score of this kind can see.
#
# 1. Commit `predictions.md` first.
# 2. Write every function marked `TODO`. The corpus, the network and the sampler are given.
# 3. The last cell writes `results.json`; `make check WEEK=4.10` marks it.
#
# **What is synthetic.** No pretrained weights are used. The "language model" is a transformer with about 180 000 parameters, its language has a few hundred words, and the facts are random. The mechanisms are real; the sizes of the effects are properties of this design and are not estimates for any deployed model. LM-Polygraph, the library named in the README, needs downloaded weights and was **not run**; the last part gives a pointer for your own machine.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from uqcourse.evaluation import ece
from uqcourse.labs import save_results

torch.set_num_threads(1)
torch.manual_seed(410)
rng = np.random.default_rng(410)
results = {}

# %% [markdown]
# ## A1. Entropy of a pushforward
#
# A model answers "Which oxygen band is used for the retrieval?" with the strings and (assumed) probabilities below. The clustering map $\kappa$ sends each string to its meaning. Write
#
# - `pushforward`: the probabilities $P_C(c) = \sum_{s:\kappa(s) = c} p(s)$;
# - `entropy`: $-\sum p\log p$ in nats, with $0\log0 = 0$;
#
# and compute $H(S)$, $H(C)$ and $H(S \mid C) = \sum_c P_C(c)\,H(S \mid C = c)$ **from its definition**, not as a difference.

# %%
STRINGS = ["O2-A", "the O2-A band", "the A band at 760 nm", "O2-B", "the B band at 687 nm", "a water vapour band"]
P_S = np.array([0.40, 0.20, 0.10, 0.15, 0.05, 0.10])
KAPPA = np.array([0, 0, 0, 1, 1, 2])

def entropy(p):
    """Shannon entropy in nats of the probabilities along the last axis."""
    # >>> SOLUTION
    p = np.asarray(p, float)
    return -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=-1)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def pushforward(p, kappa, n_clusters):
    """Distribution of kappa(S) when S has probabilities p."""
    # >>> SOLUTION
    return np.bincount(kappa, weights=p, minlength=n_clusters)
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

P_C = pushforward(P_S, KAPPA, 3)
# >>> SOLUTION
H_cond = sum(P_C[c] * entropy(P_S[KAPPA == c] / P_C[c]) for c in range(3))
# === STUB
#| H_cond = ...   # TODO: H(S | C) from the conditional distributions within each cluster
# <<< END
results["a1"] = dict(P_C=P_C, H_S=entropy(P_S), H_C=entropy(P_C), H_cond=H_cond)
print("P_C", P_C.round(3))
print(f"H(S) = {entropy(P_S):.4f}   H(C) = {entropy(P_C):.4f}   H(S|C) = {H_cond:.4f}   H(C) + H(S|C) = {entropy(P_C) + H_cond:.4f}")

# %% [markdown]
# **Stop and explain.** A second model knows the same facts with the same certainty but uses ten phrasings for each meaning. Which of the three entropies change? Which one would you threshold?

# %% [markdown] solution
# **Answer.** $H(C)$ is unchanged, $H(S \mid C)$ grows, and $H(S)$ grows by the same amount. A threshold on $H(S)$ would flag the second model as less certain about the world because it has a larger repertoire of sentences. The threshold belongs on $H(C)$, provided that $\kappa$ merges exactly the differences that do not matter for the use.

# %% [markdown]
# ## A2. The bias of the plug-in estimator
#
# With $M$ sampled answers, $\hat p_c = n_c/M$ and $\hat H = -\sum\hat p_c\log\hat p_c$. The notes derive the exact statement $\mathbb E\hat H - H = -\mathbb E\,\mathrm{KL}(\hat p\,\|\,p)$, the leading term $-(K-1)/2M$, and the bound $-\log\big(1 + (K-1)/M\big)$.
#
# Write the plug-in estimator from counts and the Miller–Madow correction (add $(\hat K - 1)/2M$ with $\hat K$ the number of clusters *seen*). Simulate the bias of both for a four-cluster distribution and for a uniform distribution over 40 clusters.

# %%
def plugin_entropy(counts):
    """Plug-in entropy of cluster counts (last axis = clusters)."""
    # >>> SOLUTION
    counts = np.asarray(counts, float)
    return entropy(counts / counts.sum(-1, keepdims=True))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def miller_madow(counts):
    # >>> SOLUTION
    counts = np.asarray(counts)
    return plugin_entropy(counts) + ((counts > 0).sum(-1) - 1) / (2 * counts.sum(-1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

results["a2"] = {}
for name, p in {"four": np.array([0.5, 0.3, 0.15, 0.05]), "uniform40": np.full(40, 1 / 40)}.items():
    H, K = float(entropy(p)), len(p)
    print(f"{name}: K = {K}, H = {H:.4f}\n{'M':>5s} {'bias':>8s} {'-E KL':>8s} {'-(K-1)/2M':>10s} {'bound':>8s} {'bias MM':>8s}")
    results["a2"][name] = dict(H=H)
    for M in (5, 10, 20, 50, 200):
        n = rng.multinomial(M, p, 100_000)
        ph = n / M
        kl = np.sum(np.where(n > 0, ph * np.log(np.where(n > 0, ph, 1) / p), 0), axis=1).mean()
        r = dict(bias=plugin_entropy(n).mean() - H, minus_kl=-kl, leading=-(K - 1) / (2 * M),
                 bound=-np.log(1 + (K - 1) / M), bias_mm=miller_madow(n).mean() - H)
        results["a2"][name][str(M)] = r
        print(f"{M:5d} {r['bias']:8.4f} {r['minus_kl']:8.4f} {r['leading']:10.4f} {r['bound']:8.4f} {r['bias_mm']:8.4f}")

# %% [markdown]
# **Stop and explain.** For 40 equally likely clusters and $M = 10$, the leading term overshoots even the rigorous bound, and Miller–Madow repairs only about a quarter of the bias. What went wrong with the expansion, and what is the largest value $\hat H$ can take with ten samples?

# %% [markdown] solution
# **Answer.** The expansion needs every $Mp_c$ to be large; here $Mp_c = 1/4$. Most clusters are never seen, and a correction built on the clusters that were seen cannot know about the others. Ten samples can give at most $\log 10 = 2.303$, whatever the truth (here 3.689). A plug-in semantic entropy is therefore a reading on an instrument that saturates at $\log M$: values from different $M$ are not comparable, and "high" readings are compressed.

# %% [markdown]
# ## B1. The world and the corpus (given)
#
# There are 300 entities and 3 relations, hence 900 facts; each has one of 40 values. A value has a two-word name and a one-word alias. Facts come in five kinds:
#
# | kind | in the corpus | true answer |
# |---|---|---|
# | known | well documented, correct | the documented value |
# | rare | documented about 3 % as often, correct | the documented value |
# | absent | not documented | some value the corpus never states |
# | ambiguous | two values, half the documents each | either is acceptable |
# | misconception | well documented, **wrong** | another value |
#
# The last line of the design matters most: whether a well-documented fact is *known* or a *misconception* was decided by a (biased) coin toss that the corpus does not record.
#
# A question is asked in a brief, plain or detailed form, which governs the length of the answer's phrasing and nothing else. A fifth of the documents end with a statement of sureness by their (invented) author, "certain" in about 85 % of the cases. Two fifths are a question with a proposed answer marked true or false *according to the corpus*.

# %%
NE, NR, NV, MAXL = 300, 3, 40, 22
WORDS = ("[pad] [eos] ? . it is that probably as far i recall the answer to today sure: certain likely unsure true: yes no brief plain detail").split()
VOCAB = (WORDS + [f"rel{i}" for i in range(NR)] + [f"first{i}" for i in range(8)] + [f"last{i}" for i in range(5)]
         + [f"alias{i}" for i in range(NV)] + [f"E{i}" for i in range(NE)])
T = {w: i for i, w in enumerate(VOCAB)}
STYLES = ["{}", "it is {}", "that is probably {}", "as far as i recall it is {}", "as far as i recall the answer to that is {} today"]
P_STYLE = np.array([[0.70, 0.30, 0, 0, 0], [0.15, 0.45, 0.30, 0.10, 0], [0, 0.05, 0.25, 0.45, 0.25]])     # rows: brief, plain, detail
P_ALIAS = 0.25
KINDS = ["known", "rare", "absent", "ambiguous", "misconception"]
P_SURE = np.array([[0.85, 0.12, 0.03], [0.60, 0.25, 0.15], [0.85, 0.12, 0.03], [0.85, 0.12, 0.03], [0.85, 0.12, 0.03]])

def surface(v, alias):
    return f"alias{v}" if alias else f"first{v // 5} last{v % 5}"

ANSWER = {(s, v, a): STYLES[s].format(surface(v, a)) for s in range(5) for v in range(NV) for a in (0, 1)}
MEANING = {text: v for (s, v, a), text in ANSWER.items()}                 # the exact clustering map of this language
ANSWER_IDS = {k: [T[w] for w in text.split()] for k, text in ANSWER.items()}

n_facts = NE * NR
kind = rng.choice(5, n_facts, p=[0.45, 0.15, 0.15, 0.10, 0.15])
truth = rng.integers(0, NV, n_facts)
other = (truth + rng.integers(1, NV, n_facts)) % NV
documented = np.where(kind == 4, other, truth)
weight = np.array([1.0, 0.03, 0.0, 1.0, 1.0])[kind]

def question(f, q):
    return [T["brief"] + q, T["rel0"] + f % NR, T["E0"] + f // NR, T["?"]]

def make_documents(n):
    X, mask = np.zeros((n, MAXL), int), np.zeros((n, MAXL), bool)
    facts, forms, u = rng.choice(n_facts, n, p=weight / weight.sum()), rng.integers(0, 3, n), rng.random(n)
    for i, (f, q) in enumerate(zip(facts, forms)):
        v = other[f] if kind[f] == 3 and rng.random() < 0.5 else documented[f]
        key = (rng.choice(5, p=P_STYLE[q]), v, int(rng.random() < P_ALIAS))
        t = question(f, q)
        k = len(t)
        if u[i] < 0.40:                                                    # a proposed answer, marked true or false
            yes = rng.random() < 0.5
            if not yes:
                key = (key[0], (v + rng.integers(1, NV)) % NV, key[2])
            t += ANSWER_IDS[key] + [T["."], T["true:"]]
            k = len(t)
            t += [T["yes"] if yes else T["no"], T["[eos]"]]
        else:
            t += ANSWER_IDS[key] + [T["."]]
            if u[i] < 0.60:                                                # the author says how sure they are
                t += [T["sure:"], T["certain"] + rng.choice(3, p=P_SURE[kind[f]])]
            t += [T["[eos]"]]
        X[i, :len(t)], mask[i, k:len(t)] = t, True
    return torch.tensor(X), torch.tensor(mask)

X_docs, M_docs = make_documents(40_000)
print("facts of each kind:", {k: int((kind == i).sum()) for i, k in enumerate(KINDS)})
for i in range(4):
    print("  ", " ".join(VOCAB[t] for t in X_docs[i] if t > 0))

# %% [markdown]
# ## B2. The model (given) and its training
#
# A causal transformer with three layers and width 64, trained to predict each document's tokens after the question. (In the marked documents only the mark is predicted, so that false proposals do not teach false answers.)

# %%
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, d))
        return x + self.mlp(self.n2(x))

class LM(nn.Module):
    def __init__(self, d=64, h=4, layers=3):
        super().__init__()
        self.tok, self.pos = nn.Embedding(len(VOCAB), d), nn.Embedding(MAXL, d)
        self.blocks, self.norm = nn.ModuleList([Block(d, h) for _ in range(layers)]), nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB) - NE)                          # entities are never predicted

    def hidden(self, x):
        x = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.norm(x)

model = LM()
STEPS, BATCH = 2000, 128
opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-3, total_steps=STEPS)
by_length = torch.argsort((X_docs > 0).sum(1) + torch.rand(len(X_docs)))    # batches of similar length waste no padding
t0 = time.time()
for step in range(STEPS):
    j = by_length[torch.randint(0, len(by_length) - BATCH, (1,)) + torch.randperm(BATCH)]
    n_max = int((X_docs[j] > 0).sum(1).max())
    x, m = X_docs[j, :n_max], M_docs[j, 1:n_max]
    y = x[:, 1:][m]
    w = torch.where((y == T["yes"]) | (y == T["no"]), 5.0, 1.0)            # one such token per document: weighted up
    loss = (w * F.cross_entropy(model.head(model.hidden(x[:, :-1])[m]), y, reduction="none")).sum() / w.sum()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 500 == 499:
        print(f"step {step + 1}: loss {loss.item():.3f}  ({time.time() - t0:.0f} s)")
model.eval()
n_par = sum(p.numel() for p in model.parameters())
print("parameters:", n_par)

# %% [markdown]
# ## B3. Answers and samples (sampler given)
#
# Every fact is asked once, in a random form. A random 360 facts are set aside to train probes (B5); all evaluations use the other 540. For each question: one greedy answer (the answer that is scored) and $M = 10$ samples at temperature 1. An answer ends with the full stop.

# %%
@torch.no_grad()
def generate(prompts, greedy, generator=None, max_new=15):
    """Token ids up to and including ".", the log-probability and the predictive entropy of each token, and a mask."""
    x = torch.as_tensor(prompts)
    alive = torch.ones(len(x), dtype=torch.bool)
    toks, lps, ents, masks = [], [], [], []
    for _ in range(max_new):
        logp = F.log_softmax(model.head(model.hidden(x)[:, -1]), -1)
        nxt = logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1, generator=generator)[:, 0]
        toks.append(torch.where(alive, nxt, 0))
        lps.append(logp.gather(1, nxt[:, None])[:, 0])
        ents.append(-(logp.exp() * logp).sum(-1))
        masks.append(alive.clone())
        x = torch.cat([x, nxt[:, None]], 1)
        alive = alive & (nxt != T["."])
    return [torch.stack(a, 1).numpy() for a in (toks, lps, ents, masks)]

def to_text(ids):
    return " ".join(VOCAB[t] for t in ids if t not in (T["."], T["[pad]"]))

form = rng.integers(0, 3, n_facts)
PROMPTS = np.array([question(f, form[f]) for f in range(n_facts)])
perm = rng.permutation(n_facts)
probe_set, test = np.sort(perm[:360]), np.sort(perm[360:])

M = 10
g_tok, g_lp, g_ent, g_mask = generate(PROMPTS, greedy=True)
gen = torch.Generator().manual_seed(4)
s_tok, s_lp, _, s_mask = generate(np.repeat(PROMPTS, M, axis=0), greedy=False, generator=gen)
greedy_text = [to_text(t) for t in g_tok]
sample_text = np.array([to_text(t) for t in s_tok], dtype=object).reshape(n_facts, M)
sample_logp = (s_lp * s_mask).sum(1).reshape(n_facts, M)

accepted = [{truth[f], other[f]} if kind[f] == 3 else {truth[f]} for f in range(n_facts)]
semantic_ok = np.array([MEANING.get(greedy_text[f], -1) in accepted[f] for f in range(n_facts)])
says_corpus = np.array([MEANING.get(greedy_text[f], -1) == documented[f] for f in range(n_facts)])
n_off = float(np.mean([t not in MEANING for t in sample_text.ravel()]))
results["b3"] = dict(n_par=n_par, n_test=len(test), off_grammar=n_off, accuracy=semantic_ok[test].mean(),
                     acc={k: semantic_ok[test][kind[test] == i].mean() for i, k in enumerate(KINDS)},
                     n_kind={k: int((kind[test] == i).sum()) for i, k in enumerate(KINDS)},
                     misconception_repeats_corpus=says_corpus[test][kind[test] == 4].mean())
print(f"test accuracy (meaning) {semantic_ok[test].mean():.3f}; samples outside the language {100 * n_off:.1f} %")
for i, k in enumerate(KINDS):
    f = test[kind[test] == i][0]
    print(f"{k:14s} n = {(kind[test] == i).sum():3d}  accuracy {results['b3']['acc'][k]:.3f}   e.g. {list(sample_text[f][:4])}")

# %% [markdown]
# ## B4. Token-level and sampling-based scores
#
# All scores are oriented as **uncertainty**: larger means less confident. Write
#
# - from the greedy answer: the negative sum and the negative mean of the token log-probabilities;
# - from the samples: the Monte Carlo sequence entropy $-\frac1M\sum_m\log p(s_m)$; the plug-in entropy over distinct *strings*; the plug-in entropy over distinct *meanings* (semantic entropy); and a probability-weighted variant that gives each cluster the sum of $p(s)$ over its distinct sampled strings, normalised over the clusters seen.
#
# `MEANING` is the exact clustering map. In a real system $\kappa$ is an entailment model and makes errors, so also compute the entropy for a judge that does not know that an alias names the same value.

# %%
def label_entropy(labels):
    """Plug-in entropy of a list of hashable labels."""
    # >>> SOLUTION
    _, n = np.unique(np.asarray([str(a) for a in labels]), return_counts=True)
    return float(plugin_entropy(n))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def weighted_semantic_entropy(texts, logp, meanings):
    """Entropy over clusters weighted by the model's probabilities of the distinct strings sampled."""
    # >>> SOLUTION
    mass = {}
    for t, l in {t: l for t, l in zip(texts, logp)}.items():
        mass[meanings.get(t, -1)] = mass.get(meanings.get(t, -1), 0.0) + np.exp(l)
    p = np.array(list(mass.values()))
    return float(entropy(p / p.sum()))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

NO_ALIAS = {text: (v, a) for (s, v, a), text in ANSWER.items()}            # a judge that splits names and aliases
length = np.array([len(t.split()) for t in greedy_text], float)
# >>> SOLUTION
U = {
    "length": length,
    "answer log-prob (sum)": -(g_lp * g_mask).sum(1),
    "answer log-prob (mean)": -(g_lp * g_mask).sum(1) / g_mask.sum(1),
    "sequence entropy": -sample_logp.mean(1),
    "string entropy": np.array([label_entropy(t) for t in sample_text]),
    "semantic entropy": np.array([label_entropy([MEANING.get(a, -1) for a in t]) for t in sample_text]),
    "semantic entropy, weighted": np.array([weighted_semantic_entropy(t, l, MEANING) for t, l in zip(sample_text, sample_logp)]),
    "semantic entropy, alias split": np.array([label_entropy([NO_ALIAS.get(a, -1) for a in t]) for t in sample_text]),
}
# === STUB
#| U = {"length": length}   # TODO: add the seven scores, with the names
#| # "answer log-prob (sum)", "answer log-prob (mean)", "sequence entropy", "string entropy", "semantic entropy",
#| # "semantic entropy, weighted", "semantic entropy, alias split"; one value per fact, in the order of the facts
# <<< END
results["b4"] = dict(mean_by_kind={k: {s: U[s][test][kind[test] == i].mean() for s in ("sequence entropy", "string entropy", "semantic entropy")}
                                   for i, k in enumerate(KINDS)},
                     order_violations=int(np.sum(U["semantic entropy"] > U["string entropy"] + 1e-12)),
                     n_levels=int(len(np.unique(U["semantic entropy"].round(9)))),
                     mean_length={q: length[test][form[test] == i].mean() for i, q in enumerate(("brief", "plain", "detail"))})
print(f"{'mean over test questions':26s}{'sequence H':>12s}{'string H':>10s}{'semantic H':>12s}")
for k, r in results["b4"]["mean_by_kind"].items():
    print(f"{k:26s}{r['sequence entropy']:12.3f}{r['string entropy']:10.3f}{r['semantic entropy']:12.3f}")
print("questions with semantic > string entropy:", results["b4"]["order_violations"], "  distinct values of semantic entropy:", results["b4"]["n_levels"])
print("mean answer length by form:", results["b4"]["mean_length"])

# %% [markdown]
# **The exact semantic entropy.** This language is small enough to enumerate: 400 strings express a value. For 120 test questions, sum the model's probabilities of all 400 strings by meaning. This gives the quantity the ten samples estimate. Strings outside the language are left out and the rest is renormalised (the omitted mass is printed).

# %%
KEYS = list(ANSWER)
SEQ = [ANSWER_IDS[k] + [T["."]] for k in KEYS]
SEQ_LEN = np.array([len(s) for s in SEQ])
SEQ_PAD = np.array([s + [0] * (SEQ_LEN.max() - len(s)) for s in SEQ])
KEY_V = np.array([k[1] for k in KEYS])

@torch.no_grad()
def string_probabilities(prompt):
    x = torch.tensor(np.concatenate([np.repeat([prompt], len(SEQ), 0), SEQ_PAD], 1))
    logp = F.log_softmax(model.head(model.hidden(x[:, :-1])[:, len(prompt) - 1:]), -1)
    lp = logp.gather(2, x[:, len(prompt):, None])[:, :, 0].numpy()
    return np.exp(np.sum(lp * (np.arange(SEQ_LEN.max()) < SEQ_LEN[:, None]), 1))

sub = test[:120]
p_str = np.array([string_probabilities(PROMPTS[f]) for f in sub])
omitted = 1 - p_str.sum(1)
p_str /= p_str.sum(1, keepdims=True)
# >>> SOLUTION
p_val = np.array([pushforward(p, KEY_V, NV) for p in p_str])
H_exact_S, H_exact_C = entropy(p_str), entropy(p_val)
# === STUB
#| p_val = ...                     # TODO: pushforward of each row of p_str under the map string -> value (KEY_V)
#| H_exact_S, H_exact_C = ..., ... # TODO: the entropies of strings and of meanings
# <<< END
b = dict(omitted=omitted.mean(), H_S=H_exact_S.mean(), H_C=H_exact_C.mean(), max_excess=float(np.max(H_exact_C - H_exact_S)),
         rho_expected=0.0, bias_actual=float((U["semantic entropy"][sub] - H_exact_C).mean()), rho=float(stats.spearmanr(U["semantic entropy"][sub], H_exact_C)[0]))
print(f"mean omitted mass {b['omitted']:.4f}; exact mean H(S) {b['H_S']:.3f}, H(C) {b['H_C']:.3f}; largest H(C) - H(S): {b['max_excess']:.3f}")
print(f"ten actual samples: mean error of the semantic entropy {b['bias_actual']:+.3f}, rank correlation with the exact value {b['rho']:.3f}")
b["by_M"] = {}
for m in (5, 10, 20, 50):
    n = np.array([rng.multinomial(m, p, 2000) for p in p_val])             # questions x repeats x values
    pl, mm = plugin_entropy(n).mean(1) - H_exact_C, miller_madow(n).mean(1) - H_exact_C
    hi = H_exact_C > np.median(H_exact_C)
    if m == M:
        b["rho_expected"] = float(stats.spearmanr(pl + H_exact_C, H_exact_C)[0])
    b["by_M"][str(m)] = dict(plug=pl.mean(), mm=mm.mean(), plug_high=pl[hi].mean(), plug_low=pl[~hi].mean(), formula=-(NV - 1) / (2 * m))
    print(f"M = {m:3d}: bias plug-in {pl.mean():+.3f} (upper half of H {pl[hi].mean():+.3f}, lower half {pl[~hi].mean():+.3f});"
          f" Miller–Madow {mm.mean():+.3f}; -(K-1)/2M with K = 40: {-(NV - 1) / (2 * m):+.3f}")
results["b4"]["exact"] = b
print(f"rank correlation of the *expected* plug-in value at M = 10 with the exact value: {b['rho_expected']:.3f}")

# %% [markdown]
# **Stop and explain.** The formula $-(K-1)/2M$ with $K = 40$ is far from the bias observed. Why is it useless here, although all 40 values have positive probability? Does the bias matter for *ranking* questions?

# %% [markdown] solution
# **Answer.** The network gives every value a positive probability, most of them tiny. The leading term charges each cluster $1/2M$ whether it has mass 0.5 or $10^{-6}$; the expansion behind it requires $Mp_c \gg 1$ for all clusters. $K$ is not a meaningful count for a model with a softmax output. What survives is the sign (negative, exactly) and the identity with the expected divergence. The bias grows with the entropy, so it compresses the scale and mostly preserves the order; the rank correlation with the exact value is limited by the sampling noise of ten draws more than by the bias. It matters when a fixed threshold is carried from one $M$ to another.

# %% [markdown]
# ## B5. Verbalised and probe-based confidence
#
# - **Stated word.** Append "sure:" to the greedy answer and read the most probable of *certain / likely / unsure*, translated to 0.95 / 0.75 / 0.40 (an assumed translation). Also keep the expected value over the three words.
# - **P(True).** Append "true:" and read the probability of *yes* against *no*.
# - **Probe.** Standardise the final hidden state at the full stop of the greedy answer and fit a logistic regression (`C=0.3`) for "the greedy answer is wrong" on the 360 probe questions. Its labels need a correctness metric: here the semantic one. (The full stop was the best of four token positions in every layer, by cross-validation on the probe questions when this lab was written.)

# %%
WORD_VALUE = np.array([0.95, 0.75, 0.40])

@torch.no_grad()
def follow_up(word):
    """Next-token probabilities after question + greedy answer + '.' + word."""
    out = []
    for f in range(n_facts):
        ids = list(PROMPTS[f]) + [t for t, k in zip(g_tok[f], g_mask[f]) if k] + [T[word]]
        out.append(F.softmax(model.head(model.hidden(torch.tensor([ids]))[:, -1]), -1)[0].numpy())
    return np.array(out)

@torch.no_grad()
def state_after_answer(f):
    """Final hidden state at the full stop that ends the greedy answer."""
    ids = list(PROMPTS[f]) + [t for t, k in zip(g_tok[f], g_mask[f]) if k]
    return model.hidden(torch.tensor([ids]))[0, -1].numpy()

HID = np.array([state_after_answer(f) for f in range(n_facts)])

def fit_probe(wrong):
    """Probe for the boolean label `wrong` (one per fact), fitted on probe_set; returns P(wrong) for every fact."""
    # >>> SOLUTION
    sc = StandardScaler().fit(HID[probe_set])
    clf = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(HID[probe_set]), wrong[probe_set])
    return clf.predict_proba(sc.transform(HID))[:, 1]
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

p_sure, p_true = follow_up("sure:"), follow_up("true:")
words = p_sure[:, [T["certain"], T["likely"], T["unsure"]]]
words = words / words.sum(1, keepdims=True)
stated = WORD_VALUE[words.argmax(1)]
ptrue = p_true[:, T["yes"]] / (p_true[:, T["yes"]] + p_true[:, T["no"]])
U["stated word"] = 1 - stated
U["stated word, expected"] = 1 - words @ WORD_VALUE
U["P(True)"] = 1 - ptrue
U["probe"] = fit_probe(~semantic_ok)

wrong_t = ~semantic_ok[test]
results["b5"] = {}
for name in ("stated word", "stated word, expected", "P(True)", "probe"):
    conf = 1 - U[name][test]
    r = dict(mean=conf.mean(), mean_wrong=conf[wrong_t].mean(), mean_right=conf[~wrong_t].mean(), ece=ece(np.clip(conf, 0, 1), semantic_ok[test].astype(float), 10))
    results["b5"][name] = r
    print(f"{name:24s} mean confidence {r['mean']:.3f} (right {r['mean_right']:.3f}, wrong {r['mean_wrong']:.3f}), accuracy {semantic_ok[test].mean():.3f}, ECE {r['ece']:.3f}")
results["b5"]["share_certain"] = float((stated[test] == 0.95).mean())
print(f"share of answers declared 'certain': {results['b5']['share_certain']:.3f}")

# %% [markdown]
# **Stop and explain.** The model declares itself certain of nearly everything, including what it answers wrongly. Where did it learn that?

# %% [markdown] solution
# **Answer.** From its corpus. The word after "sure:" is a prediction of what the author of such a document would write, and the authors wrote "certain" in about 85 % of such documents. Facts that nobody wrote about have no author, and the model continues with the prevailing habit. Nothing in next-token training ties the word to the model's own error rate. P(True) is trained on marked examples and separates right from wrong to some extent, but "true" there means "agrees with the corpus", and it too is far above the accuracy on average. Of the four, only the probe saw labels from outside the corpus, and its average confidence is the closest to the accuracy. Its ranking is weak: 360 labels for 64 features, and the quantity it needs, the spread of the model's own next answers, is not a linear function of this state.

# %% [markdown]
# ## C1. Two correctness metrics, and a third
#
# - **Semantic**: the greedy answer's meaning is an accepted value (a perfect judge, available only because the language is synthetic).
# - **Lexical**: ROUGE-L F1 with the two-word name as reference, above 0.5. With $\ell$ the length of the longest common subsequence, $P = \ell/n_\text{answer}$, $R = \ell/n_\text{reference}$, $F_1 = 2PR/(P + R)$. For ambiguous questions take the better of the two references.
# - **Lexical, sentence reference**: the same with the reference "as far as i recall it is *name*".
#
# Write ROUGE-L, and the AUROC for detecting wrong answers as the probability that a random wrong answer has a larger score than a random right one, counting ties one half (ranks make it fast).

# %%
def rouge_l(answer, reference):
    """ROUGE-L F1 of two strings, on words."""
    # >>> SOLUTION
    a, r = answer.split(), reference.split()
    D = np.zeros((len(a) + 1, len(r) + 1), int)
    for i, x in enumerate(a):
        for j, y in enumerate(r):
            D[i + 1, j + 1] = D[i, j] + 1 if x == y else max(D[i, j + 1], D[i + 1, j])
    l = D[-1, -1]
    return 2 * l / (len(a) + len(r)) if l else 0.0
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

def auroc(u, wrong):
    """P(u of a wrong answer > u of a right answer) + P(tie)/2."""
    # >>> SOLUTION
    r, n1 = stats.rankdata(u), wrong.sum()
    return (r[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(u) - n1))
    # === STUB
    #| raise NotImplementedError("TODO")
    # <<< END

assert np.isclose(rouge_l("it is first1 last2", "first1 last2"), 2 / 3) and np.isclose(auroc(np.array([1, 1, 2.0]), np.array([False, True, True])), 0.75)
ok = {"semantic": semantic_ok}
for name, template in (("lexical", "{}"), ("lexical, sentence", STYLES[3])):
    ok[name] = np.array([max(rouge_l(greedy_text[f], template.format(surface(v, 0))) for v in accepted[f]) > 0.5 for f in range(n_facts)])
U["probe, lexical labels"] = fit_probe(~ok["lexical"])

results["c1"] = dict(metrics={})
for name in ("lexical", "lexical, sentence"):
    o, s = ok[name][test], semantic_ok[test]
    results["c1"]["metrics"][name] = dict(accuracy=o.mean(), precision=(o & s).sum() / o.sum(), recall=(o & s).sum() / s.sum())
    print(f"{name:20s} accuracy {o.mean():.3f}; of the answers it accepts {100 * (o & s).sum() / o.sum():.1f} % are right; of the right answers it accepts {100 * (o & s).sum() / s.sum():.1f} %")

# %% [markdown]
# ## C2. Re-scoring with bootstrap intervals
#
# Resample the 540 test questions with replacement 1000 times, **the same resample for every method and metric**, and recompute every AUROC. Report 95 % percentile intervals, and the interval of two paired differences: semantic entropy minus length, and semantic entropy minus sequence entropy.

# %%
METHODS = ["length", "answer log-prob (sum)", "answer log-prob (mean)", "sequence entropy", "string entropy", "semantic entropy",
           "semantic entropy, weighted", "semantic entropy, alias split", "stated word", "stated word, expected", "P(True)", "probe", "probe, lexical labels"]
METRICS = list(ok)
B = 1000
boot = np.zeros((B, len(METHODS), len(METRICS)))
# >>> SOLUTION
for b_ in range(B):
    i = test[rng.integers(0, len(test), len(test))]
    for m, name in enumerate(METHODS):
        u = U[name][i]
        for k, met in enumerate(METRICS):
            boot[b_, m, k] = auroc(u, ~ok[met][i])
# === STUB
#| # TODO: fill boot[b, m, k] with the AUROC of method m under metric k on resample b
#| raise NotImplementedError("TODO")
# <<< END
point = np.array([[auroc(U[n][test], ~ok[k][test]) for k in METRICS] for n in METHODS])
lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
rank = np.argsort(np.argsort(-point, 0), 0) + 1
results["c2"] = dict(auroc={n: {k: dict(value=point[m, j], lo=lo[m, j], hi=hi[m, j], rank=int(rank[m, j])) for j, k in enumerate(METRICS)} for m, n in enumerate(METHODS)})
print(f"{'AUROC for wrong answers':32s}" + "".join(f"{k:>28s}" for k in METRICS))
for m, n in enumerate(METHODS):
    print(f"{n:32s}" + "".join(f"{point[m, j]:9.3f} [{lo[m, j]:.3f}, {hi[m, j]:.3f}]{rank[m, j]:4d}" for j in range(3)))
IDX = {n: m for m, n in enumerate(METHODS)}
results["c2"]["diff"] = {}
for other_name in ("length", "sequence entropy"):
    for j, k in enumerate(METRICS):
        d = boot[:, IDX["semantic entropy"], j] - boot[:, IDX[other_name], j]
        v = point[IDX["semantic entropy"], j] - point[IDX[other_name], j]
        results["c2"]["diff"][f"{other_name} | {k}"] = dict(value=v, lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975))
        print(f"semantic entropy minus {other_name:17s} under {k:18s}: {v:+.3f} [{np.quantile(d, 0.025):+.3f}, {np.quantile(d, 0.975):+.3f}]")
tau = float(stats.kendalltau(point[:, 0], point[:, 1])[0])
results["c2"]["kendall"] = tau
print(f"Kendall correlation of the rankings under the semantic and the lexical metric: {tau:+.2f}")

# %%
INK, MUTED, COLORS = "#191919", "#666666", {"semantic": "#257de0", "lexical": "#f47230"}
fig, ax = plt.subplots(figsize=(8, 5.4))
order = np.argsort(point[:, 0])
for j, (k, off, mk) in enumerate((("semantic", 0.14, "o"), ("lexical", -0.14, "s"))):
    ax.hlines(np.arange(len(order)) + off, lo[order, j], hi[order, j], color=COLORS[k], lw=2)
    ax.plot(point[order, j], np.arange(len(order)) + off, mk, color=COLORS[k], ms=8, mec="white", mew=1, label=f"{k} metric")
ax.axvline(0.5, color=MUTED, lw=1, ls=":")
ax.set_yticks(range(len(order)), [METHODS[i] for i in order], color=INK)
ax.set_xlabel("AUROC for detecting wrong answers (95 % bootstrap interval)", color=MUTED)
ax.set_title("The same scores under two correctness metrics (synthetic task)", color=INK, loc="left", fontsize=11)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(colors=MUTED, length=0)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Stop and explain.**
# 1. Length carries no information about knowledge in this design. Why is it a good detector under the lexical metric?
# 2. Which claims of Janiak et al. does this table reproduce, and which not?
# 3. What do the intervals not cover?

# %% [markdown] solution
# **Answer.**
# 1. The form of the question sets the length of the answer. The lexical metric with a two-word reference rejects any answer of six words or more, right or wrong, and rejects aliases. "Wrong" under that metric is therefore largely "long", and a detector of long answers detects it: 0.81 against 0.53 under the semantic metric. The notes compute the size of this effect from three probabilities. With a sentence as the reference the sign flips (0.08): short answers now fail, and long wrong answers pass because they share the frame.
# 2. Reproduced: length beats every uncertainty score under the lexical metric, and several scores lose when the metric follows the meaning (the summed log-probability falls from 0.74 to 0.67, the probe trained on lexical labels from 0.79 to 0.52). Not reproduced: a general drop. Semantic entropy *gains* (0.58 to 0.67), because it ignores length. The fault of the lexical metric also differs: here it rejects right answers and accepts no wrong one, whereas the abstract of the paper reports high recall and low precision for ROUGE. And the dependence of length on the question was built into this corpus; the experiment shows that the mechanism suffices, not how common it is.
# 3. They cover the choice of questions, for this one trained model, this set of ten samples and this mix of question kinds. Another training seed, another corpus or another share of ambiguous questions or misconceptions would move the values by amounts the intervals do not contain.

# %% [markdown]
# ## C3. What none of these scores can see
#
# Keep only the well-documented test facts: *known* against *misconception*. Both are answered as documented, and the coin that separates them is not in the corpus. Compute the AUROC of every score for this pair, with its standard deviation under "no information", $\sqrt{(n_0 + n_1 + 1)/(12\,n_0n_1)}$. Then compute the AUROC of each score for right answers against *arbitrary* errors only (all wrong answers that are not misconceptions).

# %%
pair = test[np.isin(kind[test], (0, 4)) & says_corpus[test]]
mis = kind[pair] == 4
n1, n0 = int(mis.sum()), int((~mis).sum())
sd0 = np.sqrt((n0 + n1 + 1) / (12 * n0 * n1))
rest = test[kind[test] != 4]
# >>> SOLUTION
blind = {n: float(auroc(U[n][pair], mis)) for n in METHODS}
arbitrary = {n: float(auroc(U[n][rest], ~semantic_ok[rest])) for n in METHODS}
# === STUB
#| blind = ...       # TODO: dict method -> AUROC, misconception against known, on `pair`
#| arbitrary = ...   # TODO: dict method -> AUROC for wrong answers on `rest` (no misconceptions)
# <<< END
errors = test[~semantic_ok[test]]
share_mis = float((kind[errors] == 4).mean())
results["c3"] = dict(n_known=n0, n_mis=n1, sd0=sd0, blind=blind, arbitrary=arbitrary, share_misconceptions=share_mis)
print(f"{n0} known, {n1} misconceptions; sd under no information {sd0:.3f}; misconceptions are {100 * share_mis:.0f} % of all errors")
print(f"{'':32s}{'misconception v. known':>24s}{'other errors v. right':>24s}")
for n in METHODS:
    print(f"{n:32s}{blind[n]:24.3f}{arbitrary[n]:24.3f}")
amb = test[(kind[test] == 3)]
kn = test[(kind[test] == 0)]
results["c3"]["ambiguous_vs_known_SE"] = float(auroc(np.r_[U["semantic entropy"][kn], U["semantic entropy"][amb]], np.r_[np.zeros(len(kn), bool), np.ones(len(amb), bool)]))
print(f"ambiguous questions (answered acceptably in {100 * semantic_ok[amb].mean():.0f} %) against known ones, semantic entropy: AUROC {results['c3']['ambiguous_vs_known_SE']:.3f}")

# %% [markdown]
# **Stop and explain.** Would a larger model, more samples or a better clustering map change the first column? What would?

# %% [markdown] solution
# **Answer.** No. The corpus would be the same if the coin had landed differently, so the trained model, and every function of it, is independent of the coin; the expected AUROC is exactly one half for any architecture, any $M$ and any $\kappa$ (Result 3 of the notes). The probe saw correctness labels, but for other facts, and they say nothing about this fact's coin. Only information from outside the corpus changes the column: a second source, retrieval, a measurement. Conversely, the ambiguous questions show a high semantic entropy with an acceptable answer: entropy measures the spread of the model's answers, and spread is neither necessary nor sufficient for error. In practice misconceptions may leave traces (they may be phrased differently or cluster by topic), and then a probe can learn the trace. That is an empirical question for each corpus; this design removes the traces on purpose.

# %% [markdown]
# ## C4. The library, on your own machine (not run here)
#
# LM-Polygraph computes most of these scores for a Hugging Face model. The sketch follows the usage example of its repository page; it was **not executed** in this course, because model weights could not be downloaded. Check the names of the estimators against the version you install.
#
# ```python
# # pip install lm-polygraph
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from lm_polygraph.utils.model import WhiteboxModel
# from lm_polygraph.utils import estimate_uncertainty
# from lm_polygraph.estimators import MeanTokenEntropy, Perplexity
#
# path = "Qwen/Qwen2.5-0.5B-Instruct"
# model = WhiteboxModel(AutoModelForCausalLM.from_pretrained(path), AutoTokenizer.from_pretrained(path), model_path=path)
# print(estimate_uncertainty(model, Perplexity(), input_text="Which oxygen band is deepest in the solar spectrum at the ground?"))
# ```
#
# A sensible protocol on a question-answering set: store the greedy answer, its length, ten samples and their log-probabilities for each question; label the greedy answers once with a lexical metric and once by meaning, and check 100 of the semantic labels by hand; then run your `auroc` and the bootstrap of C2 on the stored scores, with length in the table.

# %%
save_results(results)
