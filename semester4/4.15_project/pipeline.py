"""What Project 3 already built, in the form that Project 4 needs: provided, read it once.

Reading flights of a manifest into a table; the learned correction of the band depth (network and two coefficients);
unit-wise summaries. The new parts of this project are written in the notebook.

A table is a dict: x of shape (campaign, patch, 9), the injected label or truth, and the indices `day`, `flight`, `passes`.
Columns of x: L_in, L_out, band depth from the reference, sun angle at the reference (deg), its rate (deg/min), minutes
since the reference, variance of L_in, variance of L_out, relative variance of the band depth.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from uqcourse import data

IN, OUT, D, TH, Q, T, VIN, VOUT, VD = range(9)
CENTRE, WIDTH = (32.5, 0.0, 1.5), (7.2, 0.092, 0.87)        # standardisation of (sun angle, rate, minutes), from Project 3
UNIT = 1e-3                                                 # the networks return the relative depth correction in this unit


# ---------------------------------------------------------------- reading
def read_calibration(manifest):
    """Per camera: dark level, DN per radiance unit, DN per electron, read variance; scale uncertainty; exposure."""
    levels, cal = data.load_calibration(manifest), {}
    for c in ("in", "out"):
        lv = [v for v in levels if v.camera == c]
        dark = float(np.mean([v.dark_level() for v in lv]))
        S, L = np.array([v.roi_means().mean() - dark for v in lv]), np.array([v.radiance_ref for v in lv])
        var = np.array([v.frames.var(axis=0, ddof=1).mean() for v in lv])
        read = float(np.mean([v.dark.var(axis=0, ddof=1).mean() for v in lv if v.dark is not None]))
        cal[c] = dict(dark=dark, gain=float(S @ L / (L @ L)), K=float(S @ (var - read) / (S @ S)), read=read)
    return cal, float(np.median([v.u_rel_radiance_ref for v in levels])), levels[0].exposure_s


def patch_table(frames, cal, factor, patch, grid, roi=None):
    """Radiance and its noise variance for grid[0] x grid[1] patches of patch x patch pixels, spread evenly over the region."""
    out = {}
    for c in ("in", "out"):
        f = frames[c] if roi is None else frames[c][:, roi[0]:roi[1], roi[2]:roi[3]]
        m = f.mean(axis=0)
        y0, x0 = (np.linspace(0, n - patch, g).round().astype(int) for n, g in zip(m.shape, grid))
        S = np.array([m[y:y + patch, x:x + patch].mean() for y in y0 for x in x0]) - cal[c]["dark"]
        g = cal[c]["gain"] * factor
        out[c] = (S / g, (cal[c]["K"] * np.clip(S, 0, None) + cal[c]["read"]) / g**2 / (len(f) * patch**2))
    return out


def read_flight(entry, manifest, cal, t_cal, patch, grid, minutes_if_missing):
    """Rows of x for the panel passes and for the field of one flight. Needs a `reference`; everything else may be missing."""
    from pathlib import Path
    root = Path(manifest["_root"])
    stack = lambda pattern: {c: np.stack([data.read_tif(p)[0] for p in sorted(root.glob(pattern[c]))]) for c in ("in", "out")}
    factor = entry["exposure_s"] / t_cal if entry.get("exposure_s") and t_cal else 1.0
    table = lambda frames, roi=None: patch_table(frames, cal, factor, patch, grid, roi)
    geo = entry.get("geometry", {})
    th, q = geo.get("sza_deg", np.nan), geo.get("sza_rate_deg_per_min", np.nan)
    ref = entry["reference"]
    ref_frames, passes = stack(ref["frames"]), entry.get("panel_passes") or []
    halves = not passes                                     # without panel passes the second half of the reference is the panel, at t = 0
    n = min(len(f) for f in ref_frames.values())
    r = table({c: f[: n // 2] if halves else f for c, f in ref_frames.items()}, ref.get("roi"))
    d, v_d = r["in"][0] / r["out"][0], r["in"][1] / r["in"][0] ** 2 + r["out"][1] / r["out"][0] ** 2

    def rows(p, t):
        cols = (p["in"][0], p["out"][0], d, th, q, t, p["in"][1], p["out"][1], v_d)
        return np.stack([np.broadcast_to(c, d.shape) for c in cols], axis=-1)

    panels = [rows(table({c: f[n // 2:] for c, f in ref_frames.items()}, ref.get("roi")), 0.0)] if halves else [rows(table(stack(p["frames"]), p.get("roi")), p["minutes"]) for p in passes]
    field_minutes = entry.get("field_minutes", minutes_if_missing)
    field = rows(table(stack(entry["frames"])), field_minutes)
    path, truth = root / entry["name"] / "truth_fluorescence.npy", np.full(len(d), np.nan)
    if path.exists():
        F = np.load(path)
        y0, x0 = (np.linspace(0, n_ - patch, g).round().astype(int) for n_, g in zip(F.shape, grid))
        truth = np.array([F[y:y + patch, x:x + patch].mean() for y in y0 for x in x0])
    return dict(name=entry["name"], day=str(entry.get("day", entry["name"])), panel=np.stack(panels), field=field, truth=truth, role=entry.get("role"), halves=halves, minutes_assumed="field_minutes" not in entry)


def assemble(flights, kind):
    """Table of one campaign from the output of read_flight for several flights."""
    days = {d: i for i, d in enumerate(dict.fromkeys(f["day"] for f in flights))}
    x, truth, day, fl, pa, n_pass = [], [], [], [], [], 0
    for i, f in enumerate(flights):
        block = f["panel"] if kind == "panel" else f["field"][None]
        for b in block:
            x.append(b); truth.append(np.zeros(len(b)) if kind == "panel" else f["truth"])
            day.append(np.full(len(b), days[f["day"]])); fl.append(np.full(len(b), i)); pa.append(np.full(len(b), n_pass))
            n_pass += 1
    return dict(x=np.concatenate(x)[None], truth=np.concatenate(truth)[None], day=np.concatenate(day), flight=np.concatenate(fl), passes=np.concatenate(pa), names=list(days))


def inject(table, seed, top=3.0):
    """Add a known fluorescence iota, uniform on (0, top), to both calibrated radiances of every panel patch."""
    iota = np.random.default_rng(seed).uniform(0, top, table["x"].shape[:2])
    x = table["x"].copy()
    x[..., IN] += iota
    x[..., OUT] += iota
    return {**table, "x": x, "label": iota}


# ---------------------------------------------------------------- the learned correction
def needed_correction(table, u_haze):
    """Per pass: inputs (campaign, pass, 3), the correction c for which the FLD returns the label, and its variance.

    (L_in - d L_out) / (1 - d) = iota has the solution d = (L_in - iota) / (L_out - iota), so the target is
    c = (L_in - iota) / [(L_out - iota) d_hat] - 1. Patches of one pass share the inputs and the haze; their noise averages.
    """
    x, n = table["x"], table["passes"].max() + 1
    A = (table["passes"] == np.arange(n)[:, None]).astype(float)
    A /= A.sum(axis=1, keepdims=True)                       # (pass, patch): takes the mean over a pass
    a, b = x[..., IN] - table["label"], x[..., OUT] - table["label"]
    c = a / (b * x[..., D]) - 1
    v = x[..., VIN] / a**2 + x[..., VOUT] / b**2 + x[..., VD]
    inputs = np.einsum("pn,cnk->cpk", A, x[..., [TH, Q, T]])
    return inputs, c @ A.T, v @ (A**2).T + (u_haze * inputs[..., 2]) ** 2, np.array([table["day"][table["passes"] == p][0] for p in range(n)])


def _mlp(par, a):
    for k in range(0, len(par), 2):
        a = a @ par[k] + par[k + 1]
        if k < len(par) - 2:
            a = torch.tanh(a)
    return a[..., 0]


def train_networks(inputs, c, v, weights, decay, seed, hidden=24, steps=600):
    """One network per campaign and member. inputs (C, p, 3), c and v (C, p), weights (C, M, p) of the passes. Returns parameters."""
    C, M, p = weights.shape
    rep = lambda a: torch.tensor(np.array(a), dtype=torch.float32).repeat_interleave(M, 0)
    z = rep((inputs - np.array(CENTRE)) / np.array(WIDTH))
    y, w = rep(c / UNIT), rep(UNIT**2 / v) * torch.tensor(np.array(weights), dtype=torch.float32).reshape(C * M, p)
    gen, par, sizes = torch.Generator().manual_seed(seed), [], (3, hidden, hidden, 1)
    for k, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
        par += [(torch.randn(C * M, i, o, generator=gen) / i**0.5 * (0.1 if k == 2 else 1.0)).requires_grad_(), torch.zeros(C * M, 1, o).requires_grad_()]
    opt = torch.optim.Adam(par, 1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        loss = (w * (y - _mlp(par, z)) ** 2).mean(dim=1).sum() + decay * sum((a**2).sum() for a in par[::2])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return dict(par=[a.detach().double() for a in par], shape=(C, M))


def network_members(nets, x):
    """Relative depth correction of every member: (C, M, n)."""
    z = torch.tensor((x[..., [TH, Q, T]] - np.array(CENTRE)) / np.array(WIDTH)).repeat_interleave(nets["shape"][1], 0)
    return UNIT * _mlp(nets["par"], z).numpy().reshape(*nets["shape"], -1)


def repair_basis(a):
    """Two-coefficient correction q t [c0 + c1 (theta - 32.5)]; a = (theta, q, t)."""
    qt = a[..., 1] * a[..., 2]
    return np.stack([qt, qt * (a[..., 0] - CENTRE[0])], axis=-1)


def fit_repair(inputs, c, v, weights):
    """Weighted least squares for every campaign and member: coefficients (C, M, 2)."""
    B, w = repair_basis(inputs), weights / v[:, None]
    return np.linalg.solve(np.einsum("cpi,cmp,cpj->cmij", B, w, B), np.einsum("cpi,cmp,cp->cmi", B, w, c)[..., None])[..., 0]


def repair_members(coef, x):
    return np.einsum("cni,cmi->cmn", repair_basis(x[..., [TH, Q, T]]), coef)


# ---------------------------------------------------------------- unit-wise summaries
def unit_means(v, unit):
    """Mean per unit: (C, n) -> (C, number of units)."""
    return np.stack([v[..., unit == u].mean(axis=-1) for u in np.unique(unit)], axis=-1)


def t_interval(a, level=0.95):
    """Mean of independent unit values with its t interval, the standard error and the number of units."""
    a = np.asarray(a, float)
    n, se = len(a), a.std(ddof=1) / len(a) ** 0.5
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return dict(mean=float(a.mean()), half=float(h), se=float(se), n=n)


def interval_score(e, half, alpha):
    """Width plus penalty for an interval of half-width `half` whose centre misses by e."""
    return 2 * half + 2 / alpha * np.clip(np.abs(e) - half, 0, None)
