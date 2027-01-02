"""Simulated field, camera and UAV of Project 5, and the planner of Week 5.4 in a form that takes any gain.

PROVIDED. Everything in this file is an assumed teaching model: no number describes an instrument or a vehicle.

What is new against Week 5.4
- The state is x = (f_1 ... f_144, b): the plot means of the stress index and ONE calibration offset b shared by all
  readings of a flight. A reading of plot i is y = f_i + b + noise (Weeks 1.5, 4.14, 5.5).
- All images of a flight are displaced on the ground by delta = p + z * theta: a position offset and a tilt times the
  flying height (Week 5.1, section 9). The field is drawn on a 5 m grid, so a displaced plot reads its surroundings.
- `World` is what happens, `Belief` is what the planner and the map assume. They agree only if you make them agree.

Units: metres, seconds, and standard deviations of the stress index.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg.blas import dtrsm
from scipy.linalg.lapack import dpotrf

# --------------------------------------------------------------------------------------------- geometry of the field
N, CELL = 12, 10.0                                 # 12 x 12 plots of 10 m
SIDE, NC = N * CELL, N * N
_c = (np.arange(N) + 0.5) * CELL
XY = np.array([(a, b) for a in _c for b in _c])
FINE, MARGIN = 5.0, 20.0                            # grid on which the truth is drawn, and its margin around the field
_nf = int((SIDE + 2 * MARGIN) / FINE)
_g = -MARGIN + FINE * (np.arange(_nf) + 0.5)
FXY = np.array([(a, b) for a in _g for b in _g])

# ------------------------------------------------------------------------------------------- vehicle and camera
V_H, V_Z, ACC, YAW = 5.0, 3.0, 2.5, 45.0            # horizontal and vertical speed, acceleration, yaw rate (deg/s)
ALTS = (10.0, 20.0, 40.0)
START = (5.0, 5.0, 0.0, None)                       # x, y, altitude, heading
PIXEL, PATH = 0.3, 0.1                              # noise of a reading: pixel term ~ z, path term ~ z^2
U_OFFSET = 0.2                                      # shared calibration offset of a flight
U_POS, U_TILT = 1.5, np.radians(1.0)                # per axis, shared by a flight


@dataclass(frozen=True)
class World:
    """What happens in the simulation."""
    ell: float = 30.0
    path: float = PATH
    u_offset: float = U_OFFSET
    u_pos: float = U_POS


@dataclass(frozen=True)
class Belief:
    """What planner and map assume."""
    ell: float = 30.0
    h: float = 0.8
    u_offset: float = U_OFFSET
    alts: tuple = ALTS


def matern(r, ell):
    s = np.sqrt(3) * r / ell
    return (1 + s) * np.exp(-s)


_chol, _prior = {}, {}


def _fine_cholesky(ell):
    if ell not in _chol:
        D = np.sqrt(((FXY[:, None] - FXY[None]) ** 2).sum(-1))
        _chol[ell] = np.linalg.cholesky(matern(D, ell) + 1e-8 * np.eye(len(FXY)))
    return _chol[ell]


def prior(belief):
    """Mean and covariance of the 145 state components before take-off. Plot means are averages of four fine cells."""
    key = (belief.ell, belief.u_offset)
    if key not in _prior:
        o = np.array([(a, b) for a in (-2.5, 2.5) for b in (-2.5, 2.5)])
        K = np.zeros((NC, NC))
        for p in o:
            for q in o:
                d = (XY + p)[:, None] - (XY + q)[None]
                K += matern(np.sqrt((d**2).sum(-1)), belief.ell) / 16
        P = np.zeros((NC + 1, NC + 1))
        P[:NC, :NC] = K
        P[NC, NC] = belief.u_offset**2
        _prior[key] = P
    return np.zeros(NC + 1), _prior[key].copy()


class Field:
    """One field with the errors that a whole flight shares. Two flights over the same Field are a pair."""

    def __init__(self, world, seed):
        rng = np.random.default_rng(seed)
        g = (_fine_cholesky(world.ell) @ rng.standard_normal(len(FXY))).reshape(_nf, _nf)
        self.corner = (g[1:, 1:] + g[:-1, 1:] + g[1:, :-1] + g[:-1, :-1]) / 4          # mean of 10 m x 10 m around every fine corner
        self.world = world
        self.offset = world.u_offset * rng.standard_normal()
        self.shift, self.tilt = world.u_pos * rng.standard_normal(2), U_TILT * rng.standard_normal(2)
        self.f = self.at(XY)

    def at(self, xy):
        """Mean index of the 10 m square around each point, bilinear between corners 5 m apart."""
        q = np.clip((np.asarray(xy) + MARGIN) / FINE - 1, 0, _nf - 2 - 1e-9)
        i = q.astype(int)
        t = q - i
        C = self.corner
        a, b = i[:, 0], i[:, 1]
        return ((1 - t[:, 0]) * ((1 - t[:, 1]) * C[a, b] + t[:, 1] * C[a, b + 1]) + t[:, 0] * ((1 - t[:, 1]) * C[a + 1, b] + t[:, 1] * C[a + 1, b + 1]))

    def read(self, counts, z, rng):
        """Mean of the readings of each plot in one leg at altitude z; counts: images per plot. Zero where there is none."""
        y, S = np.zeros(NC), counts > 0
        s2 = (PIXEL * z / 10) ** 2 + (self.world.path * (z / 10) ** 2) ** 2
        y[S] = self.at(XY[S] + self.shift + z * self.tilt) + self.offset + rng.standard_normal(S.sum()) * np.sqrt(s2 / counts[S])
        return y


# ------------------------------------------------------------------------------------- Gaussian update with an offset
def update(m, P, lam, y):
    """Posterior of the state after readings y = f + b + noise with precisions lam (zero: not read)."""
    S = np.flatnonzero(lam)
    if len(S) == 0:
        return m, P
    R = P[S] + P[NC]                                                                   # Cov(f_S + b, x)
    A = R[:, S] + R[:, [NC]] + np.diag(1 / lam[S])
    W = np.linalg.solve(A, np.column_stack([R, y[S] - m[S] - m[NC]]))
    Q = P - R.T @ W[:, :-1]
    return m + R.T @ W[:, -1], (Q + Q.T) / 2


def new_variance(P, lam):
    """Variances of the plots after readings with precisions lam. No readings needed."""
    S = np.flatnonzero(lam)
    v = np.diag(P)[:NC]
    if len(S) == 0:
        return v.copy()
    R = P[S] + P[NC]
    A = R[:, S] + R[:, [NC]]
    A.flat[:: len(S) + 1] += 1 / lam[S]
    B = dtrsm(1.0, dpotrf(A, lower=1)[0], R[:, :NC], lower=1)
    return v - np.einsum("ij,ij->j", B, B)


# ------------------------------------------------------------------------------------------------------ flying
def leg(state, wp):
    """(list of (time, x, y) of the images), duration, new state. Climb on the spot, stop and turn, then the line."""
    x, y, z, hd = state
    X, Y, Z = wp
    t = abs(Z - z) / V_Z
    d = float(np.hypot(X - x, Y - y))
    if d == 0:
        return [(t + 1.0, X, Y)], t + 1.0, (X, Y, Z, hd)
    new = float(np.degrees(np.arctan2(Y - y, X - x)))
    turn = 0.0 if hd is None else abs((new - hd + 180) % 360 - 180)
    if hd is None or turn > 1 or Z != z:
        t += V_H / ACC + turn / YAW
    s = list(np.arange(10.0, d - 1e-6, 10.0)) + [d]
    return [(t + q / V_H, x + (X - x) * q / d, y + (Y - y) * q / d) for q in s], t + d / V_H, (X, Y, Z, new)


_foot, _legs = {}, {}


def footprint(x, y, z):
    key = (round(x, 3), round(y, 3), z)
    if key not in _foot:
        d = XY - np.array([x, y])
        _foot[key] = np.flatnonzero(np.all((d >= -z / 2 - 1e-9) & (d < z / 2 - 1e-9), axis=1))
    return _foot[key]


def image_counts(images, z, t_left=np.inf):
    c = np.zeros(NC)
    for t, x, y in images:
        if t <= t_left:
            c[footprint(x, y, z)] += 1
    return c


def cached_leg(state, w):
    if (state, w) not in _legs:
        images, dt, new = leg(state, w)
        _legs[state, w] = images, dt, new, image_counts(images, w[2])
    return _legs[state, w]


def lawnmower(z, n):
    """Way-points of n lines at altitude z."""
    w = []
    for i, y in enumerate(np.linspace(z / 2, SIDE - z / 2, n)):
        ends = (z / 2, SIDE - z / 2) if i % 2 == 0 else (SIDE - z / 2, z / 2)
        w += [(ends[0], float(y), z), (ends[1], float(y), z)]
    return w


def pattern(way, T):
    """The pattern flown forwards, then backwards, until T: list of (way-point, image counts); and the time of one pass."""
    out, t, state, seq, first = [], 0.0, START, list(way), None
    while t < T:
        for w in seq:
            if state[:3] == w:
                continue
            images, dt, new = leg(state, w)
            out.append((w, image_counts(images, w[2], T - t)))
            t += dt
            state = new
            if t >= T and first is not None:
                break
        first = t if first is None else first
        seq = seq[::-1]
    return out, first


def way_points(alts=ALTS):
    return [(float(x), float(y), z) for z in alts for x in np.arange(z / 2, SIDE - z / 2 + 1e-9, 20.0) for y in np.arange(z / 2, SIDE - z / 2 + 1e-9, 20.0)]


def variance_after(belief, legs, sigma2):
    """Prior and posterior variance of the plots for legs fixed in advance. sigma2(z): variance of one reading."""
    _, P = prior(belief)
    lam = sum(c / sigma2(w[2]) for w, c in legs)
    return np.diag(P)[:NC].copy(), new_variance(P, lam)


def fly_fixed(belief, legs, sigma2, field, rng):
    """Posterior after legs fixed in advance."""
    m, P = prior(belief)
    for w, c in legs:
        m, P = update(m, P, c / sigma2(w[2]), field.read(c, w[2], rng))
    return m, P


def fly_planner(belief, T, gain, sigma2, field=None, rng=None, first=(), overhead=0.0, price=0.0):
    """Greedy planner of Week 5.4: fly the leg with the largest gain per second, update, repeat until T.

    gain(m, v, V_new) -> for every row of V_new (one row per candidate leg, one column per plot) the expected reduction
    of the loss, summed over plots, when the variances fall from v to that row. m, v: current means and variances.
    field=None: only the covariance is propagated (a plan made before take-off).
    first: way-points flown before the planner takes over. overhead: seconds lost before every chosen leg.
    price: stop when the best gain per second is below it.
    Returns m, P, legs, seconds flown, sum of the gains promised.
    """
    m, P = prior(belief)
    state, t, legs, ways, queue, promised = START, 0.0, [], way_points(belief.alts), list(first), 0.0
    while t < T:
        v = np.diag(P)[:NC].copy()
        lost = 0.0 if queue else overhead
        left = T - t - lost
        cand = []
        for w in (queue[:1] or ways):
            if w == state[:3]:
                continue
            images, dt, new, c = cached_leg(state, w)
            if images[0][0] > left:
                continue
            if images[-1][0] > left:
                c = image_counts(images, w[2], left)
            cand.append((w, dt, new, c, min(dt, left) + lost))
        if not cand:
            break
        g = gain(m[:NC], v, np.array([new_variance(P, c / sigma2(w[2])) for w, _, _, c, _ in cand]))
        rate = g / np.array([d[-1] for d in cand])
        k = int(np.flatnonzero(rate >= rate.max() - 1e-9 * abs(rate.max()))[0])          # mirror-image legs tie: the first in the list wins
        if not queue and rate[k] < price:
            break
        queue = queue[1:]
        w, dt, state, c, _ = cand[k]
        promised += float(g[k])
        y = np.zeros(NC) if field is None else field.read(c, w[2], rng)
        if field is None:
            y = (m[:NC] + m[NC]) * (c > 0)                                             # the mean stays at the prior
        m, P = update(m, P, c / sigma2(w[2]), y)
        legs.append((w, c))
        t += dt + lost
    return m, P, legs, min(t, T), promised


__all__ = ["World", "Belief", "Field", "replace"]
