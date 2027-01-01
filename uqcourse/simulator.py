"""Synthetic case study: sun-induced fluorescence by Fraunhofer line discrimination (FLD).

Two narrow bands are observed, one inside the O2-A absorption feature ("in") and one on the
nearby continuum ("out"). With reflectance r and fluorescence F assumed equal in both bands,

    L_in  = r * E_in  / pi + F
    L_out = r * E_out / pi + F

and the standard FLD retrieval is

    F = (E_out * L_in - E_in * L_out) / (E_out - E_in).

Units used throughout the course: irradiance E in mW m^-2 nm^-1, radiance L and fluorescence F
in mW m^-2 nm^-1 sr^-1. The default numbers are round, plausible values chosen so that the
arithmetic in the notes can be followed by hand; they are not a calibration of any instrument.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Scene:
    """True state of a vegetated target under solar illumination."""

    E_out: float = 1200.0  # continuum irradiance
    depth: float = 0.40    # d = E_in / E_out, band depth seen by a ~1 nm filter
    r: float = 0.40        # reflectance factor, equal in both bands
    F: float = 1.5         # fluorescence radiance

    @property
    def E_in(self) -> float:
        return self.depth * self.E_out

    def radiances(self) -> tuple[float, float]:
        """Return the true (L_in, L_out)."""
        return self.r * self.E_in / np.pi + self.F, self.r * self.E_out / np.pi + self.F

    def inputs(self) -> np.ndarray:
        """True input vector x = (L_in, L_out, E_in, E_out)."""
        L_in, L_out = self.radiances()
        return np.array([L_in, L_out, self.E_in, self.E_out])


def fld(L_in, L_out, E_in, E_out):
    """Standard FLD retrieval of fluorescence. Works on scalars and arrays."""
    return (E_out * L_in - E_in * L_out) / (E_out - E_in)


def fld_sensitivities(L_in, L_out, E_in, E_out) -> np.ndarray:
    """Analytic partial derivatives of F with respect to (L_in, L_out, E_in, E_out)."""
    D = E_out - E_in
    return np.array([
        E_out / D,
        -E_in / D,
        E_out * (L_in - L_out) / D**2,
        E_in * (L_out - L_in) / D**2,
    ])


@dataclass(frozen=True)
class Camera:
    """Linear camera with Poisson shot noise and Gaussian read noise.

    DN = dark + response * L * t_exp + noise, where the noise variance in DN^2 follows the
    photon-transfer relation  var = gain * (mean - dark) + read_noise**2.
    """

    response: float = 1.5e5   # DN per (radiance unit * second)
    gain: float = 0.5         # DN per electron
    read_noise: float = 4.0   # DN
    dark: float = 100.0       # DN
    full_well: float = 65535.0

    def mean_dn(self, L, t_exp: float):
        return self.dark + self.response * np.asarray(L, dtype=float) * t_exp

    def expose(self, L, t_exp: float, rng: np.random.Generator, shape=None) -> np.ndarray:
        """Simulate frames. `L` may be a scalar or an array broadcastable to `shape`."""
        mean = self.mean_dn(L, t_exp)
        if shape is not None:
            mean = np.broadcast_to(mean, shape)
        electrons = rng.poisson(np.clip(mean - self.dark, 0, None) / self.gain)
        dn = self.dark + self.gain * electrons + rng.normal(0.0, self.read_noise, size=np.shape(mean))
        return np.clip(dn, 0, self.full_well)


def radiometric_coefficient(dn_mean: float, dark: float, L_ref: float) -> float:
    """Coefficient c such that L = c * (DN - dark), from one reference radiance."""
    return L_ref / (dn_mean - dark)


@dataclass
class Sensor:
    """Pixel-array sensor with fixed-pattern noise, dark current and a mild non-linearity (Week 1.5).

    Signal chain for pixel i, exposure t, radiance L:

        S_i      = response * L * t * g_i + dark_rate * t          mean signal above offset, in DN
        e_i      ~ Poisson(S_i / gain)                             photo- and dark electrons
        lin_i    = gain * e_i                                      ideal linear output
        out_i    = lin_i * (1 - nonlinearity * lin_i / full_well)  compression towards full well
        DN_i     = round(o_i + out_i + read noise)                 offset, read noise, digitisation

    g_i (PRNU) and o_i (offset with DSNU) are fixed per pixel: the same in every frame.
    """

    shape: tuple = (64, 80)
    response: float = 1.5e5      # DN per (radiance unit * second)
    gain: float = 0.5            # K, DN per electron
    read_noise: float = 4.0      # DN
    offset: float = 100.0        # DN
    dark_rate: float = 200.0     # DN per second
    prnu: float = 0.01           # relative standard deviation of pixel response
    dsnu: float = 2.0            # standard deviation of pixel offset, DN
    nonlinearity: float = 0.02   # fractional compression at full well
    full_well: float = 65535.0
    pattern_seed: int = 0
    _g: np.ndarray = field(init=False, repr=False)
    _o: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.pattern_seed)
        self._g = 1.0 + self.prnu * rng.standard_normal(self.shape)
        self._o = self.offset + self.dsnu * rng.standard_normal(self.shape)

    def mean_signal(self, L, t_exp: float) -> np.ndarray:
        """Mean signal above offset per pixel, before the non-linearity, in DN."""
        return self.response * np.asarray(L, dtype=float) * t_exp * self._g + self.dark_rate * t_exp

    def expose(self, L, t_exp: float, rng: np.random.Generator, n_frames: int = 1) -> np.ndarray:
        """Return frames of shape (n_frames, ny, nx) in integer DN (stored as float)."""
        S = np.broadcast_to(self.mean_signal(L, t_exp), self.shape)
        lin = self.gain * rng.poisson(S / self.gain, size=(n_frames, *self.shape))
        out = lin * (1.0 - self.nonlinearity * lin / self.full_well)
        dn = self._o + out + self.read_noise * rng.standard_normal((n_frames, *self.shape))
        return np.clip(np.round(dn), 0, self.full_well)
