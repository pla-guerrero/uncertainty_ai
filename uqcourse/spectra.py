"""A synthetic oxygen A band, filters and target spectra for Weeks 1.7 and 1.8.

**This is a teaching model, not a spectroscopic database.** The line positions and strengths are
generated from simple formulas that reproduce the look of the band at about 760 nm: a dense R
branch with a band head near 759.6 nm and a P branch of separated lines towards 770 nm, with
saturated line cores. The total strength is scaled so that a Gaussian filter of 1 nm width at
760.7 nm sees a band depth of 0.40 at a solar zenith angle of 30 degrees, the value of the default
`Scene`. Use it to learn how the retrieval responds to filters, angles and paths. For real data,
replace it by a line-by-line calculation or a measured irradiance spectrum.
"""
from __future__ import annotations

import numpy as np

P0 = 1013.25            # hPa
T0 = 288.15             # K
SCALE_HEIGHT_M = 8434.0  # homogeneous-atmosphere height: the vertical column equals this path at surface density
GAMMA_SURFACE = 0.0030  # Lorentz half-width in nm at P0
GAMMA_COLUMN = 0.0020   # effective half-width in nm for the whole vertical column
_STRENGTH = 13.305036   # nm; calibrated so that band_depth(760.7, 757.9, 1.0) == 0.40 at sza 30 deg (tests/test_package.py)

IN_CENTRE, OUT_CENTRE, FWHM = 760.7, 757.9, 1.0


def grid(lo: float = 750.0, hi: float = 772.0, step: float = 0.001) -> np.ndarray:
    """Wavelength grid in nm, fine enough to resolve the lines."""
    return np.arange(lo, hi + step / 2, step)


def o2a_lines() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic line centres (nm) and relative strengths (sum to 1)."""
    m = np.arange(1, 27)
    pos_r = 762.10 - 0.19 * m + 0.0036 * m**2          # converges to a band head near 759.6 nm
    m_p = np.arange(1, 31)
    pos_p = 762.10 + 0.21 * m_p + 0.0040 * m_p**2
    boltz = lambda k: (2 * k + 1) * np.exp(-0.0075 * k * (k + 1))
    pos = np.concatenate([pos_r, pos_r + 0.035, pos_p, pos_p + 0.055])     # doublets
    s = np.concatenate([boltz(m), 0.8 * boltz(m), boltz(m_p), 0.8 * boltz(m_p)])
    return pos, s / s.sum()


def o2_optical_depth(wl: np.ndarray, column: float = 1.0, gamma: float = GAMMA_COLUMN) -> np.ndarray:
    """Optical depth of `column` vertical columns of oxygen, with Lorentzian lines of half-width `gamma` (nm)."""
    pos, s = o2a_lines()
    tau = np.zeros_like(wl)
    for p, si in zip(pos, s):
        tau += si * gamma / np.pi / ((wl - p) ** 2 + gamma**2)
    return column * _STRENGTH * tau


def airmass(sza_deg: float) -> float:
    return 1.0 / np.cos(np.radians(sza_deg))


def transmittance_down(wl: np.ndarray, sza_deg: float = 30.0, pressure: float = P0) -> np.ndarray:
    """Direct-beam transmittance of oxygen from the top of the atmosphere to a surface at `pressure` hPa."""
    rel = pressure / P0
    return np.exp(-o2_optical_depth(wl, column=rel * airmass(sza_deg), gamma=GAMMA_COLUMN * rel))


def transmittance_path(wl: np.ndarray, length_m: float, pressure: float = P0, temperature: float = T0) -> np.ndarray:
    """Transmittance of oxygen along a path of `length_m` near the surface (Beer–Lambert, homogeneous)."""
    column = length_m / SCALE_HEIGHT_M * (pressure / P0) * (T0 / temperature)
    return np.exp(-o2_optical_depth(wl, column=column, gamma=GAMMA_SURFACE * pressure / P0))


def irradiance(wl: np.ndarray, sza_deg: float = 30.0, pressure: float = P0, continuum: float = 1200.0) -> np.ndarray:
    """Spectral irradiance at the surface: a flat continuum times the oxygen transmittance."""
    return continuum * transmittance_down(wl, sza_deg, pressure)


def gaussian_response(wl: np.ndarray, centre: float, fwhm: float = FWHM) -> np.ndarray:
    sigma = fwhm / 2.354820045
    return np.exp(-0.5 * ((wl - centre) / sigma) ** 2)


def band_mean(wl: np.ndarray, spectrum: np.ndarray, response: np.ndarray) -> float:
    """Response-weighted mean of a spectrum (uniform grid)."""
    return float(np.sum(response * spectrum) / np.sum(response))


def shifted_centre(centre: float, theta_deg, n_eff: float = 2.0):
    """Centre wavelength of an interference filter at angle of incidence `theta_deg` (blue shift)."""
    return centre * np.sqrt(1.0 - (np.sin(np.radians(theta_deg)) / n_eff) ** 2)


def band_depth(wl: np.ndarray, E: np.ndarray, centre_in: float = IN_CENTRE, centre_out: float = OUT_CENTRE,
               fwhm: float = FWHM) -> float:
    """Ratio of in-band to out-of-band band-mean of the spectrum E."""
    return band_mean(wl, E, gaussian_response(wl, centre_in, fwhm)) / band_mean(wl, E, gaussian_response(wl, centre_out, fwhm))


def fluorescence_shape(wl: np.ndarray, peak: float = 740.0, sigma: float = 23.0, at: float = IN_CENTRE) -> np.ndarray:
    """Far-red fluorescence emission, normalised to 1 at wavelength `at`."""
    g = lambda x: np.exp(-0.5 * ((x - peak) / sigma) ** 2)
    return g(wl) / g(at)


def reflectance(wl: np.ndarray, r0: float = 0.40, slope_per_nm: float = 0.0, at: float = IN_CENTRE) -> np.ndarray:
    """Reflectance factor, linear in wavelength around `at`."""
    return r0 * (1.0 + slope_per_nm * (wl - at))
