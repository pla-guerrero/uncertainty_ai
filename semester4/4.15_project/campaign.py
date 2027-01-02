"""The stand-in campaign of Project 4: many small flights, as .tif files or as arrays.

`uqcourse.data` generates a calibration and two flights, one of them with a reference. An evaluation over flying days
needs many more. `write_campaign` copies the calibration of that stand-in and adds flights in the same layout, with the
extra manifest keys of brief.md, section 3. `simulate` draws the same design as patch means, without files, for as many
campaigns as wanted. Both use the same function for the truth, `draw`.

Everything here is a TEACHING MODEL. The sizes of the effects are those of Project 3 (rounded from Project 1's stand-in);
the haze drift, the season and the number of flying days are assumptions.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import tifffile
import yaml

from uqcourse import data, spectra
from uqcourse.data.standin import band_depth_map
from uqcourse.simulator import Camera

PATCH, GRID = 8, (2, 3)                        # pixels per patch side; patches per frame (rows, columns)
N_REF, N_PASS, N_FIELD = 6, 3, 4               # frames of the reference, of one panel pass, of the pass over the field
PASSES, FLIGHTS_PER_DAY = 3, 2                 # panel passes per flight; flights per day
SEASON, MINUTES = (20.0, 45.0), (0.0, 3.0)     # sun zenith angle in degrees; minutes after the reference

U_SCALE, U_SESSION, U_HAZE = 0.02, 0.0015 * 2**0.5, 3e-4        # relative; relative; relative per minute, one value per day
U_HEIGHT, KAPPA_F = 5.0, 4e-4                  # m; absorption of fluorescence per metre
RESPONSE = {"in": 300.0, "out": 290.0}         # true DN per radiance unit at the exposure of the calibration
GAIN_E, READ = 0.5, 4.0                        # DN per electron; DN

_WL = spectra.grid()
_SZA = np.arange(15.0, 72.1, 0.5)
_DEPTH = np.array([spectra.band_depth(_WL, spectra.irradiance(_WL, a)) for a in _SZA])
SUN_30 = 8.65e-4                               # Project 1: largest relative drift of the depth per minute at 30 degrees


def depth(sza):
    """Band depth in the centre of the frame against the sun zenith angle: the course's synthetic spectrum."""
    return np.interp(sza, _SZA, _DEPTH)


RATE = SUN_30 / abs(float((np.log(depth(31)) - np.log(depth(29))) / 2))        # largest rate of the sun angle, degrees per minute
_a = np.linspace(*SEASON, 251)
SUN = float(RATE * np.sqrt(np.mean(np.gradient(np.log(depth(_a)), _a) ** 2)))   # the same drift for the whole season (Project 3)


def _blocks(a):
    return a.reshape(GRID[0], PATCH, GRID[1], PATCH).mean(axis=(1, 3))


POSITION = _blocks(band_depth_map((GRID[0] * PATCH, GRID[1] * PATCH))).ravel()
POSITION = POSITION / depth(30.0)              # depth of each patch over that of the centre: the filters shift with angle


def ids(n_days, patches):
    """Day, flight and pass index of every patch in the flat order (day, flight, patch). patches: 'panel' or 'field'."""
    g = GRID[0] * GRID[1]
    p = PASSES * g if patches == "panel" else g
    day = np.repeat(np.arange(n_days), FLIGHTS_PER_DAY * p)
    flight = np.repeat(np.arange(n_days * FLIGHTS_PER_DAY), p)
    return dict(day=day, flight=flight, passes=np.arange(len(day)) // g)


def draw(n_camp, n_days, seed, sza=SEASON, haze=1.0, height=1.0, off=()):
    """Truth of a campaign design. Arrays have the shape (campaign, day, flight, pass, patch), with ones where constant.

    `off` switches sources off without changing any other random number: 'haze drift', 'path height'.
    """
    rng, g = np.random.default_rng(seed), GRID[0] * GRID[1]
    f = (n_camp, n_days, FLIGHTS_PER_DAY, 1, 1)
    th, q = rng.uniform(*sza, f), rng.uniform(-RATE, RATE, f)
    w = haze * U_HAZE * rng.standard_normal((n_camp, n_days, 1, 1, 1)) * ("haze drift" not in off)
    dh = height * U_HEIGHT * rng.standard_normal(f) * ("path height" not in off)
    E_out = 1200 * np.cos(np.radians(th)) / np.cos(np.radians(30))
    t_p = MINUTES[0] + (MINUTES[1] - MINUTES[0]) * (np.arange(PASSES)[:, None] + rng.uniform(size=(*f[:3], PASSES, 1))) / PASSES
    t_f = rng.uniform(0.5, MINUTES[1], f)
    d_of = lambda t: depth(th + q * t) * POSITION * (1 + w * t)
    R_p = rng.uniform(0.2, 0.45, (*f[:3], PASSES, 1)) * E_out / np.pi
    r, F = rng.uniform(0.3, 0.5, (*f[:3], 1, g)), rng.uniform(0.5, 2.5, (*f[:3], 1, g))
    R_f, F_s = r * E_out / np.pi, F * (1 - KAPPA_F * dh / (1 - d_of(t_f)))
    d0, R_ref = depth(th) * POSITION, 0.5 * E_out / np.pi
    full = lambda a, p: np.broadcast_to(a, (*f[:3], p, g))
    return dict(sza=th, rate=q, t_panel=t_p, t_field=t_f, F=full(F, 1), correction=dict(panel=full(d_of(t_p) / d0 - 1, PASSES), field=full(d_of(t_f) / d0 - 1, 1)),
                sun_only=dict(panel=full(depth(th + q * t_p) / depth(th) - 1, PASSES), field=full(depth(th + q * t_f) / depth(th) - 1, 1)),
                reference=dict(L_in=full(d0 * R_ref, 1), L_out=full(R_ref, 1)), panel=dict(L_in=full(d_of(t_p) * R_p, PASSES), L_out=full(R_p, PASSES)),
                field=dict(L_in=full(d_of(t_f) * R_f + F_s, 1), L_out=full(R_f + F_s, 1)))


def campaign_errors(n_camp, seed, off=()):
    """Scale error of the calibration (common to both cameras) and session error (differential): one value per campaign."""
    z = np.random.default_rng(seed).standard_normal((2, n_camp, 1, 1, 1, 1))
    return dict(scale=U_SCALE * z[0] * ("scale" not in off), session=U_SESSION * z[1] * ("session" not in off))


def simulate(err, n_days, seed, noise=True, off=(), **world):
    """Patch means of `len(err['scale'])` campaigns without files. Returns {'panel', 'field'}: tables as `pipeline.read_flight` makes them."""
    n_camp = len(err["scale"])
    tr, rng = draw(n_camp, n_days, seed, off=off, **world), np.random.default_rng(seed + 50_000)
    gain = {c: RESPONSE[c] * np.ones((n_camp, 1, 1, 1, 1)) / (1 + err["scale"]) for c in RESPONSE}        # what the analyst divides by
    sign = {"in": 0.5, "out": -0.5}

    def see(L, c, frames, on):
        S = L * RESPONSE[c] * (1 - sign[c] * err["session"])
        v = (GAIN_E * S + READ**2) / (frames * PATCH**2)
        return (S + on * np.sqrt(v) * rng.standard_normal(S.shape)) / gain[c], v / gain[c] ** 2

    ref = {c: see(tr["reference"][f"L_{c}"], c, N_REF, "reference noise" not in off) for c in RESPONSE}
    d, v_d = ref["in"][0] / ref["out"][0], ref["in"][1] / ref["in"][0] ** 2 + ref["out"][1] / ref["out"][0] ** 2
    out = {}
    for kind, frames in (("panel", N_PASS), ("field", N_FIELD)):
        (a, va), (b, vb) = (see(tr[kind][f"L_{c}"], c, frames, "signal noise" not in off) for c in ("in", "out"))
        cols = (a, b, d, tr["sza"], tr["rate"], tr["t_panel" if kind == "panel" else "t_field"], va, vb, v_d)
        x = np.stack([np.broadcast_to(c, a.shape) for c in cols], axis=-1).reshape(n_camp, -1, len(cols))
        flat = lambda v: np.array(v).reshape(n_camp, -1)
        out[kind] = dict(x=x, truth=np.zeros(x.shape[:2]) if kind == "panel" else flat(tr["F"]), sun_only=flat(tr["sun_only"][kind]), correction=flat(tr["correction"][kind]), **ids(n_days, kind))
    return out


def write_campaign(root, groups, seed=0):
    """Write a campaign as .tif files with a dataset.yaml. groups: [(label, number of days, role or None, keyword arguments of draw)]."""
    root, base = Path(root), data.load_manifest(_standin_root())
    shutil.copytree(Path(base["_root"]) / "calibration", root / "calibration", dirs_exist_ok=True)
    manifest = dict(description="Stand-in campaign of Project 4, generated by campaign.write_campaign", cameras=base["cameras"], calibration=base["calibration"], flights=[])
    cams = {"in": Camera(response=1.5e5, dark=100.0), "out": Camera(response=1.45e5, dark=104.0)}
    t_exp, rng = base["calibration"][0]["exposure_s"], np.random.default_rng(seed + 1)
    session = float(campaign_errors(1, seed)["session"].squeeze())        # the scale error is already in the calibration files
    up = lambda a: np.kron(a.reshape(GRID), np.ones((PATCH, PATCH)))
    for g, (label, n_days, role, world) in enumerate(groups):
        tr = draw(1, n_days, seed + 100 * (g + 1), **world)
        for day in range(n_days):
            for k in range(FLIGHTS_PER_DAY):
                name = f"{label}{day:02d}_{'ab'[k]}"
                (root / name).mkdir(parents=True, exist_ok=True)

                def expose(kind, p, frames, stem):
                    for c, sgn in (("in", 0.5), ("out", -0.5)):
                        L = up(tr[kind][f"L_{c}"][0, day, k, p]) * (1 - sgn * session)
                        for i in range(frames):
                            tifffile.imwrite(root / name / f"{stem}_{c}_{i:02d}.tif", np.round(cams[c].expose(L, t_exp, rng)).astype(np.uint16))
                    return {c: f"{name}/{stem}_{c}_*.tif" for c in cams}

                ref, fld = expose("reference", 0, N_REF, "ref"), expose("field", 0, N_FIELD, "field")
                passes = [dict(minutes=float(tr["t_panel"][0, day, k, p, 0]), frames=expose("panel", p, N_PASS, f"panel{p}")) for p in range(PASSES)]
                np.save(root / name / "truth_fluorescence.npy", up(tr["F"][0, day, k, 0]))
                manifest["flights"].append(dict(name=name, day=f"{label}{day:02d}", exposure_s=t_exp, geometry=dict(sza_deg=float(tr["sza"][0, day, k, 0, 0]), sza_rate_deg_per_min=float(tr["rate"][0, day, k, 0, 0])),
                                                field_minutes=float(tr["t_field"][0, day, k, 0, 0]), frames=fld, reference=dict(reflectance=0.5, frames=ref), panel_passes=passes, **(dict(role=role) if role else {})))
    (root / "dataset.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    return root


_BASE: Path | None = None


def _standin_root():
    """The stand-in of uqcourse.data, also when UQCOURSE_DATA points to other data."""
    global _BASE
    if data.using_standin():
        return data.data_root()
    if _BASE is None:
        import tempfile

        from uqcourse.data.standin import write_standin
        _BASE = write_standin(tempfile.mkdtemp(prefix="project4_base_"))
    return _BASE
