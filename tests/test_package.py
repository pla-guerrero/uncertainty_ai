"""Unit tests of the shared package. Numbers quoted in the notes are asserted here."""
import numpy as np
import pytest

from uqcourse import data
from uqcourse.metrics import (clopper_pearson, coverage_consistent, crps_ensemble, crps_gaussian,
                              empirical_coverage, interval_score)
from uqcourse.propagate import covariance, lpu, monte_carlo, numerical_jacobian, shortest_interval
from uqcourse.simulator import Camera, Scene, Sensor, fld, fld_sensitivities


def corr(rho_L, rho_E):
    R = np.eye(4)
    R[0, 1] = R[1, 0] = rho_L
    R[2, 3] = R[3, 2] = rho_E
    return R


def test_fld_recovers_truth():
    s = Scene()
    assert fld(*s.inputs()) == pytest.approx(s.F, rel=1e-12)


def test_scene_numbers_quoted_in_notes():
    x = Scene().inputs()
    assert x == pytest.approx([62.6155, 154.2887, 480.0, 1200.0], abs=1e-4)


def test_sensitivities_match_finite_differences():
    x = Scene().inputs()
    assert fld_sensitivities(*x) == pytest.approx(numerical_jacobian(fld, x), rel=1e-6)
    assert fld_sensitivities(*x) == pytest.approx([1.66667, -0.66667, -0.21221, 0.084883], rel=1e-4)


@pytest.mark.parametrize("rho, expected", [(0.0, 1.0274), (1.0, 0.0075), (0.95, 0.2298)])
def test_week_1_1_headline_numbers(rho, expected):
    """0.5 % on every input: 68 % of F if independent, 0.5 % of F if fully correlated."""
    x = Scene().inputs()
    _, u_F, _ = lpu(fld, x, 0.005 * x, corr(rho, rho), jacobian=fld_sensitivities(*x))
    assert u_F == pytest.approx(expected, abs=5e-5)


def test_monte_carlo_agrees_with_lpu_for_linear_regime():
    x = Scene().inputs()
    _, u_F, _ = lpu(fld, x, 0.005 * x, corr(0.95, 0.95))
    s = monte_carlo(fld, x, 0.005 * x, corr(0.95, 0.95), n=400_000, rng=np.random.default_rng(0))
    assert s.std() == pytest.approx(u_F, rel=0.01)
    lo, hi = shortest_interval(s, 0.95)
    assert (hi - lo) / 2 == pytest.approx(1.96 * u_F, rel=0.02)


def test_covariance_rejects_bad_input():
    with pytest.raises(ValueError):
        covariance([1.0, 2.0], np.eye(3))


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.3085, abs=1e-4)
    lo, hi = clopper_pearson(950, 1000)
    assert lo < 0.95 < hi
    assert coverage_consistent(950, 1000, 0.95)
    assert not coverage_consistent(800, 1000, 0.95)


def test_scores():
    assert empirical_coverage([0, 0], [1, 1], [0.5, 2.0]) == 0.5
    assert interval_score([0.0], [1.0], [0.5]) == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    samples = rng.normal(0.0, 1.0, 20_000)
    assert crps_ensemble(samples, 0.3) == pytest.approx(float(crps_gaussian(0.0, 1.0, 0.3)), abs=0.01)


def test_camera_follows_photon_transfer_relation():
    cam = Camera()
    rng = np.random.default_rng(2)
    frames = cam.expose(60.0, 0.002, rng, shape=(200, 200))
    mean = frames.mean()
    assert frames.var() == pytest.approx(cam.gain * (mean - cam.dark) + cam.read_noise**2, rel=0.03)


def test_standin_round_trip(tmp_path):
    root = data.write_standin(tmp_path)
    manifest = data.load_manifest(root)
    levels = data.load_calibration(manifest)
    assert {lv.camera for lv in levels} == {"in", "out"}
    assert len(levels) == 6
    lv = levels[0]
    assert lv.frames.ndim == 3 and lv.dark is not None
    assert lv.meta["dtype"] == "uint16"
    # signal is linear in the reference radiance
    per_cam = [l for l in levels if l.camera == "in"]
    net = np.array([l.roi_means().mean() - l.dark_level() for l in per_cam])
    ref = np.array([l.radiance_ref for l in per_cam])
    ratio = net / ref
    assert ratio.std() / ratio.mean() < 0.01
    frames = data.load_flight_frames(manifest=manifest, limit=2)
    assert frames["in"].shape[0] == 2
    ortho = data.load_orthomosaic(manifest=manifest)
    assert set(ortho) == {"in", "out"}


def test_sensor_fixed_pattern_and_photon_transfer():
    sensor = Sensor(nonlinearity=0.0)
    rng = np.random.default_rng(3)
    a, b = sensor.expose(100.0, 0.002, rng, 2)
    d0, d1 = sensor.expose(0.0, 0.002, rng, 2)
    signal = (a + b).mean() / 2 - (d0 + d1).mean() / 2
    temporal = (a - b).var() / 2
    # temporal variance = K * signal + read^2 + 1/12 + dark shot noise
    assert temporal == pytest.approx(0.5 * signal + 16 + 1 / 12 + 0.5 * 0.4, rel=0.05)
    # one frame's spatial variance also contains the fixed pattern, so it is larger
    assert a.var() > 1.5 * temporal


def test_exposure_series_in_standin(tmp_path):
    root = data.write_standin(tmp_path)
    series = data.load_exposure_series(data.load_manifest(root))
    assert len(series) == 22 and {s["camera"] for s in series} == {"in", "out"}
    one = [s for s in series if s["camera"] == "in"]
    assert [s["exposure_s"] for s in one] == sorted(s["exposure_s"] for s in one)
    assert one[0]["frames"].shape[0] == 4 and one[0]["dark"].shape[0] == 4
    net = [s["frames"].mean() - s["dark"].mean() for s in one]
    assert all(b > a for a, b in zip(net, net[1:]))


def test_synthetic_band_is_calibrated_to_the_default_scene():
    from uqcourse import spectra
    wl = spectra.grid()
    E = spectra.irradiance(wl)
    assert spectra.band_depth(wl, E) == pytest.approx(0.40, abs=0.0005)
    assert spectra.band_mean(wl, E, spectra.gaussian_response(wl, spectra.OUT_CENTRE)) == pytest.approx(1200, rel=0.002)
    assert spectra.shifted_centre(760.7, 0.0) == 760.7 and spectra.shifted_centre(760.7, 2.0) < 760.7
    assert spectra.transmittance_path(wl, 0.0).min() == 1.0


def test_wide_field_flight_in_standin(tmp_path):
    root = data.write_standin(tmp_path)
    manifest = data.load_manifest(root)
    ref = data.load_reference_frames(manifest=manifest)
    assert ref["flight"] == "flight_fov" and ref["frames"]["in"].shape == (10, 64, 80)
    frames = data.load_flight_frames("flight_fov", manifest=manifest)
    assert frames["in"].shape == (6, 64, 80) and frames["out"].max() < 65535
    d_map = np.load(root / "flight_fov" / "truth_band_depth.npy")
    assert d_map[32, 40] == pytest.approx(0.40, abs=0.002) and d_map.min() < 0.38


def test_reference_series_in_standin(tmp_path):
    root = data.write_standin(tmp_path)
    series = data.load_reference_series(data.load_manifest(root))
    assert len(series) == 15 and series[0]["frames"]["in"].shape == (3, 16, 16)
    assert series[0]["sza_deg"] == 33.0 and series[-1]["height_m"] == 120.0
    assert max(e["frames"]["out"].max() for e in series) < 65535


def test_evaluation_module_is_the_week_2_8_file():
    """uqcourse/evaluation.py is a copy of the module written in Week 2.8; the two must stay identical."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert (root / "uqcourse" / "evaluation.py").read_text() == (root / "semester2" / "2.08_calibration_i" / "evaluation.py").read_text()
    from uqcourse import evaluation
    assert evaluation.ece([0.8, 0.8, 0.2, 0.2], [1, 1, 0, 0], n_bins=2) == pytest.approx(0.2)
