"""Checkpoints for Lab 4.3. They mark the numbers in results.json.

Identities are tested tightly. Results that depend on the trained networks are tested as statements,
with room for differences between machines; the values quoted in the prose are those of the reference run.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

STRICT = os.environ.get("UQCOURSE_STRICT") == "1"  # winners and digits of the reference run; they change with the processor

WEEK = Path(__file__).resolve().parents[1]
MODELS = ("cnn", "vit")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a0_models(res):
    for m in MODELS:
        assert res["a0"][m]["accuracy"] > 0.95


def test_a1_fld(res):
    a = res["a1"]
    assert a["fld_zero"] == pytest.approx([104.36, -102.86, 0], abs=0.01)
    assert a["fld_ref"] == pytest.approx([1.5, 0, 0], abs=0.01)
    assert a["fld_F"] == pytest.approx(1.5, abs=0.001)


def test_a1_baselines(res):
    a = res["a1"]
    for m in MODELS:
        for b in ("zero", "mean", "blur"):
            assert a[f"{m}_{b}"]["completeness"] < 0.01, "completeness holds for every baseline"
        assert a[f"{m}_zero"]["base_class"][2] > 0.95, "the all-zero tile belongs to the dark class"
        assert a[f"{m}_zero"]["dark"] < 0.16 and a[f"{m}_mean"]["dark"] > 0.7, "a zero baseline hides a dark object"
        assert a["agreement"][f"{m}_zero_mean"] < 0.4 < a["agreement"][f"{m}_mean_blur"]
    assert a["cnn_zero"]["dark"] == pytest.approx(0.02, abs=0.02) and a["cnn_mean"]["dark"] == pytest.approx(0.87, abs=0.07)


def test_a2_same_attribution_opposite_behaviour(res):
    a = res["a2"]
    for base in ("zero", "sample"):
        up, down = a[f"{base}_1"], a[f"{base}_-1"]
        for r in (up, down):
            assert r["ig"] == pytest.approx(0.2, abs=1e-3) and r["shap"] == pytest.approx(0.2, abs=1e-9)
        assert up["query"] == pytest.approx(0.2) and down["query"] == pytest.approx(-0.2)
    assert (a["zero_1"]["tail"], a["zero_-1"]["tail"]) == pytest.approx((0.2, 0.6))


def test_a2_repainted_map(res):
    p = res["a2"]["paint"]
    assert p["min_pixel"] > 0.05, "otherwise the box reaches the baseline and the construction fails"
    assert p["corr_to_target"] > 0.999 and abs(p["corr_to_original"]) < 0.3
    assert p["max_change_inside"] < 1e-5 < p["spread_inside"]


def test_a3_metrics(res):
    a = res["a3"]
    loc, meth = a["metrics"].index("localisation"), a["methods"]
    for m in MODELS:
        s = np.array(a[m]["scores"])
        assert s.shape == (7, 7) and ((np.abs(s) >= 0) & (np.abs(s) <= 1)).all()
        assert s[0, loc] == pytest.approx(64 / 576, abs=0.02), "a random map hits the patch in proportion to its area"
        assert np.diag(np.array(a[m]["tau"])) == pytest.approx(1)
        assert a[m]["tau_mean"] < 0.7 and a[m]["tau_min"] < 0, "the metrics disagree, some pairs in opposite order"
        if STRICT:
            assert a[m]["winners"][:3] == ["IG zero", "IG mean", "IG blur"], "deletion favours the method that shares its fill"
        for k in (1, 2):
            assert a[m]["ranks"][meth.index("IG zero")][k] >= 5
    own = sum(w == o for m in MODELS for w, o in zip(a[m]["winners"][:3], ["IG zero", "IG mean", "IG blur"]))
    assert own >= 2, "six deletion contests between seven methods: by chance fewer than one is won by the map with the same fill"
    assert a["cnn"]["tau_mean"] == pytest.approx(0.37, abs=0.1 if STRICT else 0.25) and a["vit"]["tau_mean"] == pytest.approx(0.29, abs=0.1 if STRICT else 0.25)


def test_a3_zero_fill(res):
    a = res["a3"]
    c = a["random_step1"]["cnn"]
    assert c["zero"]["stripes"] == pytest.approx(0.02, abs=0.05 if STRICT else 0.25) and c["mean"]["stripes"] == pytest.approx(0.87, abs=0.1 if STRICT else 0.3)
    for m in MODELS:
        assert a["random_step1"][m]["zero"]["dark_end"] > 0.95 and a["random_step1"][m]["mean"]["dark_end"] < 0.05
    s = np.array(a["cnn"]["scores"])
    limit = 0.02 if STRICT else 0.06
    assert np.ptp(s[:, 0]) < limit and np.ptp(s[:, 3]) < limit, "under the zero fill the CNN's scores are nearly the same"
    assert np.ptp(s[:, 1]) > 0.1
    assert not STRICT or a["cnn"]["winners"][3] == "random"


def test_a3_quantus(res):
    if not res["a3"]["quantus"]:
        pytest.skip("quantus not installed")
    q = res["a3"]["quantus_check"]
    assert q["zero_diff"] < 1e-5, "the from-scratch curve and the library agree"
    assert q["black_vs_min"] < 1e-5 < 0.1 < q["black_vs_zero"], "'black' is the minimum of the tile, not zero"
    assert q["black_vs_zero"] > 0.8 and q["median_min"] > 0.1


def test_a4_ranking(res):
    a = res["a4"]
    for m in MODELS:
        for k in range(7):
            assert a[m]["pairs_holm"][k] <= a[m]["pairs_raw"][k] <= 21
        assert np.mean(a[m]["10"]["p_win"]) < np.mean(a[m]["120"]["p_win"]), "more tiles, more stable winner"
        lo, hi = a[m]["tau_mean_ci"]
        assert lo < hi < 0.7, "more tiles do not remove the disagreement between metrics"
    assert a["cnn"]["pairs_holm"][0] <= (3 if STRICT else 12), "zero fill, CNN: the metric separates few methods"
    assert not STRICT or a["cnn"]["120"]["p_win"][2] == pytest.approx(0.64, abs=0.15)


def test_a4_seeds(res):
    s = res["a4"]["seeds"]
    assert s["tile_se"] == pytest.approx(0.015, abs=0.004 if STRICT else 0.012)
    assert s["n_changed"] >= 1, "another seed, another winner"
    if STRICT:
        assert s["seed_sd"] == pytest.approx(0.029, abs=0.01) and s["seed_sd"] > 1.3 * s["tile_se"]
        assert s["n_changed"] >= 3 and s["n_confident"] == 2 and s["n_confident_changed"] == 2
        p = res["a4"]["cnn"]["120"]["p_win"]
        assert p[1] > 0.99 and p[6] > 0.99


def test_a5_randomisation(res):
    a = res["a5"]
    g, u, ig = a["abs"]["gradient"], a["abs"]["guided"], a["abs"]["IG zero"]
    assert (g[0], u[0]) == pytest.approx((0.70, 0.96), abs=0.1) and u[0] > g[0] + 0.1
    assert (g[1], u[1]) == pytest.approx((0.5, 0.5), abs=0.12), "absolute values: no difference after the last convolution"
    assert max(g[3], u[3]) < 0.35 and ig[3] == pytest.approx(0.43, abs=0.15) and ig[3] > g[3]
    assert a["signed"]["guided"][1] == pytest.approx(0.81, abs=0.1) and abs(a["signed"]["gradient"][1]) < 0.35
    assert a["signed_sd"]["gradient"][1] == pytest.approx(0.28, abs=0.2)
    assert u[0] > u[1] > u[2]


def test_a6_fooling(res):
    a = res["a6"]
    assert a["fidelity"] > 0.95 and a["real_kept"] > 0.93
    assert a["efficiency"] < 1e-9, "efficiency holds exactly for the fooled model"
    assert a["n_blocks"] == 8 and a["flagged_blocks"] == pytest.approx(0.03, abs=0.03) and a["flagged_rest"] == pytest.approx(0.80, abs=0.05)
    assert a["honest"]["sun_first"] == 1.0
    assert a["fooled"]["sun_first"] == pytest.approx(0.12, abs=0.08) and a["fooled"]["jitter_first"] == pytest.approx(0.84, abs=0.08)


def test_a6_theorem_and_defence(res):
    a = res["a6"]
    assert a["ideal_spread"] < 1e-9, "ideal detector: every feature gets the same extra credit"
    ideal = a["fooled, ideal detector"]["mean_abs"]
    assert ideal[:5] == pytest.approx([ideal[0]] * 5) and a["fooled, ideal detector"]["sun_first"] == 0.0
    h, f = np.array(a["honest, real points"]["mean_abs"]), np.array(a["fooled, real points"]["mean_abs"])
    assert np.abs(h - f).max() < 0.03, "on real points the disguise is useless"
    assert a["fooled, real points"]["time_first"] > 0.97 and a["fooled, real points"]["jitter_first"] < 0.03
    assert f[3] / f[4] == pytest.approx(0.82, abs=0.1), "the price: shade is credited although the model does not read it"
