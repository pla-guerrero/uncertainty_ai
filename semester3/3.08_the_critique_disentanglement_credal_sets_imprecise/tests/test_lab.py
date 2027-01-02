"""Checkpoints for Lab 3.8. They mark the numbers in results.json."""
from math import log, sqrt
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
NS = (100, 400, 2000)


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_credal_sets(res):
    a = res["a1"]
    assert a["K1"]["drought"] == pytest.approx([0.1, 0.4]) and a["K1"]["loss_no"] == pytest.approx([0.4, 1.6])
    assert a["K1"]["area"] == pytest.approx(0.02) and a["K2"]["area"] == pytest.approx(0, abs=1e-12) and a["K3"]["area"] == pytest.approx(0.005)
    assert max(a["K2"]["widths"]) == pytest.approx(0.7) and max(a["K3"]["widths"]) == pytest.approx(0.1)
    assert a["K3"]["entropy"][1] == pytest.approx(log(3), abs=1e-5), "the maximum is inside the set"
    assert a["K2"]["entropy"][0] == pytest.approx(0.639, abs=0.001) and a["K2"]["entropy"][1] == pytest.approx(0.949, abs=0.001)
    assert a["K1"]["entropy"] == pytest.approx([0.802, 0.998], abs=0.001)


def test_a2_bias(res):
    a = res["a2"]
    for K in (1, 2, 8):
        r, p = a[str(K)], 2 * K + 1
        miss = 0.18 if K == 1 else 0.0
        assert r["p"] == p
        assert r["aleatoric"] == pytest.approx(0.09 + 64 * miss / (64 - p), rel=0.02)
        assert r["aleatoric_ml"] == pytest.approx(0.09 * (1 - p / 64) + miss, rel=0.02)
        assert r["ep_replicates"] == pytest.approx(0.09 * p / 64, rel=0.06)
        assert r["ep_init"] == 0.0
        assert r["ep_posterior"] == pytest.approx(r["aleatoric"] * p / 64, rel=1e-6)
        assert r["mse"] == pytest.approx(miss + 0.09 * p / 64, rel=0.06)
    one = a["1"]
    assert one["ep_replicates"] < a["2"]["ep_replicates"] < a["8"]["ep_replicates"], "the poorest class reports the least"
    assert 2.7 < one["ep_pairs"] / one["ep_replicates"] < 3.9
    assert one["mse"] / one["ep_pairs"] == pytest.approx(13.2, abs=1.3)


def test_a2_repeats_and_likelihood(res):
    a = res["a2"]
    assert a["repeats"]["within"] == pytest.approx(0.09, abs=0.001)
    assert a["repeats"]["residual"] == pytest.approx(0.09 + 256 * 0.18 / 253, abs=0.003)
    rows, strip = a["population"]["rows"], a["population"]["strip"]
    assert rows["excess_se"] == pytest.approx(0.18, abs=1e-4) and rows["excess_nll"] == pytest.approx(0.18, abs=1e-4)
    assert strip["excess_nll"] > 1.1 * strip["excess_se"]
    assert (strip["max_se"], strip["max_nll"]) == pytest.approx((0.512, 0.656), abs=0.003)


def test_a3_belief_and_possibility(res):
    a = res["a3"]
    assert a["agree"]["drought"] == pytest.approx([0.6, 1.0]) and a["agree"]["disease"] == pytest.approx([0.0, 0.4])
    assert a["agree"]["healthy"] == pytest.approx([0.0, 0.12])
    assert a["zadeh"]["conflict"] == pytest.approx(0.9999) and a["zadeh"]["disease"] == pytest.approx([1, 1])
    z = a["zadeh discounted"]
    assert z["drought"] == pytest.approx([0.469, 0.521], abs=0.001) and z["healthy"] == pytest.approx(z["drought"])
    assert z["disease"] == pytest.approx([0.010, 0.063], abs=0.001)
    p = a["possibility"]
    assert p["valid"]["0.05"] == pytest.approx(0.05, abs=0.002) and p["valid"]["0.32"] == pytest.approx(0.32, abs=0.005)
    assert p["poss"] == pytest.approx(2 * p["prob"]) and p["poss"] == pytest.approx(0.0326, abs=0.0002)


def test_a4_budget(res):
    a = res["a4"]
    assert (a["h_gum"], a["b_max"], a["h_credal"], a["h_belief"]) == pytest.approx((0.458, 0.590, 0.711, 0.734), abs=0.001)
    assert (a["p_gum"], a["p_low"], a["p_up"]) == pytest.approx((0.984, 0.109, 1.0), abs=0.001)
    w = a["worlds"]
    for name, cov in (("a", 0.957), ("b", 0.60), ("c", 0.838), ("d", 0.0355)):
        assert w[name][0] == pytest.approx(cov, abs=0.006)
        assert w[name][1] > 0.948, "the credal interval covers wherever the bounds hold"
    assert w["d"][1] == pytest.approx(0.95, abs=0.002)
    for K, v in a["ratio"].items():
        assert v == pytest.approx(sqrt(3 * int(K)) / 1.96, rel=1e-3)


def test_a5_width_and_disagreement(res):
    a = res["a5"]
    for name in ("one", "four"):
        for d in ("0", "1", "2", "4", "8"):
            assert a[name][d]["rank"] > 0.92, "width and standard deviation order the inputs alike"
        assert a[name]["8"]["width"] < 0.1 * a[name]["0"]["width"], "the networks agree far from the data"
        assert a[name]["8"]["error"] > 0.4 and a[name]["4"]["error"] > 0.4
        assert a[name]["8"]["contains"] < 0.05
    assert a["one"]["0"]["contains"] == pytest.approx(0.447, abs=0.05) and a["one"]["4"]["contains"] == pytest.approx(0.096, abs=0.05)
    assert a["four"]["0"]["contains"] == pytest.approx(0.637, abs=0.05)
    m = a["members"]
    assert m["2"]["width"] < m["5"]["width"] < m["10"]["width"] < m["20"]["width"]
    assert m["2"]["contains"] <= m["5"]["contains"] <= m["10"]["contains"] <= m["20"]["contains"]
    assert m["2"]["width"] == pytest.approx(0.080, abs=0.01) and m["20"]["width"] == pytest.approx(0.220, abs=0.02)
    assert all(m[k]["sd"] == pytest.approx(0.057, abs=0.01) for k in m)


def test_b1_bias_reproduction(res):
    left, right = res["b1"]["x < 0.4"], res["b1"]["x > 0.6"]
    assert left["aleatoric"] / left["noise"] == pytest.approx(66, rel=0.35)
    assert right["aleatoric"] / right["noise"] == pytest.approx(0.88, abs=0.05)
    assert left["captured"] == pytest.approx(0.25, abs=0.08)
    assert left["ep_ensemble"] < 0.5 * left["ep_reference"] and right["ep_ensemble"] / right["ep_reference"] == pytest.approx(0.12, abs=0.05)
    assert left["ep_ensemble"] > 50 * right["ep_ensemble"], "the ensemble is not blind to the hard region"
    assert res["b1"]["bias_share_below_0.2"] > 0.9 and res["b1"]["points_below_0.06"] < 8
    assert res["b1"]["rank_ep_bias"] == pytest.approx(0.51, abs=0.12)


def test_b2_entanglement(res):
    b = res["b2"]
    for n in NS:
        clean, noisy = b[f"clean {n}"], b[f"noisy {n}"]
        assert clean["estimates"] > 0.955 and clean["ep_g"] > 0.95
        assert 3.5 < clean["sd_log_g"] < 5.2 and 0.9 < clean["sd_log_tau2"] < 1.35
        assert 0.70 < clean["truths"] < 0.92
        assert noisy["truths"] < 0.25
        assert noisy["mean_H"] == pytest.approx(0.833, abs=0.005)
        assert clean["mean_H"] == pytest.approx(0.109, abs=0.005)
    for n, v in zip(NS, (0.58, 0.25, 0.09)):
        assert b[f"noisy {n}"]["estimates"] == pytest.approx(v, abs=0.08)
    for n in (400, 2000):
        assert b[f"noisy {n}"]["sd_log_g"] < b[f"noisy {n}"]["sd_log_tau2"]
    assert b["noisy 400"]["ep_own"] == pytest.approx(0.14, abs=0.08)
