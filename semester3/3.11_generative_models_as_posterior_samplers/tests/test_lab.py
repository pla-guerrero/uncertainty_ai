"""Checkpoints for Lab 3.11. They mark the numbers in results.json."""
from math import exp, pi, sqrt
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
LAMS = (0.25, 1.0, 4.0, 16.0)


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_exact_guidance_returns_the_posterior(res):
    for lam in LAMS:
        r = res["a1"][str(lam)]
        assert r["exact"] == pytest.approx([lam / (1 + lam), (1 + lam) ** -0.5])
        for sampler in ("sde", "ode"):
            m, sd = r[f"{sampler} exact"]
            assert m == pytest.approx(r["exact"][0], abs=0.015) and sd == pytest.approx(r["exact"][1], rel=0.02)


def test_a1_dps_follows_the_closed_form(res):
    for lam in LAMS:
        r = res["a1"][str(lam)]
        m, sd = r["sde dps"]
        assert r["dps_law"] == pytest.approx([1 - exp(-lam), sqrt((1 - exp(-2 * lam)) / (2 * lam))])
        assert m == pytest.approx(r["dps_law"][0], abs=0.015) and sd == pytest.approx(r["dps_law"][1], rel=0.025)
        assert r["ode dps"][1] == pytest.approx(exp(-lam / 2), rel=0.03, abs=0.001)
        h = lam / 2
        assert r["sde half"] == pytest.approx([1 - exp(-h), sqrt((1 - exp(-2 * h)) / (2 * h))], abs=0.015)
    assert [res["a1"][str(l)]["cover_law"] for l in LAMS] == pytest.approx([0.948, 0.922, 0.842, 0.834], abs=0.001)
    assert res["a1"]["16.0"]["ode dps"][1] / res["a1"]["16.0"]["exact"][1] < 0.01


def test_a2_scores(res):
    a = res["a2"]
    for M, (ordinary, fair) in a["by_M"].items():
        assert fair == pytest.approx(1 / sqrt(pi), abs=0.006)
        assert ordinary == pytest.approx((1 + 1 / int(M)) / sqrt(pi), abs=0.007)
    assert a["spread"]["ordinary"] == pytest.approx(0.825, abs=0.051) and a["spread"]["fair"] == pytest.approx(1.0, abs=0.051)
    assert a["spread"]["theory"] == pytest.approx(0.825, abs=0.0005)
    e = a["energy"]
    assert e["shuffled"] / e["right"] == pytest.approx(1.025, abs=0.003) and e["se"] < 0.001
    assert e["crps_gap"] < 1e-12, "the marginal scores cannot see the dependence"
    assert e["outer"] == pytest.approx(0.03, abs=0.006)


def test_b1_three_routes_agree(res):
    assert set(res["b1"]) == {"healthy", "ambiguous", "dark target"}
    for r in res["b1"].values():
        assert r["rhat"] < 1.02
        for k in ("hmc", "net"):
            assert r[k][0] == pytest.approx(r["grid"][0], abs=0.05) and r[k][1] == pytest.approx(r["grid"][1], rel=0.06)
        assert r["low"][1] == pytest.approx(r["low"][0], abs=0.05) and r["low"][2] == pytest.approx(r["low"][0], abs=0.04)
        assert max(r["w1"]) < 0.06
        assert r["corr"][1] == pytest.approx(r["corr"][0], abs=0.05)
    a = res["b1"]["ambiguous"]
    assert a["grid"] == pytest.approx([1.294, 0.536], abs=0.001), "independent importance sampling gives 1.295, 0.536"
    assert a["hmc"][0] - a["grid"][0] == pytest.approx(0.027, abs=0.03)
    assert a["ess"] == pytest.approx(800, rel=0.5) and a["grid"][1] / sqrt(800) == pytest.approx(0.019, abs=0.0005)
    assert abs(a["hmc"][0] - a["grid"][0]) < 4 * a["grid"][1] / sqrt(a["ess"])


def test_b2_conditional_network_is_calibrated(res):
    b = res["b2"]
    for j in ("F", "delta", "q"):
        assert sum(b[j]["bins"]) == 1000 and b[j]["p"] > 0.001
        assert b[j]["coverage"] == pytest.approx(0.95, abs=0.022)
        assert b[j]["var_ratio"] == pytest.approx(1.0, abs=0.06)
    assert b["rmse_mean_F"] < 1.15 * b["mc_floor"]


def test_b3_guidance(res):
    t = res["b3"]["table"]
    dps, cov, grid = t["dps, exact prior"], t["cov, exact prior"], t["grid"]
    assert all(grid[j]["p"] > 0.001 and abs(grid[j]["coverage"] - 0.95) < 0.022 for j in ("F", "delta", "q"))
    assert dps["q"]["var_ratio"] == pytest.approx(0.51, abs=0.04) and dps["q"]["coverage"] == pytest.approx(0.84, abs=0.035)
    assert dps["q"]["p"] < 1e-15 and dps["q"]["bins"][0] > 160 and dps["q"]["bins"][-1] > 160, "U-shaped"
    assert dps["F"]["var_ratio"] == pytest.approx(0.87, abs=0.05) and dps["F"]["p"] > 0.01, "the marginal of F hides it"
    assert cov["q"]["var_ratio"] == pytest.approx(0.98, abs=0.05) and cov["F"]["var_ratio"] == pytest.approx(1.07, abs=0.06)
    assert all(cov[j]["p"] > 0.001 and abs(cov[j]["coverage"] - 0.95) < 0.022 for j in ("F", "delta", "q"))
    for mode in ("dps", "cov"):
        for exact, learned in res["b3"]["learned"][mode].values():
            assert learned == pytest.approx(exact, abs=0.035), "the learned prior is not the cause"


def test_b3_scores_and_changed_noise(res):
    s = res["b3"]["scores"]["dps, exact prior"]
    assert abs(s["crps_F"][1]) < 3 * s["crps_F"][2], "not separated by the CRPS of F"
    assert s["crps_q"][1] > 2 * s["crps_q"][2], "separated by the CRPS of q"
    assert s["crps_F"][1:] == pytest.approx([0.0001, 0.0023], abs=0.004)
    assert s["crps_q"][1:] == pytest.approx([0.0056, 0.0018], abs=0.004)
    d = res["b3"]["noise doubled"]
    assert d["conditional network"]["q"]["var_ratio"] == pytest.approx(0.30, abs=0.03)
    assert d["conditional network"]["q"]["coverage"] == pytest.approx(0.71, abs=0.04)
    assert all(abs(d["cov, exact prior"][j]["coverage"] - 0.95) < 0.022 and abs(d["cov, exact prior"][j]["var_ratio"] - 1) < 0.07 for j in ("F", "delta", "q"))


def test_b4_reproduction(res):
    b = res["b4"]
    q = [b[c]["dps"][2] for c in ("0.5", "1.0", "2.0", "4.0", "8.0")]
    assert q[0] < 0.56 and q[1] < 0.56 and q[1] < q[2] < q[3] < q[4], "the error shrinks as the noise grows"
    assert q[4] == pytest.approx(0.97, abs=0.04)
    for r in b.values():
        assert r["dps"][2] == pytest.approx(r["law"], abs=0.045), "the closed form predicts the ratio"
        assert r["cov"][2] == pytest.approx(1.0, abs=0.05)
    assert b["0.5"]["cov"][0] == pytest.approx(1.16, abs=0.06) and b["0.5"]["cov"][0] == max(r["cov"][0] for r in b.values())
    assert b["8.0"]["dps_cover_q"] == pytest.approx(0.95, abs=0.035) and max(b[c]["dps_cover_q"] for c in ("0.5", "1.0")) < 0.89
