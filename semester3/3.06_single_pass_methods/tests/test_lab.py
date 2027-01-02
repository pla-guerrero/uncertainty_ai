"""Checkpoints for Lab 3.6. They mark the numbers in results.json.

Closed forms and the gradient flow are checked tightly. Everything that comes from trained networks has bands:
seeds are fixed, but optimiser trajectories can differ between machines and library versions. Times are not
checked beyond their order of magnitude.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
METHODS = ("evidential", "sngp", "ensemble")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def med(a):
    return float(np.median(a))


def test_a1_first_checkpoint(res):
    a = res["a1"]
    assert (a["scale2"], a["nu"], a["aleatoric"], a["epistemic"], a["total"]) == pytest.approx((2, 6, 2, 1, 3))
    assert a["err_t"] < 1e-8 and a["err_nll"] < 1e-8
    assert (a["mc_aleatoric"], a["mc_epistemic"], a["mc_total"]) == pytest.approx((2, 1, 3), rel=0.02)


def test_a2_blind_direction(res):
    a = res["a2"]
    assert a["fibre_spread"] < 1e-9
    shares = [r[4] for r in a["fibre"]]
    assert max(shares) > 0.98 and min(shares) < 0.011
    assert a["prof_single_range"] < 1e-5 and 7000 < a["prof_pair_range"] < 13_000
    assert a["ups_pair"] == pytest.approx(2.0, abs=0.25) and a["corr_pair"] == pytest.approx(1 / 3, abs=0.04)


def test_a3_flow(res):
    a = res["a3"]
    assert a["grad_err"] < 1e-7
    for u0, u, pred, share, drift, var in a["init"]:
        assert u == pytest.approx(pred, rel=1e-4) and drift < 5e-7
    assert [r[3] for r in a["init"]] == pytest.approx([0.88, 0.72, 0.42], abs=0.01)
    v = [r[5] for r in a["init"]]
    assert max(v) / min(v) - 1 < 0.02, "the three starts give nearly the same predictive variance"
    n = np.array(a["n_scan"])
    assert n[:, 1].min() > 0.55 and n[:, 1].max() < 0.85 and n[:, 2].min() > 0.75 and n[:, 2].max() < 1.05
    assert n[:, 3] == pytest.approx([0.102, 0.0092, 0.00103, 0.0001], rel=0.03), "the posterior variance falls as 1/N"
    for lam, a_fit, a_th in (("0.003", 4.46, 4.64), ("0.03", 1.82, 1.88)):
        p = a["lam_paths"][lam]
        assert (np.diff(p["upsilon"]) < 0).all() and p["share"][-1] > 0.96
        assert p["ratio_over_t"][-1] == pytest.approx(1, abs=0.2)
        assert p["alpha"][-1] == pytest.approx(a_fit, abs=0.03) and p["alpha_star"] == pytest.approx(a_th, abs=0.03)


def test_a4_familiar_inputs(res):
    t, o = res["a4"]["table"], res["a4"]["oracle"]
    assert o["id"] == pytest.approx(-0.26, abs=0.006) and 0.9 < res["a4"]["raw_rmse"] < 1.05
    for m, nll, ep, rmse in (("evidential", -0.19, 0.153, 0.049), ("sngp", -0.23, 0.032, 0.045), ("ensemble", -0.22, 0.018, 0.045)):
        r = t[m]["id"]
        assert med(r["nll"]) == pytest.approx(nll, abs=0.04) and med(r["nll"]) > o["id"]
        assert med(r["sd_ep"]) == pytest.approx(ep, rel=0.2) and med(r["rmse"]) == pytest.approx(rmse, abs=0.008)
        assert 0.90 < med(r["cover"]) < 0.98
    assert med(t["evidential"]["id"]["sd_ep"]) > 2 * med(t["evidential"]["id"]["rmse"])


def test_a4_outside(res):
    t = res["a4"]["table"]
    ev = t["evidential"]["bright"]
    assert med(ev["auroc_ep"]) > 0.95 and min(ev["auroc_ep"]) < 0.5, "most evidential networks flag it, at least one does not"
    assert max(ev["sd_ep"]) > 10 * min(ev["sd_ep"]) and min(ev["cover"]) < 0.4 and max(ev["cover"]) > 0.95
    assert 0.6 < min(ev["rmse"]) and max(ev["rmse"]) < 1.5
    for m in ("sngp", "ensemble"):
        assert min(t[m]["bright"]["auroc_ep"]) > 0.99
    s, e = t["sngp"]["bright"], t["ensemble"]["bright"]
    assert med(s["sd_ep"]) == pytest.approx(0.82, abs=0.1) and 0.5 < med(s["rmse"]) < 1.0
    assert med(e["sd_ep"]) == pytest.approx(0.48, abs=0.15) and med(e["rmse"]) == pytest.approx(1.0, abs=0.2)
    assert med(ev["sd_ep"]) == pytest.approx(1.38, abs=0.7) and med(ev["rmse"]) == pytest.approx(1.01, abs=0.15)
    assert all(0.6 < a / b < 1.7 for a, b in zip(s["sd_ep"], s["rmse"])), "SNGP: epistemic sd of the size of the error in every replicate"
    gap = {m: med(t[m]["gap"]["auroc_ep"]) for m in METHODS}
    assert gap["ensemble"] > gap["sngp"] > gap["evidential"] - 0.02 and gap["evidential"] < 0.56
    for m, c in (("evidential", 0.08), ("sngp", 0.15), ("ensemble", 0.07)):
        r = t[m]["shift"]
        assert med(r["cover"]) == pytest.approx(c, abs=0.03) and max(r["cover"]) < 0.16
        assert med(r["rmse"]) == pytest.approx(0.75, abs=0.05) and med(r["auroc_tot"]) < 0.6
        assert np.hypot(med(r["sd_al"]), med(r["sd_ep"])) == pytest.approx(0.2, abs=0.04)


def test_a4_distance_and_cost(res):
    d, c = res["dist"], res["cost"]
    assert d["lower"] <= d["sn"][0] and d["sn"][2] <= d["upper"] and d["max_norm"] < np.sqrt(0.9) * 1.001
    assert d["sn"][0] == pytest.approx(0.58, abs=0.1) and d["max_norm_plain"] > 2
    assert min(d["plain_auroc"]["bright"]) > 0.99, "no evidence for the normalisation on this task"
    assert [c[m]["params"] for m in METHODS] == [6372, 6785, 31_530] and c["sngp"]["covariance_entries"] == 262_144
    assert c["sngp"]["predict_ms"] > c["ensemble"]["predict_ms"] > c["evidential"]["predict_ms"]


def test_a5_data_size(res):
    s, sc = res["a5"]["slope"], res["a5"]["scan"]
    for m in ("sngp", "ensemble", "gp"):
        assert s[m] == pytest.approx(-0.45, abs=0.07)
    assert s["evidential"] == pytest.approx(0.48, abs=0.2)
    ev = [sc[n]["evidential"]["sd_ep"] for n in ("100", "1000", "3000")]
    assert ev == pytest.approx([0.03, 0.153, 0.153], abs=0.015) and ev[2] / ev[1] == pytest.approx(1, abs=0.1)
    assert sc["3000"]["evidential"]["rmse"] == pytest.approx(0.03, abs=0.006)
    assert all(0.5 < sc[n]["share"] < 0.7 for n in sc)
    assert sc["3000"]["evidential"]["nll"] == pytest.approx(-0.24, abs=0.02)


def test_a6_sweep(res):
    a = res["a6"]
    tot = [r["sd_tot"] for r in a.values()]
    assert min(tot) > 0.18 and max(tot) < 0.225
    shares = {k: r["share"] for k, r in a.items()}
    assert [shares[k] for k in ("lam=0.0", "lam=0.001", "lam=0.01", "lam=0.1")] == pytest.approx([0.32, 0.39, 0.65, 0.95], abs=0.05)
    assert shares["lam=0.001, start -2"] == pytest.approx(0.50, abs=0.05) and shares["lam=0.001, start +2"] == pytest.approx(0.32, abs=0.05)
    ep = [r["sd_ep"] for r in a.values()]
    assert max(ep) / min(ep) == pytest.approx(2, abs=0.25)
    assert max(r["nll"] for r in a.values()) - min(r["nll"] for r in a.values()) < 0.04
    for k, fit, th in (("lam=0.01", 5.1, 5.5), ("lam=0.1", 2.2, 2.3)):
        assert a[k]["alpha"] == pytest.approx(fit, abs=0.3) and a[k]["alpha_star"] == pytest.approx(th, abs=0.1)
    path = [q[1] for q in a["lam=0.1"]["path"]]
    assert (np.diff(path) > 0).all() and path[0] == pytest.approx(0.89, abs=0.02) and path[-1] == pytest.approx(0.95, abs=0.02)
    for k in a:
        if k != "lam=0.0":
            assert a[k]["path"][-1][1] > a[k]["path"][0][1]
    assert min(min(r["auroc_bright"]) for r in a.values()) < 0.7


def test_b_library(res):
    b = res["lib"]
    assert b["sn_before"] > 1.5 and max(abs(e) for e in b["sn_err"]) < 1e-3
    err = [b["exact"]["bright"] - b["rff"][D]["bright"] for D in ("128", "512", "2048")]
    assert err[0] > err[1] > err[2] > -0.01 and err[2] < 0.03
    assert b["exact"]["bright"] == pytest.approx(0.94, abs=0.03) and b["rff"]["128"]["bright"] == pytest.approx(0.79, abs=0.05)
    assert b["bound_ok"] == 1.0 and 0 < b["bound_useful"] < 0.5 and b["bound_worst_useful"] == 0.0


def test_c_reproduction(res):
    c = res["cubic"]
    assert c["0.001"]["grows"] == 0, "with the weak regulariser the epistemic output falls outside the data"
    m = c["0.01"]
    assert min(m["ratio_left"]) > 1 and max(m["ratio_right"]) < 1 and m["grows"] == 4, "grows on one side only"
    # single trainings scatter between processors, so the range is wide and the median is tested
    assert 3.5 < med(m["sd"]["left"]) < 7 and max(m["sd"]["left"]) < 15 and 25 < med(m["rmse"]["left"]) < 40
    assert med(m["alpha_in"]) == pytest.approx(1.9, abs=0.2) and m["alpha_star"] == pytest.approx(1.87, abs=0.05)
    assert 12 < 3 * np.sqrt(2 / np.pi) / res["a6"]["lam=0.1"]["mean_abs_res"] < 18, "residuals about fifteen times larger than in A6"
    b = c["0.1"]
    assert max(b["alpha_in"]) - 1 < 0.01 and min(b["sd"]["in"]) > 100
    assert 2.1 < min(b["scale_in"]) and max(b["scale_in"]) < 2.6
