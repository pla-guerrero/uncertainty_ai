"""Checkpoints for Lab 3.5. They mark the numbers in results.json.

The seeds are fixed, but training is sensitive to the order of floating-point operations, so a different processor or torch
version can change the networks. Tolerances on quantities quoted in the text allow for that; the statements that carry the
week are tested as inequalities. Values quoted in the text come from the run in which it was written.
"""
from pathlib import Path

import numpy as np
import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
SETS = ("in", "mild", "strong")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_task(res):
    t = res["task"]
    assert t["n_par"] == 7 * 50 + 50 + 50 * 50 + 50 + 50 + 1
    assert 0.07 < t["train_rms"] < 0.1, "the networks fit slightly below the noise"
    assert t["mean_F"]["in"] > t["mean_F"]["mild"] > t["mean_F"]["strong"]


def test_a1_ambiguity(res):
    i = res["a1"]["identity"]
    assert i["e_bar"] == pytest.approx(i["e_mem"] - i["amb"], abs=1e-12), "average error minus ambiguity"


def test_a1_bias_variance(res):
    a = res["a1"]
    for s in SETS:
        q = a[s]
        assert q["b2"] + q["v_data"] + q["v_init"] == pytest.approx(q["err1"] ** 2, rel=0.02)
        assert q["b2"] + q["v_data"] + q["v_init"] / 8 == pytest.approx(q["errM"] ** 2, rel=0.02)
        assert q["share"] > 0.6, "most of the error is common to all members"
        assert 1.5 < q["errM"] / np.sqrt(q["v_init"]) < 3, "the spread is about half the error of the mean"
    assert [a[s]["share"] for s in SETS] == pytest.approx([0.82, 0.75, 0.80], abs=0.06)
    assert (a["in"]["b2"], a["in"]["v_data"], a["in"]["v_init"]) == pytest.approx((0.00060, 0.00289, 0.00076), abs=0.0003)
    assert a["strong"]["b2"] > max(a["strong"]["v_data"], a["strong"]["v_init"]), "bias leads under the strong shift"
    assert a["in"]["errM"] / np.sqrt(a["in"]["v_init"]) == pytest.approx(2.2, abs=0.3)
    assert a["strong"]["err1"] / a["in"]["err1"] == pytest.approx(5.8, abs=0.8)


def test_a2_pool(res):
    a = res["a2"]
    assert a["member_slope"] == pytest.approx([1, 1], abs=0.02) and a["slope"] == pytest.approx(2, abs=0.03)
    assert a["slope_pred"] == pytest.approx(a["slope"], abs=0.03)
    assert a["ece_member"] < 0.006 and a["ece_pool"] > 0.15
    assert a["ls_pool"] < a["ls_member"] - 0.04, "miscalibrated and still the better forecast"
    assert a["freq_at_075"] == pytest.approx(0.98, abs=0.01) and a["var_member"] == pytest.approx(0.0541, abs=5e-4)


def test_a3_sgd(res):
    a = {k: np.array(v) for k, v in res["a3"].items()}
    assert a["iid"] == pytest.approx(a["theory"], rel=0.25), "the formula holds for independent minibatches"
    assert a["iid"][:5] == pytest.approx(a["theory"][:5], rel=0.15)
    assert a["posterior"][-1] / a["posterior"][0] == pytest.approx(280, rel=0.3)
    assert a["iid"].max() / a["iid"].min() < 1.7, "a round cloud"
    assert a["shuffled"][0] < 0.4 * a["iid"][0] and np.all(a["shuffled"][3:] < a["iid"][3:] / 100)
    assert a["iid"][0] / a["shuffled"][0] == pytest.approx(5.3, abs=1.5)


def test_a4_swag(res):
    a = res["a4"]
    assert a["err"] < 0.03 and a["corr_swag"] == pytest.approx(a["corr_cloud"] / 1.95, abs=0.015)
    small, chosen = a["spread"]["0.01"], a["spread"][str(a["lr_swag"])]
    assert a["lr_swag"] in (0.1, 0.2) and "0.4" not in a["spread"]
    assert a["spread"]["0.2"]["in"] / small["in"] == pytest.approx(9, abs=2)
    assert 1.1 < chosen["strong"] / chosen["in"] < 1.7, "the spread hardly responds to the shift"


def test_a5_last_layer(res):
    a = res["a5"]
    assert all(a[s]["violations"] == 0 for s in SETS), "Result 6(b) is a theorem"
    assert a["gamma"] == pytest.approx(39.7, abs=1.5) and a["gamma_ev"] == pytest.approx(21.6, abs=2)
    assert a["a_ev"][1] == pytest.approx(29, abs=6)
    assert [a[s]["ll"] for s in SETS] == pytest.approx([0.065, 0.139, 0.357], rel=0.1)
    assert [a[s]["ll_ev"] for s in SETS] == pytest.approx([0.042, 0.072, 0.148], rel=0.15)
    assert a["in"]["full"] / a["in"]["err"] == pytest.approx(2.6, abs=0.3) and a["strong"]["full"] / a["strong"]["err"] == pytest.approx(3.8, abs=0.7)
    assert list(a["far"].values()) == pytest.approx([0.35, 0.62, 0.76, 0.81, 0.81], abs=0.05)
    assert a["far"]["1000"] < np.sqrt(51), "bounded by sqrt((H + 1) / a)"


def row(res, key, s):
    return res["b1"][key][s]


def test_b1_in_distribution(res):
    p = res["b1_pairs"]
    d, se = p["ens - one, 60"]["in"]
    assert d > 3 * se and d == pytest.approx(0.137, abs=0.05), "under-trained members lose to one network at the same cost"
    d, se = p["ens - one, 300"]["in"]
    assert abs(d) < 3 * se + 0.02, "no resolvable gain at cost 300"
    for k in ("SWAG - one, 300", "last - one, 300"):
        assert p[k]["in"][0] == pytest.approx(-0.04, abs=0.025) and p[k]["in"][0] < -2 * p[k]["in"][1]
    assert p["ens 1500 - 300"]["in"][0] == pytest.approx(-0.046, abs=0.03)
    assert row(res, "300|full GLM", "in")["ls"] > row(res, "300|one network", "in")["ls"], "far too wide"
    assert row(res, "60|ensemble 5 x 12", "in")["rmse"] == pytest.approx(0.095, abs=0.01)
    assert row(res, "60|ensemble 5 x 12", "in")["spread"] == pytest.approx(0.039, abs=0.006)
    assert row(res, "300|SWAG 200 + 100", "in")["spread"] == pytest.approx(row(res, "300|SWAG 200 + 100", "in")["rmse"], rel=0.4)
    assert row(res, "1500|ensemble 5 x 300", "in")["cov"] == pytest.approx(0.928, abs=0.012)


QUOTED = {  # notes, section 11: score in, score strong, error, spread, coverage
    "300|one network": (-0.698, 8.23, 0.426, 0.0, 0.32), "300|ensemble 5 x 60": (-0.704, 2.01, 0.363, 0.124, 0.44),
    "300|SWAG 200 + 100": (-0.744, 4.31, 0.411, 0.085, 0.36), "300|last-layer Laplace": (-0.737, 0.59, 0.426, 0.357, 0.89),
    "300|last-layer, evidence a": (-0.729, 1.99, 0.426, 0.148, 0.54), "1500|ensemble 5 x 300": (-0.750, 1.05, 0.342, 0.172, 0.66),
    "1500|5 x last-layer Laplace": (-0.758, 0.35, 0.342, 0.399, 1.00)}


@pytest.mark.parametrize("key", QUOTED)
def test_b1_table_of_the_notes(res, key):
    q_in, q, quoted = row(res, key, "in"), row(res, key, "strong"), QUOTED[key]
    assert q_in["ls"] == pytest.approx(quoted[0], abs=0.03)
    assert q["ls"] == pytest.approx(quoted[1], abs=max(0.3, 2.5 * q["ls_se"]))
    assert (q["rmse"], q["spread"]) == pytest.approx(quoted[2:4], abs=0.06) and q["cov"] == pytest.approx(quoted[4], abs=0.1)


def test_b1_strong_shift(res):
    at300 = {k: row(res, k, "strong") for k in res["b1"] if k.startswith("300|")}
    assert min(at300, key=lambda k: at300[k]["ls"]) == "300|last-layer Laplace"
    assert at300["300|ensemble 5 x 60"]["rmse"] < at300["300|one network"]["rmse"], "the ensemble improves the mean"
    assert at300["300|last-layer, evidence a"]["ls"] > at300["300|last-layer Laplace"]["ls"] + 0.5, "the prior sets the width"
    assert min(res["b1"], key=lambda k: row(res, k, "strong")["ls"]) == "1500|5 x last-layer Laplace"
    p = res["b1_pairs"]
    assert p["ens - last, 300"]["strong"][0] > 2 * p["ens - last, 300"]["strong"][1]
    d, se = p["ens 1500 - 300"]["strong"]
    assert d == pytest.approx(-0.97, abs=0.7) and d < -se
    assert abs(p["ens 1500 - 300"]["mild"][0]) < 3 * p["ens 1500 - 300"]["mild"][1]
    assert p["ens - one, 60"]["mild"][0] < 0 and p["ens - one, 60"]["strong"][0] < 0


def test_b2_recalibration(res):
    b = res["b2"]
    for m in ("one network", "ensemble 5 x 60"):
        assert b[m]["factor"] == pytest.approx(1.17, abs=0.05) and b[m]["in"][1] == pytest.approx(0.95, abs=0.015)
        assert b[m]["in"][0] == pytest.approx(0.91, abs=0.015) and b[m]["strong"][1] < 0.75, "the factor does not transfer"
    assert b["one network"]["strong"] == pytest.approx([0.32, 0.37], abs=0.08)
    assert b["ensemble 5 x 60"]["strong"] == pytest.approx([0.44, 0.56], abs=0.1)
    assert b["SWAG 200 + 100"]["factor"] == pytest.approx(1.0, abs=0.07) and b["SWAG 200 + 100"]["strong"][1] < 0.6


def test_b3_library(res):
    assert res["b3"]["diff_swa"] < 1e-10 and res["b3"]["diff_ll"] < 1e-6


def test_r_texture(res):
    t = res["r"]["texture"]
    local = max(g["nd"] for g in t["best_local"].values())
    assert t["independent"]["nd"] > 1.5 * local, "the claim of Fort et al. on this task"
    assert t["independent"]["nd"] == pytest.approx(1.16, abs=0.15) and local == pytest.approx(0.48, abs=0.15)
    assert (t["independent"]["acc"], t["independent"]["pooled"]) == pytest.approx((0.846, 0.906), abs=0.02)
    assert (t["best_local"]["swag"]["acc"], t["best_local"]["swag"]["pooled"]) == pytest.approx((0.845, 0.852), abs=0.02)
    assert t["barrier"] > 20 * t["ends"] and t["barrier"] == pytest.approx(1.48, abs=0.5) and t["ends"] == pytest.approx(0.014, abs=0.004)
    assert t["barrier_aligned"] == pytest.approx(0.5 * t["barrier"], rel=0.4)
    assert t["left"]["0.3"]["rise"] > 0.05 and t["left"]["0.05"]["rise"] < 0.005, "the largest step leaves the basin"
    assert t["snapshots"]["0.3"]["pooled"] > t["independent"]["pooled"] and t["snapshots"]["0.3"]["acc"] > t["base"]
    assert t["snapshots"]["0.3"]["pooled"] == pytest.approx(0.921, abs=0.02)


def test_r_spectrum(res):
    t = res["r"]["spectrum"]
    assert t["independent"]["nd"] == pytest.approx(0.19, abs=0.05)
    assert max(g["nd"] for g in t["best_local"].values()) > t["independent"]["nd"], "no excess diversity on this task"
    assert abs(t["independent"]["pooled"] - t["independent"]["acc"]) < 0.01
    assert (t["ends"], t["barrier"]) == pytest.approx((0.22, 1.27), rel=0.35) and t["barrier_aligned"] < 0.5 * t["barrier"]


def test_r_symmetry(res):
    for name, c in (("texture", 0.37), ("spectrum", 0.58)):
        t = res["r"][name]
        assert t["align_error"] < 1e-10, "matching units does not change the function"
        assert abs(t["cos_independent"]) < 0.05 and t["cos_aligned"] == pytest.approx(c, abs=0.12)
