"""Checkpoints for Lab 5.5. They mark the numbers in results.json."""
import os
from pathlib import Path

import pytest

from uqcourse.labs import load_results

WEEK = Path(__file__).resolve().parents[1]
strict = pytest.mark.skipif(os.environ.get("UQCOURSE_STRICT") != "1", reason="author check: digits quoted from the reference run")


@pytest.fixture(scope="module")
def res():
    return load_results(WEEK)


def test_a1_alpha_vectors(res):
    a = res["a1"]
    assert (a["b_s"], a["p_s"], a["b_h"], a["p_h"]) == pytest.approx((4 / 7, 0.35, 1 / 13, 0.65))
    assert a["v25"] == pytest.approx([-7.5, -4, -4, -3.79, -3.79, -3.7564, -3.7564], abs=1e-4)
    assert a["n_kept"] == [2, 3, 5, 7, 11, 14, 17], "prune to the vectors that are best somewhere on [0, 1]"
    assert sorted(map(tuple, a["gamma1"])) == [pytest.approx(x) for x in [(-10, 0), (-3, -7), (0, -30)]]
    assert a["tree_err"] < 1e-9


def test_a2_qmdp(res):
    a = res["a2"]
    assert a["gross_025"] == pytest.approx(4.5) and a["gross_005"] == pytest.approx(0, abs=1e-9)
    assert a["bound"] == pytest.approx([-7.5, -0.5, -0.5, -0.5, -0.5])
    assert a["ret"] == pytest.approx([-7.5, -8, -8.5, -9, -9.5])


def test_a3_descend(res):
    a = res["a3"]
    assert a["v_now"] == pytest.approx(-21.0, abs=1e-6)
    assert (a["v_opt"], a["q_hold"], a["q_down"]) == pytest.approx((-7.77, -8.68, -7.77), abs=0.02)
    assert a["v_qmdp"] == pytest.approx(-21.38, abs=0.03) and a["v_qmdp"] < a["v_now"] < a["v_opt"]
    assert a["price_max"] == pytest.approx(9.7, abs=0.06)
    assert (a["evsi_hold"], a["evsi_down"]) == pytest.approx((1.72, 5.83), abs=0.02)
    want = {"40": [("leave", 0), ("down", 0.063), ("treat", 0.774)], "10": [("leave", 0), ("hold", 0.016), ("treat", 0.942)],
            "20": [("leave", 0), ("hold", 0.033), ("down", 0.063), ("hold", 0.819), ("treat", 0.876)]}
    for h, rows in want.items():
        assert [x[0] for x in a["bounds"][h]] == [x[0] for x in rows]
        assert [x[1] for x in a["bounds"][h]] == pytest.approx([x[1] for x in rows], abs=0.005)


def test_a4_root_values(res):
    r = res["a4"]["root"]
    one = r["one state per node, max"]["20000"]
    assert one["hold"] == pytest.approx(-1, abs=0.1) and one["down"] == pytest.approx(-3, abs=0.15), "one state per node: the QMDP values"
    w = r["weighted, max"]["20000"]
    assert w["down"] > w["hold"], "descending is the better first action"
    assert w["hold"] == pytest.approx(-8.68, abs=1.2) and w["down"] == pytest.approx(-7.77, abs=1.6)
    assert r["weighted, mean"]["20000"]["down"] < w["down"] - 5, "the mean backup still carries the cost of exploration"
    h = [r["one state per node, mean"][n]["hold"] for n in ("300", "3000", "20000")]
    assert h[0] < h[1] < h[2] and h[2] > -6


def test_a4_episodes(res):
    f = res["a4"]["fly"]
    assert f["optimal"]["mean"] == pytest.approx(res["a3"]["v_opt"], abs=2.5)
    for k in ("QMDP", "one state per node 1000"):
        assert f[k]["diff"] + 2 * f[k]["hw"] < 0 and f[k]["looks"] > 10 and f[k]["level"] < 0.5
    assert -6 < f["search 1000"]["diff"] <= 0.5 and f["search 1000"]["diff"] > f["QMDP"]["diff"] + 7
    assert f["search 1000"]["calls"] >= 1000 and 100 <= f["search 100"]["calls"] < f["search 1000"]["calls"]


def test_a5_light_dark(res):
    a = res["a5"]
    assert a["QMDP"]["missed"] == pytest.approx(25, abs=14) and a["QMDP"]["reach"] < 6
    assert a["script"]["missed"] <= 8 and a["script"]["reach"] >= 9 and a["script"]["moves"] < 9
    assert a["search 400"]["missed"] <= 8 and a["search 400"]["reach"] >= 9
    assert a["search 400"]["diff"] - a["search 400"]["hw"] > 0, "the search should beat QMDP"
    assert a["search 30"]["mean"] < a["search 400"]["mean"]


def test_a6_shared_error(res):
    a = res["a6"]
    assert a["no_shared"] == pytest.approx(a["stated"], abs=0.9), "without the shared error the planner states the truth"
    assert a["got"] + a["hw_flight"] < a["stated"]
    assert 1.4 < a["hw_flight"] / a["hw_plot"] < 2.5, "the flight is the independent unit"


def test_b1_lp(res):
    b = res["b1"]
    assert b["same"] and b["raw3"] == [3, 30, 1003] and b["kept3"] == [3, 10, 40]
    assert (b["v3_0"], b["v3_n"]) == pytest.approx((-12.0, -6.4), abs=1e-6)


@strict
def test_quoted_digits(res):
    """Digits quoted in notes.md, the solutions and the solved lab's prose."""
    f, l, s = res["a4"]["fly"], res["a5"], res["a6"]
    r = res["a4"]["root"]
    assert (f["search 1000"]["diff"], f["search 1000"]["hw"]) == pytest.approx((-2.8, 1.0), abs=0.05)
    assert (f["one state per node 1000"]["diff"], f["one state per node 1000"]["hw"]) == pytest.approx((-15.2, 3.4), abs=0.05)
    assert (f["QMDP"]["diff"], f["QMDP"]["hw"], res["a4"]["hw_unpaired_qmdp"]) == pytest.approx((-15.35, 3.3, 3.4), abs=0.05)
    assert abs(f["QMDP"]["diff"]) > 4 * f["QMDP"]["hw"] and f["one state per node 1000"]["looks"] == pytest.approx(11.6, abs=0.05)
    assert res["a4"]["d_1000_100"] == pytest.approx(2.57, abs=0.01) and 0 < res["a4"]["d_1000_100"] - res["a4"]["hw_1000_100"] < 0.5
    assert [l[k]["missed"] for k in ("QMDP", "search 400", "script")] == [25, 1, 2]
    d = l["search 400 - script"]
    assert (d["diff"], d["hw"]) == pytest.approx((-4.9, 3.4), abs=0.05)
    assert (l["search 400"]["moves"], l["script"]["moves"]) == pytest.approx((13, 7), abs=0.15)
    assert l["search 30"]["diff"] + l["search 30"]["hw"] < 0, "30 simulations: worse than QMDP"
    o = l["search 400 - one state per node 400"]
    assert abs(o["diff"]) < o["hw"]
    assert (s["got"], s["hw_plot"], s["hw_flight"]) == pytest.approx((-12.2, 0.80, 1.54), abs=0.03)
    for a, q in (("hold", "q_hold"), ("down", "q_down")):
        assert abs(r["weighted, max"]["20000"][a] - res["a3"][q]) < 1
