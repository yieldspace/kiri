"""Verify Global Rate-Distortion Lagrangian Allocator beats uniform pruning."""

from kiri.allocator import SiteOptionCurve, allocate_budget


def test_allocator_beats_uniform_strictly():
    # Site A: hollow (0.01 distortion even at 25% params)
    # Site B: bottleneck (0.80 distortion at 25%, drops steeply to 0.02 at 100%)
    ks = [25, 50, 75, 100]
    curves = [
        SiteOptionCurve("hollow_1", ks, ks, [0.010, 0.005, 0.002, 0.0]),
        SiteOptionCurve("hollow_2", ks, ks, [0.012, 0.006, 0.002, 0.0]),
        SiteOptionCurve("bottleneck_1", ks, ks, [0.800, 0.350, 0.120, 0.0]),
        SiteOptionCurve("bottleneck_2", ks, ks, [0.750, 0.300, 0.100, 0.0]),
    ]
    # Budget = 200 (same as uniform 50 each)
    res = allocate_budget(curves, budget_params=200)
    assert res.total_params <= 200

    uniform_dist = 0.005 + 0.006 + 0.350 + 0.300
    assert res.predicted_total_distortion < uniform_dist * 0.4, (
        f"Allocator ({res.predicted_total_distortion}) should crush uniform ({uniform_dist})"
    )
    assert res.choices["bottleneck_1"] > res.choices["hollow_1"]
    assert res.choices["bottleneck_2"] > res.choices["hollow_2"]


def test_allocator_respects_budget_extremes():
    curves = [
        SiteOptionCurve("a", [10, 20, 30], [10, 20, 30], [0.5, 0.2, 0.0]),
        SiteOptionCurve("b", [10, 20, 30], [10, 20, 30], [0.6, 0.1, 0.0]),
    ]
    assert allocate_budget(curves, 0).total_params == 20
    assert allocate_budget(curves, 100).total_params == 60
    r = allocate_budget(curves, 40)
    assert r.total_params <= 40
