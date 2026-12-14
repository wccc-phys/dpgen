"""When the screening selects more candidates than go to the fp stage
(fp_task_max): budget_select picks fp_task_max of them, by grid cell, hull
and the distributions, and the screening applies it before the candidates
leave the merge job."""

import os

import numpy as np
import pytest

from dpgen.generator.lib import scout_select as S


def _pool(n=9000, seed=0):
    """Frames in two dense clouds and a sparse ring of outliers (they are the
    hull); features are the two coordinates; physical quantities and
    (temperature, pressure) conditions with them."""
    rng = np.random.default_rng(seed)
    cloud = np.vstack([rng.normal([-3.0, 0.0], [0.8, 0.6], size=(n // 2, 2)),
                       rng.normal([3.0, 0.0], [0.8, 0.6], size=(n - n // 2 - 60, 2))])
    angle = np.linspace(0, 2 * np.pi, 60, endpoint=False) + rng.normal(scale=0.01, size=60)
    ring = np.column_stack([8.0 * np.cos(angle), 4.0 * np.sin(angle)])
    feats = np.vstack([cloud, ring])
    ref = S._fit_reference(feats, "scout")
    physical = {"energy": feats[:, 0] * 0.1 + rng.normal(scale=0.05, size=len(feats)),
                "force_norm": np.abs(feats[:, 1]) + rng.random(len(feats)),
                "temp": 300.0 + 2000.0 * rng.random(len(feats)),
                "press": 1e4 * rng.random(len(feats))}
    cond = np.arange(len(feats)) % 25  # 25 (T, P) conditions, mixed over the pool
    return feats, ref, physical, cond


def _metrics(sel, feats, ref, physical, cond):
    return S.evaluate_metrics(np.asarray(sel), ref, feats, physical["energy"],
                              physical["force_norm"], None, cond=cond)


def test_budget_selection_keeps_the_coverage_and_the_distributions():
    feats, ref, physical, cond = _pool()
    n = len(feats)
    cand = np.arange(n)  # every frame a candidate
    full = _metrics(cand, feats, ref, physical, cond)
    keep = S.budget_select(ref, feats, cand, physical, 2000, cond=cond)  # positions in cand
    assert len(keep) == 2000 == len(set(keep.tolist())) and keep.min() >= 0 and keep.max() < n
    got = _metrics(cand[keep], feats, ref, physical, cond)
    # the grid: every occupied cell of the pool still has a frame
    assert got["grid_coverage"] == full["grid_coverage"] == 1.0
    # the (T, P) conditions: every one keeps a frame
    assert got["pt_coverage"] == full["pt_coverage"] == 1.0
    # the hull: the subset spans what the candidates span; the ring is kept whole
    assert got["hull_coverage"] == pytest.approx(full["hull_coverage"])
    assert (cand[keep] >= n - 60).sum() == 60
    # the distributions: as close to the pool as a fifth of the frames taken
    # at random can be
    assert got["energy_wasserstein"] < 0.02, got["energy_wasserstein"]
    assert got["kde_js"] < 0.05
    # the hull frames are rare in the pool and whole in the subset: 3% of it
    # against 0.7% of the pool, which is what lifts the force tail (without
    # them 0.014; the frame nearest to a cluster centre gave 0.15)
    assert got["force_wasserstein"] < 0.08, got["force_wasserstein"]


def test_budget_selection_without_rare_hull_frames_matches_the_distributions():
    feats, ref, physical, cond = _pool()
    n = len(feats)
    cand = np.arange(n - 60)  # the two clouds: no ring of outliers
    full = _metrics(cand, feats, ref, physical, cond)
    keep = cand[S.budget_select(ref, feats, cand, physical, 2000, cond=cond)]
    got = _metrics(keep, feats, ref, physical, cond)
    assert got["grid_coverage"] == full["grid_coverage"]  # what the candidates cover (0.61: no ring)
    assert got["pt_coverage"] == 1.0
    assert got["hull_coverage"] == pytest.approx(full["hull_coverage"])
    for key in ("energy_wasserstein", "force_wasserstein"):
        assert got[key] < 0.02, (key, got[key])
    assert got["kde_js"] < 0.05


def test_budget_selection_is_deterministic_and_leaves_the_candidates_when_they_fit():
    feats, ref, physical, cond = _pool(n=2000)
    cand = np.arange(100, 1900)
    assert np.array_equal(S.budget_select(ref, feats, cand, physical, 5000, cond=cond), cand)
    assert np.array_equal(S.budget_select(ref, feats, cand, physical, 1800, cond=cond), cand)
    a = S.budget_select(ref, feats, cand, physical, 300, cond=cond)
    b = S.budget_select(ref, feats, cand, physical, 300, cond=cond)
    assert np.array_equal(a, b) and len(set(a.tolist())) == 300


def test_budget_selection_with_more_hull_vertices_than_room():
    feats, ref, physical, cond = _pool()
    ring = np.arange(len(feats) - 60, len(feats))  # all of them on the hull
    keep = S.budget_select(ref, feats, ring, physical, 30, cond=cond)
    assert len(keep) == 30 == len(set(keep.tolist()))
    # one frame per cell, as many cells as there is room for
    cache = S._scout_pool_grid(ref)
    cells = S._cell_ids(cache, ref["pcs"][ring][:, :2])
    assert len(set(cells[keep].tolist())) == 30 < len(set(cells.tolist()))


def _line_pool(root, monkeypatch):
    """One trajectory of sixty frames along a line; features: the coordinates;
    every physical quantity constant, so only the number of frames matters."""
    task = os.path.join(root, "iter.000000", "01.model_devi", "task.000.000000")
    os.makedirs(task)
    rng = np.random.default_rng(3)
    lines = []
    for f in range(60):
        x = f / 59.0
        lines += ["ITEM: TIMESTEP", str(f * 10), "ITEM: NUMBER OF ATOMS", "4",
                  "ITEM: BOX BOUNDS pp pp pp"] + ["0.0 6.0"] * 3
        lines.append("ITEM: ATOMS id type x y z fx fy fz v_th_pe v_th_temp v_th_press")
        for a in range(4):
            lines.append(f"{a + 1} 1 {x:.6f} {rng.random() * 4 + 1:.6f} {rng.random() * 4 + 1:.6f} "
                         f"0.1 0.1 0.1 -40.000000 300.000000 1000.000000")
    with open(os.path.join(task, "all.lammpstrj"), "w") as fp:
        fp.write("\n".join(lines) + "\n")
    train = os.path.join(root, "iter.000000", "00.train")
    os.makedirs(train)
    open(os.path.join(train, "graph.000.pth"), "w").close()
    monkeypatch.setattr(S, "compute_descriptors",
                        lambda system, model_path: np.asarray(system["coord"], dtype=float).copy())


def _screen(root, fp_task_max):
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(root), "init_data_sys": [],
             "model_devi_skip": 0, "fp_task_max": fp_task_max,
             "scout_select": {"method": "representative", "feature": "dp", "hull_coverage": 0.0,
                              "grid_coverage": 0.0, "kde_js": 1.0, "min_select": 12}}
    return S.scout_select_fp_candidates(0, jdata, {})


def test_the_screening_selects_again_when_the_search_exceeds_fp_task_max(tmp_path, monkeypatch,
                                                                        caplog):
    import logging

    _line_pool(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.INFO, logger="dpgen.generator.scout_summary"):
        candidates, report = _screen(tmp_path, fp_task_max=4)
    assert len(candidates) == 4  # the search took 12 (min_select), the budget is 4
    assert report["n_candidates"] == 4 and report["n_truncated_from"] == 12
    group = report["groups"]["natoms=4"]
    assert group["models"][0]["selected"] == 12  # what the search selected is kept in the report
    assert group["n_selected"] == 4 and group["fraction"] == pytest.approx(4 / 60)
    assert group["budget"]["from"] == 12 and group["budget"]["to"] == 4
    assert set(group["budget"]["metrics"]) >= {"hull_coverage", "grid_coverage", "kde_js"}
    # the frames are spread along the line: one per occupied grid cell comes first
    xs = sorted(c["frame"] for c in candidates)
    assert len(set(c["task"] for c in candidates)) == 1 and len(set(xs)) == 4
    lines = [r.getMessage() for r in caplog.records if "fp_task_max" in r.getMessage()]
    assert lines and "more than fp_task_max" in lines[0] and "≥" in lines[0]


def test_the_line_of_the_selection_within_the_candidates_shows_the_side_of_every_bound(
        tmp_path, monkeypatch, caplog):
    """2026-11-26: a grid coverage of 0.4996 against 0.5 was shown as "0.5 ≥ 0.5"."""
    import logging

    _line_pool(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    near_the_bound = {"hull_coverage": 0.9882, "grid_coverage": 0.49996, "kde_js": 0.053}
    monkeypatch.setattr(S, "evaluate_metrics", lambda *_a, **_k: dict(near_the_bound))
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "model_devi_skip": 0, "fp_task_max": 4,
             "scout_select": {"method": "representative", "feature": "dp", "hull_coverage": 0.85,
                              "grid_coverage": 0.5, "kde_js": 0.3, "min_select": 12}}
    with caplog.at_level(logging.INFO, logger="dpgen.generator.scout_summary"):
        candidates, report = S.scout_select_fp_candidates(0, jdata, {})
    # no share of the pool passes: every frame stays a candidate, 4 of them go to the fp stage
    assert len(candidates) == 4 and report["n_truncated_from"] == 60
    assert report["groups"]["natoms=4"]["budget"]["metrics"]["grid_coverage"] == 0.5  # the report rounds to 4 digits
    line = [r.getMessage() for r in caplog.records if "fp_task_max" in r.getMessage()][0]
    assert "'hull_coverage': 0.9882 ≥ 0.85, 'grid_coverage': 0.49996 ≥ 0.5, 'kde_js': 0.053 ≤ 0.3" in line


def test_the_screening_is_unchanged_when_the_search_fits_in_fp_task_max(tmp_path, monkeypatch):
    _line_pool(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    candidates, report = _screen(tmp_path, fp_task_max=12)
    assert len(candidates) == 12 and "n_truncated_from" not in report
    assert "budget" not in report["groups"]["natoms=4"]
    assert [c["frame"] for c in candidates] == sorted(c["frame"] for c in candidates)
