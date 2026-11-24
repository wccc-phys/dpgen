"""representative_strata: the trials of the threshold search pick their
frames stratified by the physical quantities; and when the screening
selects more candidates than fp_task_max, the fp tasks are not its first
candidates in pool order."""

import json
import os

import numpy as np
import pytest

from dpgen.generator.lib import scout_select as S

pytest.importorskip("dpdispatcher")  # dpgen.generator.run needs it
from dpgen.generator import run as R  # noqa: E402

T_COLD, T_HOT = 300.0, 3000.0


def _line_pool(root, monkeypatch):
    """One trajectory of sixty frames along a line: forty-five near x = 0, at
    300 K, fifteen near x = 1, at 3000 K (the dump carries the thermo
    quantities per frame). Features: the coordinates."""
    task = os.path.join(root, "iter.000000", "01.model_devi", "task.000.000000")
    os.makedirs(task)
    rng = np.random.default_rng(3)
    lines = []
    for f in range(60):
        hot = f % 4 == 3  # every fourth frame is hot: fifteen of sixty
        x = 1.0 if hot else 0.0
        temp = T_HOT if hot else T_COLD
        lines += ["ITEM: TIMESTEP", str(f * 10), "ITEM: NUMBER OF ATOMS", "4",
                  "ITEM: BOX BOUNDS pp pp pp"] + ["0.0 6.0"] * 3
        lines.append("ITEM: ATOMS id type x y z fx fy fz v_th_pe v_th_temp v_th_press")
        for a in range(4):
            lines.append(f"{a + 1} 1 {x + rng.normal(scale=0.01):.6f} "
                         f"{rng.random() * 4 + 1:.6f} {rng.random() * 4 + 1:.6f} "
                         f"0.1 0.1 0.1 {-40.0 + temp / 1000:.6f} {temp:.6f} 1000.000000")
    with open(os.path.join(task, "all.lammpstrj"), "w") as fp:
        fp.write("\n".join(lines) + "\n")
    train = os.path.join(root, "iter.000000", "00.train")
    os.makedirs(train)
    open(os.path.join(train, "graph.000.pth"), "w").close()
    monkeypatch.setattr(S, "compute_descriptors",
                        lambda system, model_path: np.asarray(system["coord"], dtype=float).copy())


def _jdata(root, scout):
    return {"type_map": ["Fe"], "init_data_prefix": str(root), "init_data_sys": [],
            "model_devi_skip": 0, "fp_task_max": 10,
            "scout_select": dict({"method": "representative", "feature": "dp",
                                  "hull_coverage": 0.5}, **scout)}


def _spy(monkeypatch):
    calls = []
    real = S.kmeans_representatives

    def spy(*args, **kwargs):
        calls.append(kwargs.get("physical"))
        return real(*args, **kwargs)

    monkeypatch.setattr(S, "kmeans_representatives", spy)
    return calls


def test_with_representative_strata_a_small_selection_meets_the_temperature_bound(
        tmp_path, monkeypatch):
    _line_pool(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    calls = _spy(monkeypatch)
    jdata = _jdata(tmp_path, {"representative_strata": True, "temperature_wasserstein": 0.05})
    candidates, report = S.scout_select_fp_candidates(0, jdata, {})
    assert calls and all("temp" in c for c in calls)  # every trial was stratified
    group = report["groups"]["natoms=4"]
    assert group["n_physical"] == 4
    trials = group["models"][0]["trajectory"]
    # the pool is three quarters cold: so is every trial that passed, and the
    # search stops at the smallest selection there can be (four frames, one hot)
    passing = [t for t in trials if t["passed"]]
    assert passing and all(t["metrics"]["temperature_wasserstein"] <= 0.05 for t in passing)
    assert any(not t["passed"] for t in trials)
    assert len(candidates) == 4
    system = S.load_modd_frames(candidates[0]["task"], ["Fe"])
    hot = [system["frame_temp"][c["frame"]] > 1000 for c in candidates]  # by frame number
    assert abs(np.mean(hot) - 0.25) <= 0.05


def test_without_representative_strata_the_trials_are_plain_kmeans(tmp_path, monkeypatch):
    _line_pool(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    calls = _spy(monkeypatch)
    jdata = _jdata(tmp_path, {"temperature_wasserstein": 0.5})
    S.scout_select_fp_candidates(0, jdata, {})
    assert calls == []  # the search as it was
    assert S.method_spec({})["representative_strata"] is False


def test_more_candidates_than_fp_task_max_are_spread_over_the_trajectories(
        tmp_path, monkeypatch):
    """Nine candidates in pool order (the frames of one trajectory, in time
    order) and four tasks: not the first four frames, every other one."""
    task = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    os.makedirs(task)
    rng = np.random.default_rng(1)
    lines = []
    for f in range(9):
        lines += ["ITEM: TIMESTEP", str(f * 10), "ITEM: NUMBER OF ATOMS", "4",
                  "ITEM: BOX BOUNDS pp pp pp"] + ["0.0 6.0"] * 3
        lines.append("ITEM: ATOMS id type x y z")
        for a in range(4):
            lines.append(f"{a + 1} 1 " + " ".join(f"{v:.6f}" for v in rng.random(3) * 4 + 1))
    with open(os.path.join(task, "all.lammpstrj"), "w") as fp:
        fp.write("\n".join(lines) + "\n")
    candidates = [{"task": "iter.000000/01.model_devi/task.000.000000", "frame": f, "sys_idx": 0}
                  for f in range(9)]
    monkeypatch.setattr(R, "_scout_select_run", lambda *a: (json.loads(json.dumps(candidates)),
                                                           {"n_candidates": 9}))
    monkeypatch.chdir(tmp_path)
    tasks = R._make_fp_scout_configs(0, {"fp_task_max": 4, "type_map": ["Fe"]}, {})
    assert [os.path.basename(t) for t in tasks] == [f"task.000.00000{i}" for i in range(4)]
    kept = json.load(open(os.path.join(tmp_path, "iter.000000", "01.model_devi", "scout_select",
                                       "candidates.json")))
    assert [c["frame"] for c in kept] == [0, 3, 5, 8]
    assert json.load(open(os.path.join(tmp_path, "iter.000000", "01.model_devi", "scout_select",
                                      "report.json")))["n_truncated_from"] == 9


def test_candidates_within_fp_task_max_are_all_kept(tmp_path, monkeypatch):
    candidates = [{"task": "t", "frame": i, "sys_idx": 0} for i in range(3)]
    assert R._cap_candidates(candidates, 10, {}) is candidates
    assert R._cap_candidates(candidates, 3, {}) is candidates
