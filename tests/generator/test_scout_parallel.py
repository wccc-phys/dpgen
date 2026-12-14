"""in_parallel: the per-trajectory work of a screening (loading the frames,
the admissibility of the frames) in worker processes inside a job and one
by one elsewhere; the same results either way."""

import multiprocessing
import os

import numpy as np
import pytest

pytest.importorskip("dpdispatcher")  # dpgen.generator.run needs it in this test tree
from dpgen.generator.lib import scout_select as S
from scout.screening import data as D, features as F, metrics as M, select as SEL
  # noqa: E402


def _pid_times(value):
    return (os.getpid(), value * 2)


def test_one_by_one_outside_a_job(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SCOUT_PARALLEL", raising=False)
    out = S.in_parallel(_pid_times, [(i,) for i in range(20)], n_jobs=4)
    assert out == [(os.getpid(), 2 * i) for i in range(20)]


def test_in_worker_processes_inside_a_job(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    # How many worker processes the pool is given. Which of them takes which job
    # is a matter of timing: the jobs go out in chunks, and the first worker to
    # be up can take them all when they take microseconds.
    context = multiprocessing.get_context("fork")
    sizes = []
    start = context.Pool

    def pool(processes, *args, **kwargs):
        sizes.append(processes)
        return start(processes, *args, **kwargs)

    monkeypatch.setattr(context, "Pool", pool)
    out = S.in_parallel(_pid_times, [(i,) for i in range(200)])
    assert [value for _, value in out] == [2 * i for i in range(200)]  # in the order of the jobs
    workers = {pid for pid, _ in out}
    assert sizes == [4] and os.getpid() not in workers and len(workers) <= 4  # the CPUs there are, not the caller


def test_a_single_job_runs_in_the_caller(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    assert S.in_parallel(_pid_times, [(3,)]) == [(os.getpid(), 6)]
    assert S.in_parallel(_pid_times, []) == []


def _pool(root, monkeypatch):
    """Three trajectories of twelve frames; features: the coordinates. The
    third has two atoms almost on top of each other in every frame."""
    base = os.path.join(root, "iter.000000", "01.model_devi")
    for t, close in enumerate((False, False, True)):
        task = os.path.join(base, "task.%03d.000000" % t)
        os.makedirs(task)
        rng = np.random.default_rng(t + 1)
        lines = []
        for f in range(12):
            xyz = rng.random((4, 3)) * 4 + 1
            if close:
                xyz[1] = xyz[0] + 0.2
            lines += ["ITEM: TIMESTEP", str(f * 10), "ITEM: NUMBER OF ATOMS", "4",
                      "ITEM: BOX BOUNDS pp pp pp", "0.0 6.0", "0.0 6.0", "0.0 6.0",
                      "ITEM: ATOMS id type x y z fx fy fz"]
            for a in range(4):
                lines.append(f"{a + 1} 1 " + " ".join(f"{v:.6f}" for v in xyz[a]) + " 0.1 0.1 0.1")
        with open(os.path.join(task, "all.lammpstrj"), "w") as fp:
            fp.write("\n".join(lines) + "\n")
    train = os.path.join(root, "iter.000000", "00.train")
    os.makedirs(train)
    open(os.path.join(train, "graph.000.pth"), "w").close()
    monkeypatch.setattr(F, "compute_descriptors",
                        lambda system, model_path: np.asarray(system["coord"], dtype=float).copy())
    monkeypatch.chdir(root)
    monkeypatch.delenv("SCOUT_CACHE_DIR", raising=False)
    return {"type_map": ["Fe"], "init_data_prefix": str(root), "init_data_sys": [],
            "model_devi_skip": 0, "fp_task_max": 10,
            "scout_select": {"method": "kmeans", "feature": "dp", "n_clusters": 4,
                             "max_force": 100.0, "min_distance": 1.0}}


def test_the_screening_gives_the_same_result_in_and_out_of_worker_processes(tmp_path, monkeypatch):
    jdata = _pool(tmp_path, monkeypatch)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SCOUT_PARALLEL", raising=False)
    seq = S.scout_select_fp_candidates(0, jdata, {})
    monkeypatch.setenv("SCOUT_PARALLEL", "1")  # what a screening job has
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    par = S.scout_select_fp_candidates(0, jdata, {})
    assert par == seq
    # the frames with the two close atoms never entered the pool
    report = seq[1]
    group = report["groups"]["natoms=4"]
    assert group["n_frames"] == 36 and group["n_inadmissible"] >= 12
    assert report["anomalies"]["inadmissible_frames"]["iter.000000/01.model_devi/task.002.000000"] == 12
    assert report["n_candidates"] == 4
    assert all(c["task"].endswith("task.002.000000") is False for c in seq[0])
