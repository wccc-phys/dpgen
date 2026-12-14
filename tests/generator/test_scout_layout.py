"""Where the screening works and what it leaves behind: its jobs and their
outputs under temp/scout/ (or the remote_root of the scout stage of
machine.json), its report and its candidates in
<iter>/01.model_devi/scout_select/, nothing else in the iteration; its
feature cache in the run root, for every iteration; its details in
scout.log, the summary in dpgen.log."""

import json
import logging
import os
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dpgen.generator.lib import scout_select as S
from scout.screening import data as D, features as F, metrics as M, select as SEL


pytest.importorskip("dpdispatcher")  # dpgen.generator.run needs it
from dpgen.generator import run as R  # noqa: E402


def _tiny_pool(root, monkeypatch):
    """Two exploration trajectories of sixty frames: the ten from step 500
    on are screened (the default skip)."""
    base = os.path.join(root, "iter.000000", "01.model_devi")
    for i, seed in enumerate((1, 5)):
        task = os.path.join(base, f"task.00{i}.000000")
        os.makedirs(task)
        rng = np.random.default_rng(seed)
        lines = []
        for f in range(60):
            lines += ["ITEM: TIMESTEP", str(f * 10), "ITEM: NUMBER OF ATOMS", "4",
                      "ITEM: BOX BOUNDS pp pp pp"] + ["0.0 6.0"] * 3
            lines.append("ITEM: ATOMS id type x y z")
            for a in range(4):
                lines.append(f"{a + 1} 1 " + " ".join(f"{v:.6f}" for v in rng.random(3) * 4 + 1))
        with open(os.path.join(task, "all.lammpstrj"), "w") as fp:
            fp.write("\n".join(lines) + "\n")
    train = os.path.join(root, "iter.000000", "00.train")
    os.makedirs(train)
    open(os.path.join(train, "graph.000.pth"), "w").close()
    monkeypatch.setattr(F, "compute_descriptors",
                        lambda system, model_path: np.asarray(system["coord"], dtype=float).copy())
    monkeypatch.delenv("SCOUT_CACHE_DIR", raising=False)


def _jdata(root, scout):
    return {"type_map": ["Fe"], "init_data_prefix": str(root), "init_data_sys": [],
            "model_devi_skip": 500, "fp_task_max": 10, "scout_select": scout}


def test_the_screening_jobs_take_the_scout_stage_of_the_machine():
    machine = {"scout": [{"command": "env-scout", "resources": {"cpu_per_node": 8}}]}
    assert R._scout_stage(machine)["command"] == "env-scout"
    # without a scout stage: the model_devi stage, as before the stage existed
    machine = {"model_devi": [{"command": "source a.sh && lmp"}]}
    assert R._scout_stage(machine)["command"] == "source a.sh && lmp"
    assert R._scout_stage({}) == {}
    assert R._scout_stage({"scout": [], "model_devi": []}) == {}


def test_run_mdata_arginfo_has_an_optional_scout_stage():
    from dpgen.generator.arginfo import run_mdata_arginfo

    stage = run_mdata_arginfo().sub_fields["scout"]
    assert stage.optional is True
    assert stage.default is None


def test_in_process_screening_leaves_only_report_and_candidates_under_01(tmp_path, monkeypatch):
    _tiny_pool(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    jdata = _jdata(tmp_path, {"method": "representative", "feature": "dp", "hull_coverage": 0.5})
    jdata["scout_select_submit"] = False
    tasks = R._make_fp_scout_configs(0, jdata, {})

    kept = os.path.join("iter.000000", "01.model_devi", "scout_select")
    assert sorted(os.listdir(kept)) == ["candidates.json", "report.json"]
    candidates = json.load(open(os.path.join(kept, "candidates.json")))
    assert 1 <= len(candidates) == len(tasks)
    report = json.load(open(os.path.join(kept, "report.json")))
    assert report["method"] == "representative" and report["n_candidates"] == len(candidates)
    # the iteration holds 00, 01 and 02, each with what dpgen always puts there
    assert sorted(os.listdir("iter.000000")) == ["00.train", "01.model_devi", "02.fp"]
    assert all(name.startswith("task.") for name in os.listdir("iter.000000/02.fp"))
    for root, _dirs, names in os.walk("iter.000000"):
        assert not any("scout_select_task" in name or name.startswith(".") for name in names)
    assert "scout_select_report.json" not in os.listdir(os.path.join("iter.000000", "01.model_devi"))
    # the fp tasks are numbered afresh, per system from 0
    counters = {}
    for task in tasks:
        _name, sys_idx, counter = os.path.basename(task).split(".")
        assert int(counter) == counters.get(sys_idx, 0)
        counters[sys_idx] = int(counter) + 1
    assert sorted(counters) == sorted({f"{c['sys_idx']:03d}" for c in candidates})
    # nothing in the run root but the feature cache, which is not swept
    # away with the jobs' directory (every iteration reads it)
    assert sorted(os.listdir(tmp_path)) == ["iter.000000", "soap_cache"]
    assert os.environ["SCOUT_CACHE_DIR"] == os.path.join(tmp_path, "soap_cache")


def test_submitted_screening_works_under_temp_and_keeps_its_outputs_there(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCOUT_CACHE_DIR", raising=False)
    monkeypatch.setenv("SCOUT_LOG", "")  # the tests keep the details in no file; here the default
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    seen = {}

    def fake_run(args, capture_output=None, text=None, cwd=None):
        seen.setdefault("calls", []).append(args[0])
        if args[0] == "sbatch":
            seen.update(script=args[1], cwd=cwd)
            work = os.path.dirname(args[1])
            with open(os.path.join(work, "candidates.json"), "w") as fp:
                json.dump([{"task": "t", "frame": 3, "sys_idx": 0}], fp)
            with open(os.path.join(work, "report.json"), "w") as fp:
                json.dump({"n_candidates": 1}, fp)
            return SimpleNamespace(stdout="Submitted batch job 4242\n", stderr="", returncode=0)
        if args[0] == "sacct":
            return SimpleNamespace(stdout="COMPLETED\n", stderr="", returncode=0)
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    jdata = {"scout_select": {"method": "kmeans", "feature": "dp"}, "scout_select_submit": True}
    stage = {"machine": {"remote_root": str(tmp_path / "elsewhere") + "/"},
             "resources": {"queue_name": "q", "cpu_per_node": 8, "gpu_per_node": 1,
                           "custom_flags": ["#SBATCH --job-name=my_scout"]},
             "command": ". /opt/env.sh && export OMP_NUM_THREADS=8"}
    candidates, report = R._scout_select_run(0, jdata, {"scout": [stage]})
    assert candidates == [{"task": "t", "frame": 3, "sys_idx": 0}]
    assert report == {"n_candidates": 1}
    assert seen["calls"] == ["sbatch", "sacct"] and seen["cwd"] == str(tmp_path)

    work = os.path.dirname(seen["script"])
    assert os.path.dirname(work) == str(tmp_path / "elsewhere")
    assert os.path.basename(work).startswith("iter.000000.")
    script = open(seen["script"]).read().splitlines()
    assert "#SBATCH --job-name=my_scout" in script
    assert not any("dpgen_scoutsel" in ln for ln in script)  # the stage names its jobs
    assert f"#SBATCH --output={work}/slurm-%j.out" in script  # outputs stay with the job
    assert "#SBATCH --partition=q" in script
    assert "#SBATCH --cpus-per-task=8" in script
    assert "#SBATCH --gres=gpu:1" in script
    assert ". /opt/env.sh && export OMP_NUM_THREADS=8" in script  # the command is the environment
    assert f"export SCOUT_CACHE_DIR={tmp_path}/soap_cache" in script  # the cache, whatever the jobs' directory
    assert f"export SCOUT_LOG={tmp_path}/scout.log" in script
    assert f"cd {tmp_path}" in script
    assert f"python3 {work}/scout_select_worker.py > {work}/worker_run.log 2>&1" in script
    assert f"os.chdir({str(tmp_path)!r})" in open(os.path.join(work, "scout_select_worker.py")).read()
    # the run root and the iterations hold nothing of the screening but its cache
    assert sorted(os.listdir(tmp_path)) == ["elsewhere", "soap_cache"]

    # without a remote_root the jobs work under <run root>/temp/scout/
    monkeypatch.delenv("SCOUT_CACHE_DIR", raising=False)  # set by the call above
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    stage["machine"] = {"context_type": "LocalContext"}
    R._scout_select_run(0, jdata, {"scout": [stage]})
    work = os.path.dirname(seen["script"])
    assert os.path.dirname(work) == str(tmp_path / "temp" / "scout")
    assert sorted(os.listdir(tmp_path)) == ["elsewhere", "soap_cache", "temp"]


def test_details_go_to_scout_log_and_dpgen_log_gets_the_summary(tmp_path, monkeypatch, caplog):
    _tiny_pool(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    scout_log = os.path.join(tmp_path, "scout.log")
    monkeypatch.setenv("SCOUT_LOG", scout_log)
    to_dpgen = []  # what the root logger receives: dpgen.log hangs on a child of it

    class Grab(logging.Handler):
        def emit(self, record):
            to_dpgen.append(record.getMessage())

    grab = Grab()
    root = logging.getLogger()
    root.addHandler(grab)
    try:
        # caplog is no judge of what reaches dpgen.log (it also captures
        # non-propagating loggers), but at_level switches logging on: pytest
        # disables it in this test suite unless a test asks for it
        with caplog.at_level(logging.INFO):
            S.scout_select_fp_candidates(
                0, _jdata(tmp_path, {"method": "representative", "feature": "dp"}), {})
    finally:
        root.removeHandler(grab)
    lines = open(scout_log).read().splitlines()
    assert any("pool of" in ln and "loaded in" in ln for ln in lines)
    assert any("frames" in ln and ("pass" in ln or "fail" in ln) for ln in lines)  # every trial
    assert any("screened ->" in ln and "candidates in" in ln for ln in lines)  # and the summary
    assert not [m for m in to_dpgen if "scout_select" in m]  # details stay in scout.log
