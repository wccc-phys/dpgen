"""max_node in the resources of a stage of machine.json: the tasks of the
stage are spread evenly over at most that many jobs, instead of group_size
tasks in every job."""

import json
import os
import subprocess
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("dpdispatcher")
from dpgen.generator import run as R  # noqa: E402
from dpgen.generator.arginfo import run_mdata_arginfo  # noqa: E402
from dpgen.remote.decide_machine import convert_mdata  # noqa: E402


def _machine(stage, **resources):
    """machine.json with one stage; its resources start from the bare minimum."""
    return {"api_version": "1.0", "deepmd_version": "3.2",
            stage: [{"command": "prog", "machine": {"batch_type": "Slurm", "context_type": "LazyLocalContext"},
                     "resources": dict({"number_node": 1, "cpu_per_node": 1, "gpu_per_node": 1}, **resources)}]}


def _capture_submissions(monkeypatch):
    sizes = []

    def fake_submission(machine, resources, **kwargs):
        sizes.append(kwargs["group_size"])
        return SimpleNamespace(run_submission=lambda: None)

    monkeypatch.setattr(R, "make_submission", fake_submission)
    return sizes


def test_convert_mdata_keeps_max_node_apart_from_the_resources():
    mdata = _machine("fp", max_node=8)
    converted = convert_mdata(mdata, ["fp"])
    assert converted["fp_max_node"] == 8
    assert "max_node" not in converted["fp_resources"]  # dpdispatcher does not know the key
    assert converted["fp_resources"]["group_size"] == 1  # a placeholder until the stage sizes its jobs
    assert mdata["fp"][0]["resources"]["max_node"] == 8  # the file as it was read is not touched
    R._tasks_per_job(converted, "fp", 5000)
    assert converted["fp_resources"]["group_size"] == 625  # what dpdispatcher groups by
    # group_size alone: as before, down to the converted resources being the very dict
    mdata = _machine("fp", group_size=250)
    converted = convert_mdata(mdata, ["fp"])
    assert "fp_max_node" not in converted and converted["fp_group_size"] == 250
    assert converted["fp_resources"] is mdata["fp"][0]["resources"]
    assert convert_mdata(_machine("fp"), ["fp"])["fp_group_size"] == 1
    with pytest.raises(ValueError, match="max_node and group_size cannot be given together"):
        convert_mdata(_machine("fp", max_node=8, group_size=250), ["fp"])


@pytest.mark.parametrize("n_tasks, max_node, expected", [
    (5000, 8, 625), (3520, 4, 880), (2001, 8, 251), (12, 8, 2), (3, 8, 1)])
def test_the_tasks_spread_evenly_over_at_most_max_node_jobs(n_tasks, max_node, expected):
    mdata = convert_mdata(_machine("fp", max_node=max_node), ["fp"])
    size = R._tasks_per_job(mdata, "fp", n_tasks)
    assert size == expected
    assert mdata["fp_resources"]["group_size"] == expected  # and dpdispatcher groups by it
    assert -(-n_tasks // size) <= max_node  # at most max_node jobs
    assert size * (-(-n_tasks // size)) - n_tasks < size  # the last one is not empty


def test_with_group_size_every_job_gets_group_size_tasks_as_before():
    mdata = convert_mdata(_machine("fp", group_size=250), ["fp"])
    assert R._tasks_per_job(mdata, "fp", 5000) == 250
    assert mdata["fp_resources"]["group_size"] == 250  # nothing was rewritten
    # the mdata the tests built before max_node existed: no key at all
    assert R._tasks_per_job({"fp_group_size": 40}, "fp", 5000) == 40


def test_fp_jobs_follow_max_node(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in range(10):
        os.makedirs(os.path.join("iter.000000", "02.fp", "task.000.%06d" % i))
    sizes = _capture_submissions(monkeypatch)
    for resources, expected in (({"max_node": 4}, 3), ({"max_node": 2}, 5), ({"group_size": 250}, 250)):
        mdata = convert_mdata(_machine("fp", **resources), ["fp"])
        R.run_fp_inner(0, {"fp_style": "vasp"}, mdata, ["POSCAR"], [], None, log_file="fp.log")
        assert sizes[-1] == expected


def test_model_devi_jobs_follow_max_node(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    work = os.path.join("iter.000000", "01.model_devi")
    for i in range(10):
        os.makedirs(os.path.join(work, "task.000.%06d" % i))
    with open(os.path.join(work, "cur_job.json"), "w") as fp:
        json.dump({}, fp)
    sizes = _capture_submissions(monkeypatch)
    for resources, expected in (({"max_node": 4}, 3), ({"max_node": 2}, 5), ({"group_size": 400}, 400)):
        mdata = convert_mdata(_machine("model_devi", **resources), ["model_devi"])
        R.run_md_model_devi(0, {"model_devi_jobs": [{}]}, mdata)
        assert sizes[-1] == expected


def test_training_jobs_follow_max_node(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in range(4):
        os.makedirs(os.path.join("iter.000000", "00.train", "%03d" % i))
    sizes = _capture_submissions(monkeypatch)
    for resources, expected in (({"max_node": 2}, 2), ({"max_node": 1}, 4), ({"group_size": 1}, 1)):
        mdata = convert_mdata(_machine("train", **resources), ["train"])
        mdata.update(model_devi_machine={}, model_devi_resources={})
        R.run_train_dp(0, {"numb_models": 4, "one_h5": True}, mdata)
        assert sizes[-1] == expected


def _fake_slurm(monkeypatch):
    scripts = []

    def fake_run(args, capture_output=None, text=None, cwd=None):
        if args[0] == "sbatch":
            scripts.append(os.path.basename(args[1]))
            work = os.path.dirname(args[1])
            with open(os.path.join(work, "candidates.json"), "w") as fp:
                json.dump([], fp)
            with open(os.path.join(work, "report.json"), "w") as fp:
                json.dump({}, fp)
            return SimpleNamespace(stdout="Submitted batch job 1\n", stderr="", returncode=0)
        if args[0] == "sacct":
            return SimpleNamespace(stdout="COMPLETED\n", stderr="", returncode=0)
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return scripts


def test_scout_shards_follow_max_node(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCOUT_CACHE_DIR", raising=False)
    scripts = _fake_slurm(monkeypatch)
    for i in range(400):  # only their number matters here
        os.makedirs(os.path.join("iter.000000", "01.model_devi", "task.%03d.000000" % i))
    jdata = {"scout_select": {"method": "kmeans"}, "scout_select_submit": True}

    def mdata(**resources):
        return {"scout": [{"machine": {"remote_root": str(tmp_path / "temp") + "/"},
                           "resources": dict({"queue_name": "q", "cpu_per_node": 1, "gpu_per_node": 0},
                                             **resources),
                           "command": ""}]}

    R._scout_select_run(0, jdata, mdata(max_node=2))
    assert scripts == ["submit_scoutsel_shard00.sh", "submit_scoutsel_shard01.sh", "submit_scoutsel_merge.sh"]
    shard = [os.path.join(str(tmp_path / "temp"), d, "submit_scoutsel_shard01.sh")
             for d in os.listdir(tmp_path / "temp")][0]
    text = open(shard).read()
    assert "export SCOUT_DESCI_ONLY=1" in text and "export SCOUT_SHARD=1/2" in text  # the second half
    scripts.clear()

    R._scout_select_run(0, jdata, mdata())  # automatic: about 150 trajectories a shard, six at the most
    assert scripts == ["submit_scoutsel_shard0%d.sh" % i for i in range(3)] + ["submit_scoutsel_merge.sh"]
    scripts.clear()

    R._scout_select_run(0, jdata, mdata(max_node=1))
    assert scripts == ["submit_scoutsel_run.sh"]  # one job: the features and the selection
    scripts.clear()

    R._scout_select_run(0, dict(jdata, scout_select_parallel=5), mdata(max_node=2))
    assert scripts == ["submit_scoutsel_shard0%d.sh" % i for i in range(5)] + ["submit_scoutsel_merge.sh"]
    with pytest.raises(ValueError, match="max_node and group_size cannot be given together"):
        R._scout_select_run(0, jdata, mdata(max_node=2, group_size=10))


def test_run_mdata_arginfo_knows_max_node():
    arginfo = run_mdata_arginfo()
    for stage in ("train", "model_devi", "fp", "scout"):
        argument = arginfo.sub_fields[stage].sub_fields["resources"].sub_fields["max_node"]
        assert argument.optional is True and argument.default is None
        assert "group_size" in arginfo.sub_fields[stage].sub_fields["resources"].sub_fields


def test_dispatcher_groups_the_tasks_as_max_node_means(tmp_path):
    """With the group size max_node gives, dpdispatcher makes at most max_node jobs."""
    from dpgen.dispatcher.Dispatcher import make_submission

    machine = {"batch_type": "Slurm", "context_type": "LazyLocalContext", "local_root": "./",
               "remote_root": str(tmp_path)}
    for n_tasks, max_node in ((3520, 4), (5000, 8), (2001, 8), (3, 8)):
        mdata = convert_mdata(_machine("fp", max_node=max_node), ["fp"])
        submission = make_submission(
            machine, mdata["fp_resources"], commands=["true"], work_path=str(tmp_path),
            run_tasks=["task.%06d" % i for i in range(n_tasks)],
            group_size=R._tasks_per_job(mdata, "fp", n_tasks), forward_common_files=[],
            forward_files=[], backward_files=[], outlog="log", errlog="log")
        if not submission.belonging_jobs:
            submission.generate_jobs()
        sizes = [len(job.job_task_list) for job in submission.belonging_jobs]
        assert len(sizes) <= max_node and sum(sizes) == n_tasks
        assert sizes[0] == sizes[-1] or sizes[-1] < sizes[0]  # the last one carries the rest
