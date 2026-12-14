"""The progress file of the fp jobs: run._fp_command and lib/fp_progress.py."""

import json
import os
import shlex
import stat
import subprocess
import sys

import numpy as np

from dpgen.generator import run
from dpgen.generator.lib import fp_progress
from dpgen.generator.lib import scout_select

SCRIPT = os.path.join(os.path.dirname(fp_progress.__file__), "fp_progress.py")


def _work(tmp_path, jobs=(3, 2, 4), ids=("101", "102", "103"), name="hash1"):
    """A work directory as the dispatcher makes it: the record of the
    submission, a job id file per job and the task directories."""
    work = tmp_path / "fp" / name
    work.mkdir(parents=True)
    belonging, tasks_of = [], {}
    counter = 0
    for job_i, (n_tasks, job_id) in enumerate(zip(jobs, ids)):
        job_hash = "job%d" % job_i
        tasks_of[job_id] = []
        task_list = []
        for _ in range(n_tasks):
            task = "task.000.%06d" % counter
            counter += 1
            (work / task).mkdir()
            tasks_of[job_id].append(task)
            task_list.append({"task_work_path": task})
        belonging.append({job_hash: {"job_task_list": task_list}})
        (work / f"{job_hash}_job_id").write_text(job_id + "\n")
    (work / f"{name}.json").write_text(json.dumps({"belonging_jobs": belonging}))
    return work, tasks_of


def _report(event, task_dir, job_id, directory, rc=0, iteration="iter.000000"):
    env = dict(os.environ, SLURM_JOB_ID=job_id, DPGEN_FP_PROGRESS_DIR=str(directory),
               DPGEN_FP_PROGRESS_ITER=iteration)
    args = [sys.executable, SCRIPT, event] + ([str(rc)] if event == "end" else [])
    return subprocess.run(args, cwd=task_dir, env=env, capture_output=True, text=True)


def _text(directory):
    return (directory / "fp_progress.txt").read_text()


def test_command_is_wrapped_and_the_exit_code_is_the_one_of_the_command(tmp_path):
    remote = str(tmp_path / "fp")
    command = "sh -c 'echo running; exit 3'"
    wrapped = run._fp_command(command, {}, {"remote_root": remote + "/"}, 0)
    report = f'PY=$(command -v python3 2>/dev/null || echo /usr/bin/python3); "$PY" {shlex.quote(SCRIPT)}'
    assert wrapped == (
        f"export DPGEN_FP_PROGRESS_DIR={shlex.quote(remote)}; "
        f"export DPGEN_FP_PROGRESS_ITER=iter.000000; "
        f"{report} start; ( {command} ); rc=$?; {report} end $rc; exit $rc")
    # a command that ends in a word, like the vasp one, and one ending in ';'
    for real in ("source a.sh && mpirun -np 1 vasp_std", "cd ..; "):
        p = subprocess.run(["bash", "-n", "-c", run._fp_command(real, {}, {"remote_root": "/x"}, 0)],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
    work, _ = _work(tmp_path)
    # the way the dispatcher runs a task (its script_command_template)
    for command, code in (("sh -c 'echo running; exit 3'", 3), ("sh -c 'echo running; exit 0'", 0)):
        wrapped = run._fp_command(command, {}, {"remote_root": remote + "/"}, 0)
        script = (f'cd "{work}"; cd task.000.000000; test $? -ne 0 && exit 1; '
                  f"( {wrapped} ); echo rc=$?")
        p = subprocess.run(["bash", "-c", script], env=dict(os.environ, SLURM_JOB_ID="101"),
                           capture_output=True, text=True)
        assert p.stdout.strip() == f"running\nrc={code}", p.stderr
        assert p.stderr == ""
    text = _text(tmp_path / "fp")
    assert "finished 1 of 9 tasks (11.1%)" in text  # the clean end, before its mark
    assert "ended with an error: 0" in text  # the error was recorded, then the rerun replaced it
    assert f"work directory {work}" in text and "iter.000000" in text
    # every job can write: the files are writable for everyone
    for fn in ("fp_progress.txt", "fp_progress.json", "fp_progress.lock"):
        assert stat.S_IMODE(os.stat(tmp_path / "fp" / fn).st_mode) == 0o666


def test_command_wrapper_can_be_switched_off_and_never_nests():
    assert run._fp_command("vasp_std", {"fp_progress": False}, {"remote_root": "/x"}, 0) == "vasp_std"
    once = run._fp_command("vasp_std", {}, {"remote_root": "/x"}, 0)
    assert run._fp_command(once, {}, {"remote_root": "/x"}, 0) == once
    # without a remote_root the file goes next to the work directory
    assert "DPGEN_FP_PROGRESS_DIR" not in run._fp_command("vasp_std", {}, {}, 0)


def test_file_shows_the_task_every_job_is_running(tmp_path):
    directory = tmp_path / "fp"
    work, tasks_of = _work(tmp_path)
    (work / tasks_of["101"][0] / "abc_task_tag_finished").mkdir()  # a finished task
    for job_id in ("102", "103"):
        p = _report("start", work / tasks_of[job_id][0], job_id, directory)
        assert p.returncode == 0 and p.stderr == ""
    lines = _text(directory).splitlines()
    assert lines[2] == ("finished 1 of 9 tasks (11.1%); ended with an error: 0; "
                        "jobs with a running task: 2")
    rows = {ln.split()[0]: ln.split()[1:] for ln in lines[4:]}
    assert list(rows) == ["101", "102", "103"]  # by job number
    assert rows == {"101": ["-", "1", "/", "3"],
                    "102": ["task.000.000003", "0", "/", "2"],
                    "103": ["task.000.000005", "0", "/", "4"]}
    # a task that ends cleanly counts as finished; its job runs nothing any more
    _report("end", work / tasks_of["102"][0], "102", directory, 0)
    text = _text(directory)
    assert "finished 2 of 9 tasks (22.2%)" in text and "jobs with a running task: 1" in text
    assert "task.000.000003" not in text and "task.000.000005" in text
    # a task that fails is listed, and is not finished
    _report("end", work / tasks_of["103"][0], "103", directory, 4)
    text = _text(directory)
    assert "ended with an error: 1" in text
    assert "tasks that ended with an error: task.000.000005(rc 4)" in text
    assert "finished 2 of 9 tasks (22.2%)" in text


def test_a_job_that_died_leaves_no_running_task(tmp_path):
    directory = tmp_path / "fp"
    work, tasks_of = _work(tmp_path)
    _report("start", work / tasks_of["101"][0], "101", directory)  # never reports an end
    # the task was finished by another job: the first one is not running any more
    (work / tasks_of["101"][0] / "x_task_tag_finished").touch()
    _report("start", work / tasks_of["101"][1], "101", directory)
    text = _text(directory)
    assert "jobs with a running task: 1" in text
    assert "task.000.000001" in text and "task.000.000000" not in text


def test_a_new_iteration_starts_a_new_file(tmp_path):
    directory = tmp_path / "fp"
    work, tasks_of = _work(tmp_path)
    _report("start", work / tasks_of["101"][0], "101", directory)
    _report("start", work / tasks_of["101"][1], "101", directory, iteration="iter.000001")
    text = _text(directory)
    assert "iter.000001" in text and "iter.000000" not in text
    assert json.loads((directory / "fp_progress.json").read_text())["running"] == {
        "job0": "task.000.000001"}


def test_jobs_reporting_at_the_same_time_lose_nothing(tmp_path):
    """Several jobs report at the same time, as they would from different nodes."""
    directory = tmp_path / "fp"
    work, tasks_of = _work(tmp_path, jobs=(6, 6, 6, 6), ids=("11", "12", "13", "14"))
    command = run._fp_command("sleep 0.05", {}, {"remote_root": str(directory)}, 0)
    procs = []
    for job_id, tasks in tasks_of.items():
        steps = [f'cd "{work}"']
        for t in tasks:
            # what the dispatcher makes of a task: run it unless it is finished
            steps.append(f"cd {t}; if [ ! -f mark_task_tag_finished ]; then ( {command} ); "
                         f"test $? -eq 0 && touch mark_task_tag_finished; fi; cd ..")
        procs.append(subprocess.Popen(["bash", "-c", "; ".join(steps)],
                                      env=dict(os.environ, SLURM_JOB_ID=job_id)))
    assert [p.wait() for p in procs] == [0, 0, 0, 0]
    lines = _text(directory).splitlines()
    assert lines[2] == ("finished 24 of 24 tasks (100.0%); ended with an error: 0; "
                        "jobs with a running task: 0")
    assert [ln.split()[1:] for ln in lines[4:]] == [["-", "6", "/", "6"]] * 4
    state = json.loads((directory / "fp_progress.json").read_text())
    assert state["running"] == {} and len(state["ended"]) == 24 and len(state["finished"]) == 24


def test_nothing_reported_breaks_the_task(tmp_path):
    # a directory that cannot be written: the script says so and exits with 0
    work, tasks_of = _work(tmp_path)
    target = tmp_path / "file-not-a-dir"
    target.write_text("x")
    p = _report("start", work / tasks_of["101"][0], "101", target)
    assert p.returncode == 0 and "fp_progress: not updated" in p.stderr


def test_prune_hook_reads_the_candidates_and_honours_cache_all(tmp_path, monkeypatch):
    cache = tmp_path / "soap_cache"
    cache.mkdir()
    settings = {"key": "k"}
    ids = ("iter.000000/01.model_devi/task.000.000000",
           "iter.000000/01.model_devi/task.000.000001", "labeled:CaSiO3")
    files = [scout_select._feature_cache_file(str(cache), i, settings, d)
             for i, d in zip(ids, ("d1", "d2", "d3"))]
    for fn, rows, block_id in zip(files, (20, 20, 5), ids):
        scout_select._save_cached(fn, np.arange(rows * 3, dtype=np.float32).reshape(rows, 3),
                                  block_id, "d")
    out = tmp_path / "iter.000000" / "01.model_devi" / "scout_select"
    out.mkdir(parents=True)
    (out / "candidates.json").write_text(json.dumps([
        {"task": ids[0], "frame": 4}, {"task": ids[0], "frame": 17}]))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SCOUT_CACHE_DIR", str(cache))
    run._prune_feature_cache(0, {"scout_select": {"cache": "all"}})
    assert all(os.path.exists(fn) for fn in files)
    run._prune_feature_cache(0, {"scout_select": {}})
    assert np.load(files[0]).shape == (2, 3) and not os.path.exists(files[1])
    assert os.path.exists(files[2])


def test_restarted_jobs_are_shown_under_the_new_job_numbers(tmp_path):
    """A submission whose jobs were restarted is submitted again: the
    dispatcher writes new job numbers into <hash>_job_id, the hashes and
    the task lists of the record stay. The table follows the new job numbers
    instead of keeping the old ones (and listing the new jobs with '?')."""
    directory = tmp_path / "fp"
    work, tasks_of = _work(tmp_path, jobs=(3, 2), ids=("101", "102"))
    _report("start", work / tasks_of["101"][0], "101", directory)
    _report("end", work / tasks_of["101"][0], "101", directory, 0)
    (work / "job0_job_id").write_text("201\n")
    (work / "job1_job_id").write_text("202\n")
    _report("start", work / tasks_of["101"][1], "201", directory)
    text = _text(directory)
    assert "?" not in text
    rows = {ln.split()[0]: ln.split()[1:] for ln in text.splitlines()[4:]}
    assert list(rows) == ["201", "202"]
    assert rows["201"] == ["task.000.000001", "1", "/", "3"]
    assert rows["202"] == ["-", "0", "/", "2"]
    state = json.loads((directory / "fp_progress.json").read_text())
    assert state["running"] == {"job0": "task.000.000001"}
