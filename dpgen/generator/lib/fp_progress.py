"""Progress file of the fp jobs: <fp temp dir>/fp_progress.txt

The jobs write it themselves: run.py puts this script around the fp command
of every task (_fp_command), so a task registers as the running task of its
job when it starts and records its exit code when it ends. All the jobs of a
submission share the work directory of the dispatcher, where the task list
(<hash>.json) and the finished marks of the tasks are. The bookkeeping is a
json file next to the progress file, rewritten under a lock, so that jobs on
different nodes do not overwrite each other; the text file shows, for every
job of the submission, the task it is running and how many of its tasks have
finished. The files are created writable for everyone: whichever job comes
first, the others can write too.

Usage, from a task directory of the work directory:
    python3 fp_progress.py start
    python3 fp_progress.py end <exit code of the task>
Nothing that fails here fails the task: errors go to stderr.
"""
import fcntl
import glob
import json
import os
import sys
import time

NAME = "fp_progress"
MODE = 0o666


def _write_atomic(path, text):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fp:
        fp.write(text)
    os.chmod(tmp, MODE)
    os.replace(tmp, path)


def _read_json(path):
    try:
        with open(path) as fp:
            return json.load(fp)
    except (OSError, ValueError):
        return None


def plan(work):
    """{job hash: {"id": job id, "tasks": [task directory names]}} of the
    submission working in `work`, from its record and job id files."""
    record = _read_json(os.path.join(work, os.path.basename(work) + ".json")) or {}
    jobs = {}
    for entry in record.get("belonging_jobs") or []:
        for job_hash, job in (entry.items() if isinstance(entry, dict) else []):
            names = [os.path.basename(str(t.get("task_work_path", "")))
                     for t in (job or {}).get("job_task_list") or []]
            jobs[job_hash] = {"id": "", "tasks": [n for n in names if n]}
    try:
        names = os.listdir(work)
    except OSError:
        names = []
    for fn in names:
        if fn.endswith("_job_id") and fn[:-len("_job_id")] in jobs:
            try:
                with open(os.path.join(work, fn)) as fp:
                    jobs[fn[:-len("_job_id")]]["id"] = fp.read().strip()
            except OSError:
                pass
    return jobs


def _refresh_ids(work, jobs):
    """Read the job id files again: a submission whose jobs were restarted
    is submitted again under new job numbers; the dispatcher rewrites
    <hash>_job_id while the hashes and the task lists of the record stay."""
    for job_hash, job in jobs.items():
        try:
            with open(os.path.join(work, job_hash + "_job_id")) as fp:
                job["id"] = fp.read().strip()
        except OSError:
            pass


def _record_sig(work):
    """(mtime, size) of the dispatcher's submission record, or None."""
    try:
        st = os.stat(os.path.join(work, os.path.basename(work) + ".json"))
    except OSError:
        return None
    return [st.st_mtime_ns, st.st_size]


def _tasks(work, jobs):
    names = {t for job in jobs.values() for t in job["tasks"]}
    if not names:
        try:
            names = {d for d in os.listdir(work) if d.startswith("task.")
                     and os.path.isdir(os.path.join(work, d))}
        except OSError:
            names = set()
    return sorted(names)


def update(event, rc=0):
    """Record an event of the task in the current directory and rewrite the files."""
    work = os.path.dirname(os.getcwd())
    task = os.path.basename(os.getcwd())
    directory = os.environ.get("DPGEN_FP_PROGRESS_DIR") or os.path.dirname(work)
    os.makedirs(directory, exist_ok=True)
    lock = os.path.join(directory, NAME + ".lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, MODE)
    try:
        os.chmod(lock, MODE)
    except OSError:
        pass
    with os.fdopen(fd, "r+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            _update(event, int(rc), work, task, directory)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _update(event, rc, work, task, directory):
    state_path = os.path.join(directory, NAME + ".json")
    state = _read_json(state_path)
    iteration = os.environ.get("DPGEN_FP_PROGRESS_ITER", "")
    # one submission at a time: what is there belongs to another iteration or
    # to an earlier submission of this one
    if not isinstance(state, dict) or state.get("work") != work or (
            iteration and state.get("iter") != iteration):
        state = {"iter": iteration, "work": work}
    state.setdefault("iter", iteration)
    jobs = state.get("jobs")
    sig = _record_sig(work)
    if not jobs:
        jobs = state["jobs"] = plan(work)
        state["record_sig"] = sig
    elif "record_sig" in state and state["record_sig"] != sig:
        jobs = state["jobs"] = plan(work)
        state["record_sig"] = sig
    else:
        _refresh_ids(work, jobs)
        state["record_sig"] = sig
    finished = state.setdefault("finished", {})  # task -> true
    running = state.setdefault("running", {})    # job id or hash -> task
    by_id = {j["id"]: h for h, j in jobs.items() if j.get("id")}
    for key in list(running):  # an entry an earlier version keyed by job number
        if key not in jobs and key in by_id:
            name = running.pop(key)
            running.setdefault(by_id[key], name)
    ended = state.setdefault("ended", {})        # task -> [exit code, seconds]
    begin = state.setdefault("begin", {})        # task -> time it started

    # the finished marks of the dispatcher are the truth; a task ends cleanly
    # a moment before its mark is written, so its own report counts too
    tasks = _tasks(work, jobs)
    for name in tasks:
        if name not in finished and glob.glob(os.path.join(work, name, "*_task_tag_finished")):
            finished[name] = True
    for key, name in list(running.items()):  # a job that died, or moved on
        if finished.get(name) and name != task:
            del running[key]
    job = os.environ.get("SLURM_JOB_ID", "")
    if event == "start":
        # a task that runs again (another job took it over) is not finished
        finished.pop(task, None)
        ended.pop(task, None)
        for key, name in list(running.items()):
            if name == task:
                del running[key]
        key = next((h for h, j in jobs.items() if j["id"] and j["id"] == job), job or task)
        running[key] = task
        begin[task] = time.time()
    else:
        for k, name in list(running.items()):
            if name == task:
                del running[k]
        secs = round(time.time() - begin[task], 1) if task in begin else None
        ended[task] = [rc, secs]
        begin.pop(task, None)
        if rc == 0:
            finished[task] = True

    n_fin = sum(1 for t in tasks if finished.get(t))
    bad = sorted(t for t, (code, _) in ended.items() if code != 0)
    lines = [
        f"fp progress  {state.get('iter') or '-'}   updated {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"work directory {work}",
        f"finished {n_fin} of {len(tasks)} tasks ({100.0 * n_fin / len(tasks) if tasks else 100.0:.1f}%); "
        f"ended with an error: {len(bad)}; jobs with a running task: {len(running)}",
    ]
    if bad:
        lines.append("  tasks that ended with an error: " + " ".join(
            f"{t}(rc {ended[t][0]})" for t in bad[:20]) + (" ..." if len(bad) > 20 else ""))
    lines.append(f"{'job':<14}{'running task':<22}finished")
    shown = set()
    # by job number; a job without an id (not submitted yet) comes last
    for job_hash, j in sorted(jobs.items(), key=lambda kv: (
            int(kv[1]["id"]) if kv[1]["id"].isdigit() else float("inf"), kv[0])):
        own = [k for k in (j["id"], job_hash) if k]
        current = next((running[k] for k in own if k in running), "-")
        shown.update(own)
        lines.append(f"{j['id'] or job_hash[:12]:<14}{current:<22}"
                     f"{sum(1 for t in j['tasks'] if finished.get(t))} / {len(j['tasks'])}")
    for key, name in sorted(running.items()):  # a job the record does not know
        if key not in shown:
            lines.append(f"{key:<14}{name:<22}?")
    _write_atomic(state_path, json.dumps(state, indent=1, sort_keys=True))
    _write_atomic(os.path.join(directory, NAME + ".txt"), "\n".join(lines) + "\n")


def main(argv):
    if len(argv) >= 2 and argv[1] in ("start", "end"):
        try:
            rc = int(argv[2]) if argv[1] == "end" and len(argv) >= 3 else 0
            update(argv[1], rc)
        except Exception as e:  # noqa: BLE001  never a reason to fail the task
            print(f"fp_progress: not updated: {e!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
