"""SCOUT screening: the exploration frames that get labeled.

The pool holds every frame the screening may see: the labeled frames
(initial data and the fp data of earlier iterations) and the new frames of
the current exploration. Frames that can be merged are screened together:
all frames with the same atom count form one group (magnetic and
non-magnetic frames are kept apart), so neither the reference data nor the
new frames are handled trajectory by trajectory.

Inside a group the screening has up to two steps:

1. outside filter (methods ``outside-*``): a new frame is dropped when it
   lies within the reference data, i.e. when it is closer to a labeled frame
   than labeled frames are to each other.
2. representatives: either the minimal subset that reproduces the pool's own
   distribution (methods ``*-representative``, the SCOUT convergence
   criteria) or a fixed number of KMeans representatives (``*-kmeans``).
   The coverage metrics the ``*-representative`` methods converge on are
   either those of the first release (``metrics: legacy``, the default) or
   SCOUT's (``metrics: scout``).

Frames dumped before ``model_devi_skip`` steps are never screened, and a new
frame structurally identical to a labeled frame is always dropped.

Features are SOAP fingerprints (default) or the frame-mean DP descriptors of
each committee model (``feature: dp``); with several models the selected
sets are united. Model deviation is not used to select.

Data loading bypasses dpdata for the labeled systems so fparam/aparam/uparam
survive every hop.
"""

import functools
import glob
import hashlib
import json
import logging
import os
import re
import time

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.neighbors import KernelDensity, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

log = logging.getLogger(__name__)
# What the screening reports about itself goes to scout.log (in the run root,
# or $SCOUT_LOG): every trial of the threshold search, the counts of every
# pool, every trajectory with something unusual. dpgen.log gets a few lines
# through `brief`: the summary and how many trajectories are flagged.
brief = logging.getLogger("dpgen.generator.scout_summary")


class _ScoutLogHandler(logging.Handler):
    """Appends the details to scout.log, opened at the first record and
    reopened when $SCOUT_LOG changes; "none" keeps them out of every file."""

    def __init__(self):
        super().__init__()
        self.file = self.key = None
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))

    def emit(self, record):
        try:
            key = os.environ.get("SCOUT_LOG", os.path.join(os.getcwd(), "scout.log"))
            if key != self.key:
                if self.file:
                    self.file.close()
                self.file = None
                if key != "none":
                    os.makedirs(os.path.dirname(os.path.abspath(key)), exist_ok=True)
                    # utf-8 whatever the locale of the job: the lines carry ≥ and ≤
                    self.file = open(key, "a", encoding="utf-8")
                self.key = key
            if self.file:
                self.file.write(self.format(record) + "\n")
                self.file.flush()
        except Exception:  # noqa: BLE001  a log line is never worth a job
            self.handleError(record)


log.propagate = False
log.addHandler(_ScoutLogHandler())

FP_TOL = 6  # fingerprint rounding digits

# method -> (outside filter first?, second step)
METHODS = {
    "representative": (False, "representative"),
    "outside-representative": (True, "representative"),
    "kmeans": (False, "kmeans"),
    "outside-kmeans": (True, "kmeans"),
}
FEATURES = ("soap", "dp")
SELECT_ALGORITHMS = ("pca-kmeans", "fps")
# definitions of the coverage metrics: those of the first release (the
# default, unchanged), or SCOUT's
METRICS = ("legacy", "scout")
# how the scout grid coverage weighs an occupied cell of the pool: every
# cell the same (the first definition), or by the pool frames it holds
GRID_WEIGHTINGS = ("none", "frames")
# physical-quantity coverage (physical=True, the default): the selected
# frames must also cover what the exploration recorded for the pool: the
# model's energies and forces (upper bounds on their Wasserstein distance
# from the pool's, normalized as SCOUT does: by the range and by the mean),
# and the exploration's (temperature, pressure) conditions (the share of the
# pool's conditions that hold a selected frame; lower bound)
PHYSICAL_KEYS = ("energy_wasserstein", "force_wasserstein", "pt_coverage")
_PHYSICAL_DEFAULTS = {"energy_wasserstein": 0.12, "force_wasserstein": 0.25,
                      "pt_coverage": 1.0}
# ... pt_coverage counts every (T, P) condition the exploration asked for
# (the job.json targets of its tasks; all tasks with the same pair count
# once) that has at least one selected frame: 1.0 requires every condition.
# Temperature and pressure are judged together: a selection that matches the
# pool in T and in P separately can still miss a whole (T, P) condition.
# kmeans methods with the physical coverage: strata cut in the space of the
# model's energies and forces (30 leaves the grid coverage of this project's
# pool at 0.85 against 0.96 without strata; 100 give 0.77)
_PHYSICAL_STRATA = 30
# The thermo quantities of the exploration frames live in the dumps when the
# physical-quantity coverage is on: make_lammps_input writes them as the
# columns v_th_<keyword> (LAMMPS metal units: pe in eV for the whole frame,
# temp in K, press in bar), the same value on every atom line. Trajectories
# dumped before the columns existed have them in the LAMMPS log
# (_LOG_THERMO: thermo column, lower case -> the same quantity)
DUMP_THERMO = {"pe": "energy", "temp": "temp", "press": "press"}
_LOG_THERMO = {"poteng": "energy", "temp": "temp", "press": "press"}
# What the screening looks for when the potential is poor somewhere. A frame
# outside a bound is never screened (0 switches the bound off; no bound is
# set until the project sets one). What is unusual about a trajectory is only
# reported. Both when the physical coverage is on. The defaults of the
# reported ones leave the 990 trajectories of the Mg-Ca-Si-O exploration
# unflagged except for its most drastic structural changes (1%).
CHECK_DEFAULTS = {
    "max_force": 0.0,            # eV/A, the largest force on an atom of a frame
    "min_distance": 0.0,         # A, the closest pair of atoms of a frame
    "runaway_temperature": 1.5,  # median temperature of the trajectory over its target
    "pressure_offset": 0.2,      # |mean pressure - target| over the target, at least _PRESSURE_FLOOR
    "energy_jump": 1.0,          # eV/atom between two dumped frames
    "transform_ratio": 8.0,      # how far the last frame left the first, in thermal radii
}
# a pressure target of less than this (GPa) is judged as if it were this: the
# pressure of a small cell fluctuates by GPa whatever the target is
_PRESSURE_FLOOR = 10.0
THRESHOLD_KEYS = (
    "hull_coverage",
    "grid_coverage",
    "kde_js",
    "energy_wasserstein",
    "force_wasserstein",
    "virial_wasserstein",
    "pt_coverage",
)
# KMeans initialization repeats: cheap for small cluster counts, pointless
# (and slow) when there are thousands of clusters
_MANY_CLUSTERS = 2000
# scout metrics (metrics="scout"): SCOUT's coverage metrics, taken in the
# first PCs explaining enough variance; grid cells per axis follow the pool
# size, KDE evaluation points per axis the number of PCs
_MIN_PC_VARIANCE = 0.60
_GRID_BINS_MIN = 10
_KDE_GRID = {1: 200, 2: 50, 3: 30}


# ============================================================
# Settings
# ============================================================


def physical_coverage(cfg):
    """Whether the screening judges the physical quantities of the frames
    (``scout_select.physical``, on by default) for one ``scout_select`` dict."""
    return bool((cfg or {}).get("physical", True))


def dump_thermo_on(jdata):
    """Whether an exploration with this param writes the thermo quantities
    into its dumps: when its screening judges the frames on them."""
    cfg = jdata.get("scout_select")
    return bool(cfg) and physical_coverage(cfg)


def method_spec(cfg):
    """Resolved screening settings (with defaults) of one ``scout_select`` dict."""
    cfg = cfg or {}
    method = cfg.get("method", "representative")
    if method not in METHODS:
        hint = {
            "soap-pca-kmeans": "use method 'kmeans' with feature 'soap'",
            "pca-kmeans": "use method 'representative' with select 'pca-kmeans'",
            "fps": "use method 'representative' with select 'fps'",
        }.get(method)
        raise ValueError(
            f"scout_select: unknown method {method!r}; choose from {sorted(METHODS)}"
            + (f" (renamed: {hint})" if hint else "")
        )
    feature = cfg.get("feature", "soap")
    if feature not in FEATURES:
        raise ValueError(f"scout_select: unknown feature {feature!r}; choose from {FEATURES}")
    select = cfg.get("select", "pca-kmeans")
    if select not in SELECT_ALGORITHMS:
        raise ValueError(
            f"scout_select: unknown select {select!r}; choose from {SELECT_ALGORITHMS}"
        )
    metrics = cfg.get("metrics", "legacy")
    if metrics not in METRICS:
        raise ValueError(
            f"scout_select: unknown metrics {metrics!r}; choose from {METRICS}"
        )
    grid_weighting = cfg.get("grid_weighting", "none")
    if grid_weighting not in GRID_WEIGHTINGS:
        raise ValueError(
            f"scout_select: unknown grid_weighting {grid_weighting!r}; choose from "
            f"{GRID_WEIGHTINGS}"
        )
    outside_first, step2 = METHODS[method]
    physical = physical_coverage(cfg)
    thresholds = {k: float(cfg[k]) for k in THRESHOLD_KEYS if k in cfg}
    if physical:
        for k, bound in _PHYSICAL_DEFAULTS.items():
            thresholds.setdefault(k, bound)
    else:
        thresholds = {k: v for k, v in thresholds.items() if k not in THRESHOLD_KEYS[3:]}
    return {
        "physical": physical,
        "checks": {k: float(cfg.get(k, d)) for k, d in CHECK_DEFAULTS.items()},
        "n_strata": int(cfg.get("physical_strata", _PHYSICAL_STRATA)),
        "representative_strata": bool(cfg.get("representative_strata", False)),
        "method": method,
        "outside_first": outside_first,
        "step2": step2,
        "feature": feature,
        "select": select,
        "metrics": metrics,
        "grid_weighting": grid_weighting,
        "outside_ratio": float(cfg.get("outside_ratio", 1.0)),
        "seed": int(cfg.get("seed", 42)),
        "tolerance": float(cfg.get("convergence_tolerance", 1.0)),
        "min_select": int(cfg.get("min_select", 1)),
        "thresholds": thresholds,
    }


def screening_skip(jdata, iter_index):
    """Steps at the start of every trajectory that are never screened."""
    jobs = jdata.get("model_devi_jobs") or []
    job = jobs[iter_index] if 0 <= iter_index < len(jobs) else {}
    return int(job.get("model_devi_skip", jdata.get("model_devi_skip", 0)) or 0)


def _shard():
    """(index, count) of this feature shard; (0, 1) when not sharded."""
    spec = os.environ.get("SCOUT_SHARD")
    if os.environ.get("SCOUT_DESCI_ONLY") == "1" and spec:
        index, count = (int(x) for x in spec.split("/"))
        if not 0 <= index < count:
            raise ValueError(f"scout_select: bad shard {spec!r}")
        return index, count
    return 0, 1


def _pca(n_samples, n_features, n_components, seed=0):
    """PCA with an exact solver, chosen for the shape of the data.

    sklearn's default picks the randomized solver for wide data; its result
    depends on the feature order and changes slightly per run.
    """
    n_components = int(max(1, min(n_components, n_samples, n_features)))
    solver = "covariance_eigh" if n_samples >= 5 * n_features else "full"
    return PCA(n_components=n_components, svd_solver=solver, random_state=seed)


def exact_embedding(features, n_components, seed=0):
    """StandardScaler + exact PCA embedding of the frames (float64)."""
    scaled = StandardScaler().fit_transform(np.asarray(features, dtype=np.float64))
    return _pca(scaled.shape[0], scaled.shape[1], n_components, seed).fit_transform(scaled)


# ============================================================
# System loading (multi-set, f/a/uparam aware)
# ============================================================


def _load_npy(path):
    if os.path.isfile(path):
        return np.load(path)
    return None


def load_system(path, name=None, magnetic=False, source="init", origin=None):
    """Load a DeepMD npy system (all set.* dirs merged in order).

    Returns a dict or None when the directory has no sets. Fields are None
    when the corresponding npy is absent (e.g. unlabeled exploration frames
    have no energy/force/virial/uparam).
    """
    set_dirs = sorted(glob.glob(os.path.join(path, "set.*")))
    if not set_dirs:
        return None
    parts = {k: [] for k in ("box", "coord", "energy", "force", "virial",
                             "fparam", "aparam", "uparam")}
    for sd in set_dirs:
        for k in parts:
            arr = _load_npy(os.path.join(sd, f"{k}.npy"))
            if arr is not None:
                parts[k].append(arr)
    box = np.concatenate(parts["box"], axis=0)
    coord = np.concatenate(parts["coord"], axis=0)
    natoms = coord.shape[1] // 3

    def _join(key):
        n_have = len(parts[key])
        if n_have == 0:
            return None
        if n_have != len(set_dirs):
            raise RuntimeError(
                f"inconsistent system {path}: {key}.npy present in "
                f"{n_have}/{len(set_dirs)} sets"
            )
        return np.concatenate(parts[key], axis=0)

    type_raw = os.path.join(path, "type.raw")
    atom_types = (
        np.loadtxt(type_raw, dtype=int)
        if os.path.isfile(type_raw)
        else np.zeros(natoms, dtype=int)
    )
    type_map_raw = os.path.join(path, "type_map.raw")
    type_map = None
    if os.path.isfile(type_map_raw):
        with open(type_map_raw) as fp:
            type_map = [ln.strip() for ln in fp if ln.strip()]
    return {
        "name": name or os.path.basename(os.path.normpath(path)),
        "path": path,
        "type_map": type_map,
        "natoms": natoms,
        "atom_types": atom_types,
        "box": box,
        "coord": coord,
        "energy": _join("energy"),
        "force": _join("force"),
        "virial": _join("virial"),
        "fparam": _join("fparam"),
        "aparam": _join("aparam"),
        "uparam": _join("uparam"),
        "magnetic": magnetic,
        "source": source,
        "origin": origin,  # for exploration frames: the model_devi task dir
        "frame_idx": None,
        "steps": None,
        "max_devi_f": None,
    }


def retypes_to_workflow(system, type_map):
    """Re-index system["atom_types"] to the workflow type_map, in place.

    DeepMD npy systems number their types in their own type_map.raw order
    (e.g. "Mg Si O"), while exploration frames and the models use the
    workflow type_map (e.g. "Ca Mg Si O"). Types left unconverted assign the
    wrong species to every feature computed for the system.
    """
    own = system.get("type_map")
    if own is None or list(own) == list(type_map):
        return system
    lookup = {t: i for i, t in enumerate(type_map)}
    missing = [t for t in own if t not in lookup]
    if missing:
        raise ValueError(
            f"system {system['name']}: types {missing} are not in the workflow "
            f"type_map {list(type_map)}"
        )
    system["atom_types"] = np.array(
        [lookup[own[int(t)]] for t in np.asarray(system["atom_types"])], dtype=int
    )
    system["type_map"] = list(type_map)
    return system


def _numeric_name(path):
    digits = re.findall(r"\d+", os.path.basename(path))
    return (0, int(digits[0]), path) if digits else (1, 0, path)


def trajectory_files(task):
    """Dump files of a model_devi task, in time order."""
    merged = os.path.join(task, "all.lammpstrj")
    if os.path.exists(merged):
        return [merged]
    return sorted(glob.glob(os.path.join(task, "traj", "*.lammpstrj")), key=_numeric_name)


def trajectory_info(task):
    """(timestep of every frame, md5 of the dump contents) of a model_devi task.

    The digest identifies the trajectory itself: dpgen reuses the task names
    when an iteration is explored again, so anything keyed by the task name
    alone (a feature cache) would silently return stale values.
    """
    steps, digest = [], hashlib.md5()
    for fn in trajectory_files(task):
        with open(fn, "rb") as fp:
            for raw in fp:
                digest.update(raw)
                if raw.startswith(b"ITEM: TIMESTEP"):
                    raw = fp.readline()
                    digest.update(raw)
                    steps.append(int(raw))
    return np.asarray(steps, dtype=int), digest.hexdigest()


def trajectory_steps(task):
    """Timestep of every frame of a model_devi task's trajectory."""
    return trajectory_info(task)[0]


def _log_thermo(task, steps):
    """The thermo quantities of every frame from the LAMMPS log: {name: array}
    for the names in DUMP_THERMO whose column the log has, {} when the log
    cannot serve.

    The thermo block holds one line per dumped step; lines and frames are
    matched by the timestep, so the log of a job resumed from a restart
    (which holds the steps of every attempt) still lines up. A frame whose
    step is missing makes the log unusable.
    """
    log = os.path.join(task, "model_devi.log")
    if not os.path.exists(log):
        return {}
    by_step, header, columns = {}, None, None
    with open(log, errors="ignore") as fp:
        for ln in fp:
            parts = ln.split()
            if not parts:
                continue
            if parts[0] == "Step":
                header = columns = [c.lower() for c in parts]
                continue
            if columns is None or "poteng" not in columns:
                continue
            try:
                row = [float(v) for v in parts]
                if len(row) < len(columns):
                    raise ValueError  # a truncated line
            except ValueError:
                columns = None  # the thermo block ended
                continue
            by_step[int(row[0])] = row
    if not by_step:
        return {}
    try:
        rows = np.array([by_step[int(s)] for s in steps], dtype=float)
    except KeyError:
        return {}
    return {name: rows[:, header.index(col)]
            for col, name in _LOG_THERMO.items() if col in header}


def _dump_forces(files):
    """(mean norm, largest norm) of the forces on every frame of the dump
    files (eV/A), or None when the dumps carry no force columns."""
    norms, maxima, block, fx = [], [], None, None

    def close():
        v = np.array(block, dtype=float)[:, fx:fx + 3]
        length = np.sqrt((v ** 2).sum(axis=1))
        norms.append(float(length.mean()))
        maxima.append(float(length.max()))

    for fn in files:
        with open(fn) as fp:
            for ln in fp:
                if ln.startswith("ITEM:"):
                    if block:
                        close()
                        block = None
                    if ln.startswith("ITEM: ATOMS"):
                        cols = ln.split()[2:]
                        if not {"fx", "fy", "fz"} <= set(cols):
                            return None
                        fx, block = cols.index("fx"), []
                    continue
                if block is not None:
                    block.append(ln.split())
    if block:
        close()
    return (np.array(norms), np.array(maxima)) if norms else None


def _dump_thermo(files):
    """Thermo quantities the dumps carry for every frame: {name: array} for
    the names in DUMP_THERMO whose column every frame has (see
    make_lammps_input), {} for dumps written without them. A frame's value is
    the one on its first atom line: LAMMPS repeats a thermo value on every
    atom of the frame."""
    found, n_frames = {}, 0
    for fn in files:
        with open(fn) as fp:
            for ln in fp:
                if not ln.startswith("ITEM: ATOMS"):
                    continue
                n_frames += 1
                cols = ln.split()[2:]
                first = fp.readline().split()
                for i, col in enumerate(cols):
                    if col.startswith("v_th_") and i < len(first):
                        found.setdefault(col[5:], []).append(float(first[i]))
    return {name: np.array(found[key], dtype=float)
            for key, name in DUMP_THERMO.items()
            if n_frames and len(found.get(key, [])) == n_frames}


def load_modd_frames(modd_task, type_map, magnetic=False, devi_range=None, skip=0,
                     model_quantities=True):
    """Load the frames of one model_devi task's trajectory as a system dict.

    source='modd'; origin is the task dir so selected frames can be turned
    into fp candidates (task, frame). Frames dumped before `skip` steps are
    left out. When devi_range=(lo, hi) is given, frames whose max_devi_f
    (from <task>/model_devi.out) falls outside [lo, hi] are dropped too.

    model_quantities adds what the exploration recorded for the frames: the
    model's potential energy per atom, the mean and the largest force norm of
    the frame, and its instantaneous temperature and pressure (LAMMPS metal
    units: K, bar), which the physical-quantity coverage is judged on. The
    dumps are the reference: an exploration made with the coverage on carries
    the thermo quantities in every frame (see DUMP_THERMO). For an older dump
    they come from the LAMMPS log instead, the forces always from the dump;
    each is None when the task does not provide it.
    """
    import dpdata

    files = trajectory_files(modd_task)
    if not files:
        return None
    steps, digest = trajectory_info(modd_task)
    if steps.size == 0:  # a run that crashed before its first dump
        return None
    # dpdata reads one dump file at a time
    parts = [dpdata.System(f, fmt="lammps/dump", type_map=type_map) for f in files]
    sys_ = parts[0]
    if len(parts) > 1:  # one dump file per snapshot
        sys_.data["coords"] = np.concatenate([s.data["coords"] for s in parts])
        sys_.data["cells"] = np.concatenate([s.data["cells"] for s in parts])
    n_frames = len(sys_)
    if steps.size != n_frames:
        raise RuntimeError(
            f"{modd_task}: {n_frames} frames but {steps.size} timesteps in the dumps"
        )
    devi = None
    out_f = os.path.join(modd_task, "model_devi.out")
    if os.path.exists(out_f):
        try:
            dv = np.atleast_2d(np.loadtxt(out_f))
            devi = dv[:, 2]  # max_devi_f column
        except (ValueError, IndexError):
            devi = None
    keep = np.arange(n_frames)
    if devi_range is not None and devi is not None and len(devi):
        if len(devi) >= n_frames:
            devi = devi[np.linspace(0, len(devi) - 1, n_frames).astype(int)]
        lo, hi = devi_range
        keep = keep[(devi >= lo) & (devi <= hi)]
    keep = keep[steps[keep] >= skip]
    if len(keep) == 0:
        return None
    thermo = {}
    force_norms = force_maxima = None
    if model_quantities:
        thermo = _dump_thermo(files)
        forces = _dump_forces(files)
        if forces is not None and forces[0].size == n_frames:
            force_norms, force_maxima = forces
        # the dump is the reference; a trajectory dumped before the thermo
        # columns existed falls back on the LAMMPS log
        if len(thermo) < len(DUMP_THERMO):
            logged = _log_thermo(modd_task, steps)
            thermo = {name: (thermo.get(name) if thermo.get(name) is not None
                             else logged.get(name)) for name in DUMP_THERMO.values()}
    temp, press = thermo.get("temp"), thermo.get("press")
    energies = thermo.get("energy")
    n_atoms = sys_.get_natoms()
    sys_ = sys_.sub_system(keep) if hasattr(sys_, "sub_system") else sys_[keep]
    return {
        "name": os.path.basename(modd_task),
        "path": modd_task,
        "type_map": list(type_map),
        "natoms": sys_.get_natoms(),
        "atom_types": np.array(sys_["atom_types"], dtype=int),
        "box": np.array(sys_["cells"]).reshape(len(sys_), 9),
        "coord": np.array(sys_["coords"]).reshape(len(sys_), -1),
        "energy": None,
        "force": None,
        "virial": None,
        "fparam": None,
        "aparam": None,
        "uparam": None,
        "magnetic": magnetic,
        "source": "modd",
        "origin": modd_task,
        "frame_idx": np.asarray(keep),  # frame number in the trajectory file
        "steps": steps[keep],
        "digest": digest,
        "max_devi_f": (np.asarray(devi)[keep] if devi is not None else None),
        "model_energy": (energies[keep] / n_atoms if energies is not None else None),
        "model_force_norm": (force_norms[keep] if force_norms is not None else None),
        # the largest force on an atom of every frame, from the same columns
        "model_force_max": (force_maxima[keep] if force_maxima is not None else None),
        # the frames' instantaneous thermo state, where the task provides it
        "frame_temp": (temp[keep] if temp is not None else None),
        "frame_press": (press[keep] if press is not None else None),
    }


def frame_fingerprint(box9, coord_flat, ndigits=FP_TOL):
    """Structure fingerprint for already-labeled subtraction / dedup."""
    h = hashlib.md5()
    h.update(np.asarray(box9, dtype=float).round(ndigits).tobytes())
    h.update(np.asarray(coord_flat, dtype=float).round(ndigits).tobytes())
    return h.hexdigest()


def system_fingerprints(system):
    n = system["coord"].shape[0]
    return {
        frame_fingerprint(system["box"][i], system["coord"][i]) for i in range(n)
    }


def _labels_for(system):
    """(energy, force_norms, virial_norms) or Nones for unlabeled systems."""
    if system["energy"] is None:
        return None, None, None
    n = system["coord"].shape[0]
    natoms = system["natoms"]
    force_norms = (
        np.linalg.norm(
            np.asarray(system["force"], dtype=float).reshape(n, natoms, 3), axis=2
        ).mean(axis=1)
        if system["force"] is not None
        else None
    )
    virial_norms = (
        np.abs(
            np.asarray(system["virial"], dtype=float).reshape(n, 3, 3).trace(axis1=1, axis2=2)
        )
        if system["virial"] is not None
        else None
    )
    return np.asarray(system["energy"], dtype=float).reshape(n), force_norms, virial_norms


def _sys_of_modd_task(modd_task):
    return int(os.path.basename(modd_task).split(".")[1])


def _infer_magnetic_from_name(sys_rel):
    """Best-effort magnetic annotation for init systems from directory names."""
    name = os.path.basename(os.path.normpath(sys_rel)).lower()
    return any(tag in name for tag in ("mag", "bcc", "hcp", "fcc"))


@functools.lru_cache(maxsize=None)
def exploration_task(task):
    """What an exploration task was asked for and how its run ended:
    {"temperature": target in K, "pressure": target in bar, "last_step": the
    step the run was to reach, "error": the first ERROR line of its LAMMPS
    log ('' when there is none)}; a missing file leaves its entries out."""
    info = {}
    job = os.path.join(task, "job.json")
    if os.path.exists(job):
        try:
            with open(job) as fp:
                data = json.load(fp)
            for key, name in (("temps", "temperature"), ("press", "pressure")):
                if key in data:
                    info[name] = float(data[key])
        except (OSError, ValueError, TypeError):
            pass
    inp = os.path.join(task, "input.lammps")
    if os.path.exists(inp):
        with open(inp, errors="ignore") as fp:
            for ln in fp:
                found = re.match(r"variable\s+NSTEPS\s+equal\s+(\d+)", ln)
                if found:
                    info["last_step"] = int(found.group(1))
                    break
    log_fn = os.path.join(task, "model_devi.log")
    if os.path.exists(log_fn):
        with open(log_fn, errors="ignore") as fp:
            info["error"] = next((ln.strip() for ln in fp if "ERROR" in ln), "")
    return info


def _group_conditions(systems, owner):
    """The (temperature, pressure) condition of every frame of one group.

    A condition is the pair of targets its exploration task asked for
    (job.json temps in K, press in bar); all frames of all tasks with the
    same pair share one label. Tasks that asked for neither are left at -1
    and take no part in the condition coverage; a task that asked for only
    one of the two (NVT: no pressure) has that one as its condition.
    Returns None when no task of the group carries a condition.
    `owner` maps every frame row to its system (see group_features).
    """
    targets = []
    for system in systems:
        info = exploration_task(system.get("origin") or "")
        temp, press = info.get("temperature"), info.get("pressure")
        if temp is None and press is None:
            targets.append(None)
        else:
            targets.append((
                None if temp is None else round(float(temp), 6),
                None if press is None else round(float(press), 6),
            ))
    if all(target is None for target in targets):
        return None
    index = {}
    labels = np.full(len(owner), -1, dtype=int)
    for si, target in enumerate(targets):
        if target is not None:
            labels[owner == si] = index.setdefault(target, len(index))
    return labels


def _atoms_closer_than(box9, coord_flat, cutoff):
    """Whether two atoms of a frame, periodic images included, are closer
    than cutoff."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    atoms = Atoms(numbers=np.ones(len(coord_flat) // 3, dtype=int),
                  positions=np.asarray(coord_flat, dtype=float).reshape(-1, 3),
                  cell=np.asarray(box9, dtype=float).reshape(3, 3), pbc=True)
    return neighbor_list("d", atoms, cutoff, self_interaction=False).size > 0


def frame_admissible(system, checks):
    """Which frames of a system the screening may judge on their physical
    quantities: the finite ones within the bounds set for the project
    (max_force, min_distance; see CHECK_DEFAULTS)."""
    ok = (np.isfinite(system["coord"]).all(axis=1)
          & np.isfinite(system["box"]).all(axis=1))
    for key in ("model_energy", "model_force_norm", "model_force_max",
                "frame_temp", "frame_press"):
        values = system.get(key)
        if values is not None:
            ok &= np.isfinite(values)
    largest = system.get("model_force_max")
    if largest is not None and checks["max_force"] > 0:
        ok &= largest <= checks["max_force"]
    if checks["min_distance"] > 0:
        for i in np.flatnonzero(ok):
            ok[i] = not _atoms_closer_than(system["box"][i], system["coord"][i],
                                           checks["min_distance"])
    return ok


def trajectory_flags(system, feats, checks):
    """What is unusual about an exploration trajectory, {flag: value}; {}
    when nothing is. Judged on what its task asked for and reached (see
    exploration_task) and on what the trajectory recorded (its frames after
    the skip):

    incomplete   it stopped before the step it was to reach (the last step)
    error        its LAMMPS log holds an ERROR line (the line)
    temperature  its median temperature is off its target by more than
                 runaway_temperature, in either direction (ratio to the target)
    pressure     its mean pressure is off its target by more than
                 pressure_offset of it, the target counted as at least
                 _PRESSURE_FLOOR GPa (the offset in GPa)
    energy_jump  the energy per atom jumped between two dumped frames by more
                 than energy_jump (the largest jump)
    transformed  the structure left where the trajectory started by more than
                 transform_ratio thermal radii (feats: its features; how far)

    The frames stay in the pool: they are what the model made of them.
    """
    task = exploration_task(system["origin"])
    flags = {}
    last = task.get("last_step")
    if last is not None and system["steps"][-1] < last:
        flags["incomplete"] = int(system["steps"][-1])
    if task.get("error"):
        flags["error"] = task["error"]
    temp, press = system.get("frame_temp"), system.get("frame_press")
    if temp is not None and task.get("temperature"):
        ratio = float(np.median(temp)) / task["temperature"]
        if not 1.0 / checks["runaway_temperature"] <= ratio <= checks["runaway_temperature"]:
            flags["temperature"] = round(ratio, 4)
    if press is not None and task.get("pressure") is not None:
        target = max(task["pressure"] / 1e4, _PRESSURE_FLOOR)
        offset = float(press.mean()) / 1e4 - task["pressure"] / 1e4  # GPa
        if abs(offset) > checks["pressure_offset"] * target:
            flags["pressure"] = round(offset, 3)
    energy = system.get("model_energy")
    if energy is not None and len(energy) > 1:
        jump = float(np.abs(np.diff(energy)).max())
        if jump > checks["energy_jump"]:
            flags["energy_jump"] = round(jump, 4)
    if feats is not None and len(feats) > 2:
        f = np.asarray(feats, dtype=np.float64)
        radius = float(np.median(np.linalg.norm(f - f.mean(axis=0), axis=1)))
        left = float(np.linalg.norm(f[-1] - f[0]))
        if radius > 0 and left / radius > checks["transform_ratio"]:
            flags["transformed"] = round(left / radius, 2)
    return flags


def expand_sys_idx(sys_idx):
    out = []
    for ii in sys_idx if isinstance(sys_idx, (list, tuple)) else [sys_idx]:
        if isinstance(ii, str) and ".." in ii:
            a, b = ii.split("..")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(ii)
    return out


def _load_modd(task, type_map, magnetic, devi_range, skip):
    return load_modd_frames(task, type_map, magnetic=magnetic, devi_range=devi_range, skip=skip)


def load_pool(jdata, iter_index, devi_range=None, skip=None):
    """Every frame the screening may see.

    Labeled frames (initial data, the fp data of earlier iterations) and the
    exploration frames of the current iteration. Frames dumped before `skip`
    steps (default: model_devi_skip of this iteration) are left out.
    """
    type_map = jdata["type_map"]
    magnetic_sys = set(expand_sys_idx(jdata.get("magnetic_sys_idx", [])))
    if skip is None:
        skip = screening_skip(jdata, iter_index)
    pool = []

    prefix = os.path.abspath(jdata["init_data_prefix"])
    for sys_rel in jdata["init_data_sys"]:
        # init systems carry the magnetic flag only through an optional
        # per-entry annotation; otherwise it is inferred from the name
        mag = (
            os.path.basename(os.path.normpath(sys_rel)) in jdata.get("magnetic_init_sys", [])
            or _infer_magnetic_from_name(sys_rel)
        )
        sysd = load_system(
            os.path.join(prefix, sys_rel), name=sys_rel, magnetic=mag, source="init"
        )
        if sysd is not None:
            pool.append(retypes_to_workflow(sysd, type_map))

    for ii in range(iter_index):
        fp_path = os.path.join(f"iter.{ii:06d}", "02.fp")
        for data_dir in sorted(glob.glob(os.path.join(fp_path, "data.*"))):
            sys_idx = int(os.path.basename(data_dir).split(".")[-1])
            mag = sys_idx in magnetic_sys
            # dpgen puts the system of the fp data in a directory of its formula
            # below data.<sys>; a system in data.<sys> itself is found as before
            paths = [data_dir] + sorted(p for p in glob.glob(os.path.join(data_dir, "*"))
                                        if os.path.isdir(p))
            for k, path in enumerate(paths):
                name = f"iter{ii}/{os.path.basename(data_dir)}"
                if k:
                    name += f"/{os.path.basename(path)}"
                sysd = load_system(path, name=name, magnetic=mag, source=f"iter{ii}")
                if sysd is not None:
                    pool.append(retypes_to_workflow(sysd, type_map))

    modd_path = os.path.join(f"iter.{iter_index:06d}", "01.model_devi")
    # one trajectory at a time, in worker processes when the job has them:
    # the same loader, the same order
    jobs = [(task, type_map, _sys_of_modd_task(task) in magnetic_sys, devi_range, skip)
            for task in sorted(glob.glob(os.path.join(modd_path, "task.*")))]
    for sysd in in_parallel(_load_modd, jobs):
        if sysd is not None:
            pool.append(sysd)
    return pool


def group_key(system):
    """Frames that can be merged: same atom count, same magnetic flag."""
    return (int(system["natoms"]), bool(system["magnetic"]))


def pool_groups(systems):
    """{group key: [systems]} in a stable order."""
    groups = {}
    for system in systems:
        groups.setdefault(group_key(system), []).append(system)
    return dict(sorted(groups.items()))


def group_label(key):
    natoms, magnetic = key
    return f"natoms={natoms}" + (" magnetic" if magnetic else "")


# ============================================================
# Features
# ============================================================

# atomic numbers of the elements the SOAP features can treat
_ATOMIC_NUMBER = {
    "H": 1, "C": 6, "O": 8, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "K": 19,
    "Ca": 20, "Ti": 22, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28,
    "Cu": 29, "Zn": 30, "Sr": 38, "Y": 39, "Zr": 40, "Ba": 56,
}
_SOAP_DEFAULTS = {"r_cut": 6.0, "n_max": 8, "l_max": 6}


def soap_settings(cfg, type_map):
    """Resolved SOAP settings for the type_map.

    Every type is mapped to its OWN atomic number: atom_types index
    type_map order, and a table sorted by Z would relabel species
    (Ca <-> O for type_map Ca/Mg/Si/O).
    """
    missing = [e for e in type_map if e not in _ATOMIC_NUMBER]
    if missing:
        raise ValueError(f"scout_select: no atomic number for types {missing}")
    user = cfg.get("soap") or {}
    s = {k: type(_SOAP_DEFAULTS[k])(user.get(k, _SOAP_DEFAULTS[k])) for k in _SOAP_DEFAULTS}
    s["species"] = [_ATOMIC_NUMBER[e] for e in type_map]
    s["key"] = "soap|%s|%s" % (
        ",".join(type_map),
        ",".join("%g" % s[k] for k in ("r_cut", "n_max", "l_max")),
    )
    return s


def _auto_n_jobs():
    """Threads of one feature job: the CPUs Slurm handed out, else a small local count."""
    for name in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        v = os.environ.get(name, "")
        if v.isdigit() and int(v) > 0:
            return max(1, min(32, int(v)))
    return max(1, min(8, os.cpu_count() or 1))


_ONE_THREAD = None


def _one_thread():
    """In a worker process: one BLAS thread, the work there is Python."""
    global _ONE_THREAD
    from threadpoolctl import threadpool_limits

    _ONE_THREAD = threadpool_limits(1)


def _call(job):
    function, args = job
    return function(*args)


def in_parallel(function, jobs, n_jobs=None):
    """function(*job) for every job, in the order of `jobs`.

    Inside a Slurm job (or with SCOUT_PARALLEL=1) and with several CPUs the
    jobs run in worker processes, as many as there are CPUs; otherwise one
    by one, as before. It is the same function either way, so the results
    are the same.
    """
    jobs = list(jobs)
    n_jobs = min(int(n_jobs or _auto_n_jobs()), len(jobs))
    if len(jobs) < 2 or n_jobs < 2 or not (
            os.environ.get("SLURM_JOB_ID") or os.environ.get("SCOUT_PARALLEL") == "1"):
        return [function(*job) for job in jobs]
    import multiprocessing

    with multiprocessing.get_context("fork").Pool(
            n_jobs, initializer=_one_thread) as pool:
        return pool.map(_call, [(function, job) for job in jobs],
                        chunksize=max(1, len(jobs) // (4 * n_jobs)))


def soap_features(system, settings, n_jobs=None):
    """SOAP fingerprint (average='outer', periodic) of every frame of a system dict."""
    from ase import Atoms
    from dscribe.descriptors import SOAP

    z_of_type = np.asarray(settings["species"], dtype=int)
    soap = SOAP(
        species=settings["species"], r_cut=settings["r_cut"], n_max=settings["n_max"],
        l_max=settings["l_max"], average="outer", periodic=True,
    )
    nf = system["coord"].shape[0]
    natoms = system["natoms"]
    numbers = z_of_type[np.asarray(system["atom_types"], dtype=int)]
    coord = np.asarray(system["coord"], dtype=float).reshape(nf, natoms, 3)
    box = np.asarray(system["box"], dtype=float).reshape(nf, 3, 3)
    frames = [
        Atoms(numbers=numbers, positions=coord[k], cell=box[k], pbc=True)
        for k in range(nf)
    ]
    return np.asarray(soap.create(frames, n_jobs=n_jobs or _auto_n_jobs()), dtype=np.float32)


def system_digest(system):
    """md5 of the frames of a system block: of the dump files for an
    exploration trajectory, of the coordinates and cells for labeled data."""
    if system.get("digest"):
        return system["digest"]
    digest = hashlib.md5()
    digest.update(np.ascontiguousarray(system["coord"], dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(system["box"], dtype=np.float64).tobytes())
    return digest.hexdigest()


def _feature_cache_file(cache_dir, block_id, settings, digest):
    """Cache file of one block's features.

    The key covers the block identity, every setting that changes the
    features (type_map, SOAP parameters, feature code revision) and the
    content of the block itself, so neither a changed setting nor a
    regenerated trajectory can reuse stale features.
    """
    token = "v4|" + settings["key"] + "|" + block_id + "|" + digest
    return os.path.join(cache_dir, f"soapfeat_{hashlib.md5(token.encode()).hexdigest()[:16]}.npy")


def _load_cached(fn, n_frames, at_least=False):
    """Cached feature block with `n_frames` rows (at least that many when
    `at_least`), or None."""
    if not fn or n_frames < 1 or not os.path.exists(fn):
        return None
    try:
        block = np.load(fn)
    except Exception:  # noqa: BLE001  truncated by an interrupted write
        return None
    if block.ndim != 2 or not np.isfinite(block).all():
        return None
    if block.shape[0] < n_frames or (not at_least and block.shape[0] != n_frames):
        return None
    return np.asarray(block, dtype=np.float32)


def _atomic_save(fn, block):
    """Write a feature block so that an interrupted job leaves no truncated file."""
    if not fn:
        return
    tmp = f"{fn}.tmp{os.getpid()}.npy"
    np.save(tmp, block)
    os.replace(tmp, fn)


def _cache_key_file(fn):
    return fn[:-len(".npy")] + ".key"


def _key_says(fn, digest, n_frames):
    """Whether the key next to a cache block says it holds `n_frames` frames
    computed for `digest`: then the block is there, without reading it. A
    block without a key was cached before there were keys: it has to be
    read to be known."""
    try:
        with open(_cache_key_file(fn)) as fp:
            key = json.load(fp)
    except (OSError, ValueError):
        return False
    return key.get("digest") == digest and key.get("frames") == int(n_frames) \
        and "kept" not in key


def _write_cache_key(fn, block_id, digest, n_frames, kept=None):
    """Say next to a cache block what it holds: the block id and the digest it
    was computed for, the number of frames of the block and, when the block
    was cut down by prune_feature_cache, the frames it still has."""
    key = {"block_id": block_id, "digest": digest, "frames": int(n_frames)}
    if kept is not None:
        key["kept"] = [int(i) for i in kept]
    path = _cache_key_file(fn)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fp:
        json.dump(key, fp)
    os.replace(tmp, path)


def _save_cached(fn, block, block_id, digest):
    _atomic_save(fn, block)
    if fn:
        _write_cache_key(fn, block_id, digest, len(block))


def cached_soap_features(block_id, system, settings, cache_dir, n_jobs=None):
    """(features, from_cache) of one system block.

    The features of an exploration trajectory are cached for the WHOLE
    trajectory and served by frame number. model_devi_skip leaves the first
    frames out of the screening; a cache written per screened part was
    replaced by every run with another skip, which then computed everything
    again. Labeled systems are cached as they are. A block cut down to its
    labeled frames (prune_feature_cache) has too few rows for a trajectory
    and is computed again.
    """
    trajectory = bool(system.get("origin")) and "frame_idx" in system
    digest = system_digest(system)
    fn = (_feature_cache_file(cache_dir, block_id, settings, digest)
          if cache_dir else None)
    block = _load_cached(fn, int(np.max(system["frame_idx"])) + 1 if trajectory
                         else system["coord"].shape[0], at_least=trajectory)
    from_cache = block is not None
    if block is None:
        source = (load_modd_frames(system["origin"], system["type_map"], model_quantities=False)
                  if trajectory else system)
        block = soap_features(source, settings, n_jobs)
        _save_cached(fn, block, block_id, digest)
    elif fn and not os.path.exists(_cache_key_file(fn)):
        _write_cache_key(fn, block_id, digest, len(block))  # cached before there were keys
    if trajectory:
        block = np.asarray(block, dtype=np.float32)[system["frame_idx"]]
    return block, from_cache


def prune_feature_cache(cache_dir, keep, max_iter):
    """Leave the features of the labeled frames only in the cache.

    The features of an exploration trajectory serve the screening of their
    iteration; afterwards only the frames that went to the fp stage are ever
    seen again, as labeled data of the following iterations. So the blocks of
    the trajectories of the iterations up to `max_iter` are cut down to the
    frames in `keep` ({block id: [frame numbers]}, the candidates of the
    iteration) and removed when none of their frames was kept; the cut blocks
    keep the numbers of their frames in their key. Labeled blocks (initial
    data, fp data of the iterations) stay: every screening reads them. A
    block without a key cannot be told from the rest and is removed; a
    missing block only costs computing its features again.

    An earlier exploration may have left a block under the same task path
    (its trajectories, archived, once were that task). The block of the
    present trajectory is the one with a row for every frame the candidates
    name; a block too short for them is the earlier one and is removed. An
    earlier block long enough for them cannot be told apart and is cut like
    the present one: a few rows that are never hit again.

    Returns the counts: blocks (seen), deleted, pruned, kept_frames,
    freed_bytes, without_key.
    """
    info = {"blocks": 0, "deleted": 0, "pruned": 0, "kept_frames": 0, "freed_bytes": 0,
            "without_key": 0}
    for fn in sorted(glob.glob(os.path.join(cache_dir or "", "soapfeat_*.npy"))):
        info["blocks"] += 1
        size = os.path.getsize(fn)
        try:
            with open(_cache_key_file(fn)) as fp:
                key = json.load(fp)
            block_id = str(key["block_id"])
        except (OSError, ValueError, KeyError):
            key = block_id = None
            info["without_key"] += 1
        iteration = re.match(r"iter\.(\d+)/", block_id or "")
        if (key is not None and block_id.startswith("labeled:")) or (
                iteration and int(iteration.group(1)) > max_iter):
            continue
        frames = sorted(set(keep.get(block_id, []))) if block_id else []
        if not frames:
            os.remove(fn)
            if key is not None:
                os.remove(_cache_key_file(fn))
            info["deleted"] += 1
            info["freed_bytes"] += size
            continue
        block = np.load(fn)
        if "kept" in key and key["kept"] != frames:
            continue  # cut down before, to other frames: nothing to take from
        if key.get("kept") == frames:
            continue  # cut down before, to the same frames
        if max(frames) >= len(block):
            # left by an earlier exploration at this path: none of these frames is in it
            os.remove(fn)
            os.remove(_cache_key_file(fn))
            info["deleted"] += 1
            info["freed_bytes"] += size
            continue
        kept_block = np.asarray(block, dtype=np.float32)[frames]
        _atomic_save(fn, kept_block)
        _write_cache_key(fn, block_id, key.get("digest"), key.get("frames", len(block)), kept=frames)
        info["pruned"] += 1
        info["kept_frames"] += len(frames)
        info["freed_bytes"] += size - os.path.getsize(fn)
    return info


def compute_descriptors(system, model_path):
    """Frame-mean DP descriptors from one committee model.

    Passes fparam/aparam/uparam when both the model and the data provide
    them (the deepmd-kit fork's DeepPot.eval accepts uparam).
    """
    import gc as _gc

    # must precede torch/CUDA initialization
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from deepmd.infer import DeepPot

    dp = DeepPot(model_path)
    # frozen/compressed models often carry a placeholder neighbor selection
    # (None or a huge value like [999999]); the nlist build then allocates
    # dense tensors and OOMs. Set an explicit physically-sized sel.
    de = getattr(dp, "deep_eval", dp)
    atypes = np.asarray(system["atom_types"], dtype=int)
    ntypes = int(atypes.max()) + 1 if atypes.size else 0
    cur_sel = getattr(de, "_sel", None)
    if ntypes and (
        cur_sel is None
        or (isinstance(cur_sel, (list, tuple)) and cur_sel and min(cur_sel) > 1024)
    ):
        de._sel = [256] * ntypes
    nframes = system["coord"].shape[0]
    coord = np.asarray(system["coord"], dtype=np.float64).reshape(nframes, -1, 3)
    box = np.asarray(system["box"], dtype=np.float64).reshape(nframes, 3, 3)

    def _prep(arr, dim, atomic=False):
        if arr is None:
            return None
        arr = np.asarray(arr, dtype=np.float64)
        if atomic:
            return arr.reshape(nframes, system["natoms"], -1)
        return arr.reshape(nframes, dim)

    fparam = _prep(system["fparam"], 1)
    aparam = _prep(system["aparam"], 1, atomic=True)
    uparam = system["uparam"]
    if uparam is not None:
        uparam = np.asarray(uparam, dtype=np.float64)
        if not (uparam.ndim == 2 and uparam.shape[1] == 1):  # else atomic mode
            uparam = uparam.reshape(nframes, system["natoms"])
    # chunked evaluation: feeding the whole pool at once builds a
    # frames x nnei neighbor tensor that OOMs even large GPUs
    chunk = max(1, int(os.environ.get("SCOUT_DESC_BATCH", "64")))
    desc_chunks = []
    n_chunk = 0
    import torch

    for s in range(0, nframes, chunk):
        e = min(s + chunk, nframes)
        kwargs = {}
        if fparam is not None and dp.get_dim_fparam() > 0:
            kwargs["fparam"] = fparam[s:e]
        if aparam is not None and dp.get_dim_aparam() > 0:
            kwargs["aparam"] = aparam[s:e]
        if getattr(dp, "get_dim_uparam", lambda: 0)() > 0 and uparam is not None:
            kwargs["uparam"] = uparam[s:e]
        with torch.no_grad():
            d = dp.eval_descriptor(coord[s:e], box[s:e], atypes, **kwargs)
        d = np.asarray(d)
        if d.ndim == 3:  # (nframes, natoms, dim)
            d = d.mean(axis=1)
        elif d.ndim == 2 and d.shape[0] == (e - s) * system["natoms"]:
            d = d.reshape(e - s, system["natoms"], -1).mean(axis=1)
        desc_chunks.append(d)
        n_chunk += 1
        # the pt_expt backend keeps CUDA workspace per eval call; release it
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        if n_chunk % 16 == 0 and s + chunk < nframes:
            del dp
            _gc.collect()
            dp = DeepPot(model_path)
    return np.concatenate(desc_chunks, axis=0)


def committee_models(iter_index, mdata):
    """Frozen models of the iteration; the compressed twins when they exist
    (the uncompressed pt2 AOTI kernel builds a dense neighbor list)."""
    suffix = mdata.get("model_suffix", ".pth")
    train = os.path.join(f"iter.{iter_index:06d}", "00.train")
    model_files = sorted(glob.glob(os.path.join(train, f"graph*{suffix}")))
    if not model_files:
        model_files = sorted(glob.glob(os.path.join(train, "graph*")))
    if not model_files:
        raise RuntimeError(f"scout_select: no frozen model found in {train}")
    compressed = [f for f in model_files if "-c." in os.path.basename(f)]
    return compressed or model_files


def _block_id(system):
    return system["origin"] if system.get("origin") else "labeled:" + system["path"]


def group_features(systems, feature, settings=None, model=None, cache_dir=None, n_jobs=None):
    """Features of the systems of one group, concatenated over their frames.

    Returns (features (n_frames, dim) float32, owner (system of every row),
    local (frame number inside that system)).
    """
    blocks, owner, local = [], [], []
    for si, system in enumerate(systems):
        if feature == "soap":
            block, _hit = cached_soap_features(
                _block_id(system), system, settings, cache_dir, n_jobs)
        else:
            block = np.asarray(compute_descriptors(system, model), dtype=np.float32)
        blocks.append(block)
        owner.append(np.full(block.shape[0], si, dtype=int))
        local.append(np.arange(block.shape[0]))
    if not blocks:
        return np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    return np.concatenate(blocks), np.concatenate(owner), np.concatenate(local)


# ============================================================
# Outside filter
# ============================================================


def _spacing(points):
    """Distance of every point to its nearest other point."""
    dist, _ = NearestNeighbors(n_neighbors=2).fit(points).kneighbors(points)
    return dist[:, 1]


def _ratio(d, spacing):
    """d / spacing, with spacing == 0 (exact duplicates in the base set):
    an exact duplicate is inside, anything else is not."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = d / spacing
    return np.where(spacing > 0, out, np.where(d <= 0, 0.0, np.inf))


def outside_mask(new_feats, ref_feats, ratio=1.0, n_pc=64):
    """True for every new frame that lies outside the reference frames.

    A new frame is inside when its distance to the nearest reference frame,
    divided by that reference frame's distance to its own nearest neighbour,
    is <= `ratio`. Distances are taken in an exact PCA embedding of reference
    and new frames. Fewer than two reference frames cannot span a region:
    everything counts as outside.
    """
    new_feats = np.asarray(new_feats)
    n_new = new_feats.shape[0]
    n_ref = 0 if ref_feats is None else np.asarray(ref_feats).shape[0]
    if n_new == 0:
        return np.zeros(0, dtype=bool)
    if n_ref < 2:
        return np.ones(n_new, dtype=bool)
    emb = exact_embedding(np.concatenate([ref_feats, new_feats]), n_pc)
    emb_ref, emb_new = emb[:n_ref], emb[n_ref:]
    best, d = pairwise_distances_argmin_min(emb_new, emb_ref)
    return ~(_ratio(d, _spacing(emb_ref)[best]) <= ratio)


# ============================================================
# Selection core
# ============================================================


def _fit_reference(features, metrics="legacy", grid_weighting="none"):
    """Reference of ONE pool's full feature set: scaler + exact PCA.

    metrics="legacy" (the default): PCA(2), and the coverage metrics keep
    the definitions of the first release (evaluate_metrics), so runs with
    existing parameters are unchanged. metrics="scout": SCOUT's definitions
    in as many PCs as explain enough variance (_fit_reference_scout).
    grid_weighting is how the scout grid coverage weighs a cell ("none":
    every occupied cell the same, the first definition; "frames": by the
    pool frames it holds); the legacy metrics have no such choice.
    In both cases "pcs_2d" is the PC1-PC2 embedding KMeans clusters in.
    """
    features = np.asarray(features, dtype=np.float64)
    if metrics == "scout":
        return _fit_reference_scout(features, grid_weighting)
    scaler = StandardScaler().fit(features)
    pca = _pca(features.shape[0], features.shape[1], 2).fit(scaler.transform(features))
    pcs = pca.transform(scaler.transform(features))
    if pcs.shape[1] < 2:  # fewer frames than dimensions: still two PC columns
        pcs = np.hstack([pcs, np.zeros((pcs.shape[0], 2 - pcs.shape[1]))])
    try:
        hull = ConvexHull(pcs)
    except Exception:  # noqa: BLE001  degenerate (<3 distinct points)
        hull = None
    return {"scaler": scaler, "pca": pca, "pcs": pcs, "hull": hull, "pcs_2d": pcs}


def _fit_reference_scout(features, grid_weighting="none"):
    """Reference of one pool for the scout metrics: scaler + exact PCA.

    "pcs" holds up to 10 PCs; the coverage metrics are taken in the first
    ones that explain enough variance (SCOUT's rule): PC1-PC2 when they
    explain at least 60%, else PC1-PC3 (PC1 for a one-column feature set).
    """
    scaler = StandardScaler().fit(features)
    pca = _pca(features.shape[0], features.shape[1], min(10, features.shape[1])).fit(
        scaler.transform(features)
    )
    pcs = pca.transform(scaler.transform(features))
    n_pc = pcs.shape[1]
    if n_pc == 1:
        dim = 1
    elif n_pc == 2 or np.cumsum(pca.explained_variance_ratio_)[1] >= _MIN_PC_VARIANCE:
        dim = 2
    else:
        dim = 3
    pcs_2d = pcs[:, :2]
    if n_pc == 1:  # KMeans needs a plane: the second PC is identically zero
        pcs_2d = np.hstack([pcs, np.zeros((pcs.shape[0], 1))])
    try:
        hull = ConvexHull(pcs[:, :dim])
    except Exception:  # noqa: BLE001  the pool does not span the space
        hull = None
    return {"scaler": scaler, "pca": pca, "pcs": pcs, "pcs_2d": pcs_2d, "dim": dim,
            "hull": hull, "metrics": "scout", "grid_weighting": grid_weighting}


def _project(ref, features):
    return ref["pca"].transform(ref["scaler"].transform(features))


def _hull_contains(hull, pts):
    """Boolean mask: pts inside the convex hull."""
    if hull is None:
        return np.ones(len(pts), dtype=bool)
    eq = hull.equations  # (nf, ndim+1): normals | offset, normals . x + offset <= 0
    return np.all(
        pts @ eq[:, :-1].T + eq[:, -1] <= 1e-9, axis=1
    )


def _grid_coverage(pcs_full, pcs_sel, ngrid=10):
    """Fraction of full-set occupied grid cells also occupied by selection."""
    lo = pcs_full.min(axis=0)
    hi = pcs_full.max(axis=0)
    rng_ = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    cells_full = set(
        map(
            tuple,
            np.floor((pcs_full - lo) / rng_ * ngrid).astype(int).tolist(),
        )
    )
    cells_sel = set(
        map(
            tuple,
            np.floor((pcs_sel - lo) / rng_ * ngrid).astype(int).tolist(),
        )
    )
    if not cells_full:
        return 1.0
    return len(cells_full & cells_sel) / len(cells_full)


def _kde_js(pcs_full, pcs_sel, ngrid=20):
    """JS divergence between 2D histograms of full and selected PC points."""
    lo = pcs_full.min(axis=0)
    hi = pcs_full.max(axis=0)
    rng_ = np.where(hi - lo < 1e-12, 1.0, hi - lo)

    def _hist(pcs):
        idx = np.floor((pcs - lo) / rng_ * ngrid).astype(int)
        idx = np.clip(idx, 0, ngrid - 1)
        flat = idx[:, 0] * ngrid + idx[:, 1]
        return np.bincount(flat, minlength=ngrid * ngrid).astype(float)

    p = _hist(pcs_full) + 1e-12
    q = _hist(pcs_sel) + 1e-12
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return 0.5 * (kl_pm + kl_qm)


def _scout_n_bins(n_pool):
    """Grid cells per axis of the scout grid coverage.

    The grid follows the size of the pool (Sturges' rule, at least 10
    cells: a small pool cannot fill a finer one): 10 up to 512 frames,
    15 for about 14,000 frames, 19 for about 200,000.
    """
    return max(_GRID_BINS_MIN, int(np.ceil(1 + np.log2(n_pool))))


def _scout_hull_coverage(pcs_full, pcs_sel, pool_hull):
    """Fraction of the pool frames inside the convex hull of the selection.

    None when no hull applies (the pool does not span the space, or fewer
    than dim + 1 frames are selected), 0 when the selection itself is
    degenerate.
    """
    dim = pcs_full.shape[1]
    if pool_hull is None or len(pcs_sel) < dim + 1:
        return None
    if len(pcs_sel) == len(pcs_full):
        return 1.0  # the selection is the pool: its hull is the pool's
    try:
        hull = ConvexHull(pcs_sel)
    except Exception:  # noqa: BLE001  collinear selection
        return 0.0
    # vertices of a near-full selection sit at ~1e-15 from their own hull faces
    eps = 1e-7 * max(1.0, float(np.abs(pcs_full).max()))
    inside = np.all(pcs_full @ hull.equations[:, :dim].T + hull.equations[:, dim] <= eps,
                    axis=1)
    return float(inside.mean())


def _scout_pool_grid(ref):
    """The coverage quantities that depend on the pool only, kept in `ref`.

    Grid edges and occupied cells of the pool for the grid coverage (as many
    cells per axis as _scout_n_bins gives), and the grid on which the KDE of
    the pool and of a selection are compared, with its spacing (the pool's
    KDE is kept per bandwidth, see _scout_kde_js).
    """
    if "grid_cache" in ref:
        return ref["grid_cache"]
    dim = ref["dim"]
    pcs = ref["pcs"][:, :dim]
    lo = pcs.min(axis=0)
    hi = pcs.max(axis=0)
    hi = np.where(hi - lo < 1e-12, lo + 1e-9, hi)  # a degenerate axis still needs a bin
    n_bins = _scout_n_bins(len(ref["pcs"]))
    edges = [np.linspace(lo[i], hi[i], n_bins + 1) for i in range(dim)]
    full_hist, _ = np.histogramdd(pcs, bins=edges)
    mesh = np.meshgrid(*[np.linspace(lo[i], hi[i], _KDE_GRID[dim]) for i in range(dim)],
                       indexing="ij")
    ref["grid_cache"] = {
        "edges": edges,
        "full_hist": full_hist,
        "full_occupied": max(int((full_hist > 0).sum()), 1),
        "grid_pts": np.column_stack([m.ravel() for m in mesh]),
        # a kernel narrower than this samples the density at isolated points
        "grid_spacing": float(np.mean((hi - lo) / (_KDE_GRID[dim] - 1))),
        "dens_full": {},  # bandwidth -> normalized KDE of the pool on the grid
    }
    return ref["grid_cache"]


def _scout_grid_coverage(cache, pcs_sel, weighting="none"):
    """The share of the pool's occupied grid cells that hold a selected
    frame. weighting="frames": the share of the pool's frames that lie in
    them, a cell counting the frames it holds instead of 1 -- a cell that a
    few far-out frames occupy on their own then weighs what they weigh."""
    sel_hist, _ = np.histogramdd(pcs_sel, bins=cache["edges"])
    covered = (cache["full_hist"] > 0) & (sel_hist > 0)
    if weighting == "frames":
        held = cache["full_hist"].sum()
        return float(cache["full_hist"][covered].sum() / held) if held > 0 else 0.0
    return float(covered.sum()) / cache["full_occupied"]


def _scout_kde_bandwidth(n_sel, dim, grid_spacing):
    """Bandwidth of both KDEs: Scott's for a sample of n_sel frames, at least
    the spacing of the evaluation grid."""
    return max(float(n_sel) ** (-1.0 / (dim + 4)), grid_spacing)


def _scout_kde_js(ref, pcs_full, pcs_sel):
    """Jensen-Shannon divergence (0..1) between the KDE of the pool and that of the selection.

    Both densities are Gaussians with one bandwidth, so that a selection
    distributed like the pool gives 0 whatever the sizes: Scott's for the
    number of selected frames, or the spacing of the evaluation grid when
    that is wider. A kernel narrower than the grid spacing samples the
    density at isolated points, and the noise of a small sample passed for a
    difference: in the pool of this project 3000 frames taken at random gave
    0.19 with Scott's bandwidth (0.26 against a spacing of 3.2) and 0.002
    from the grid spacing on.
    """
    if len(pcs_sel) == len(pcs_full):
        return 0.0  # the selection is the pool
    cache = _scout_pool_grid(ref)
    bandwidth = _scout_kde_bandwidth(len(pcs_sel), pcs_full.shape[1], cache["grid_spacing"])

    def density(points):
        dens = np.exp(KernelDensity(bandwidth=bandwidth, kernel="gaussian").fit(points)
                      .score_samples(cache["grid_pts"]))
        return dens / dens.sum()

    # the pool's density is the same for every selection of a given size
    if bandwidth not in cache["dens_full"]:
        cache["dens_full"][bandwidth] = density(pcs_full)
    p = cache["dens_full"][bandwidth] + 1e-12
    q = density(pcs_sel) + 1e-12
    m = 0.5 * (p + q)
    return float(min(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))
                     / np.log(2), 1.0))


def _scout_metrics(ref, pcs_sel):
    """SCOUT's coverage metrics of a selection, in the pool's first PCs."""
    dim = ref["dim"]
    pcs_full, pcs_sel = ref["pcs"][:, :dim], pcs_sel[:, :dim]
    cache = _scout_pool_grid(ref)
    return {
        "hull_coverage": _scout_hull_coverage(pcs_full, pcs_sel, ref["hull"]),
        "grid_coverage": _scout_grid_coverage(cache, pcs_sel, ref.get("grid_weighting", "none")),
        "kde_js": _scout_kde_js(ref, pcs_full, pcs_sel),
    }


def _round_metrics(metrics, ndigits):
    """Metrics rounded for the log and the report; None stays None."""
    return {k: None if v is None else round(float(v), ndigits)
            for k, v in metrics.items()}


def _shown_metrics(metrics, thresholds, passed):
    """The metrics of a line that comes with the verdict `passed`: rounded to
    3 digits, or to more (up to 6) where rounding to fewer would put a value
    on the other side of its bound than the verdict has it. A grid coverage
    of 0.4996 against 0.5 then reads "0.4996 ≥ 0.5" next to fail, not 0.5."""
    for ndigits in (3, 4, 5, 6):
        shown = _round_metrics(metrics, ndigits)
        if check_thresholds(shown, thresholds) == passed:
            break
    return shown


def evaluate_metrics(sel_idx, ref, features, energy, force_norms, virial_norms,
                     cond=None):
    """Metrics for a candidate subset against the pool reference.

    Descriptor-space metrics in the definitions the reference was fitted
    for (see _fit_reference); physical metrics only when the pool carries
    labels (unlabeled exploration frames are judged by diversity alone).
    cond holds the (T, P) condition of every frame (int labels, -1 for a
    frame whose task asked for none): pt_coverage is the share of the pool's
    conditions that hold a selected frame.
    """
    metrics = {}
    pcs_sel = _project(ref, np.asarray(features, dtype=float)[sel_idx])
    if ref.get("metrics") == "scout":
        metrics.update(_scout_metrics(ref, pcs_sel))
    else:
        pcs_full = ref["pcs"]
        metrics["hull_coverage"] = (
            float(_hull_contains(ref["hull"], pcs_sel).mean())
            if ref["hull"] is not None
            else 1.0
        )
        metrics["grid_coverage"] = _grid_coverage(pcs_full, pcs_sel)
        metrics["kde_js"] = float(_kde_js(pcs_full, pcs_sel))
    # from a single frame on: a selection shrunk to one frame must not slip
    # past the physical thresholds
    if energy is not None and len(sel_idx) >= 1:
        e_full = np.asarray(energy, dtype=float)
        e_sel = e_full[sel_idx]
        rng_ = e_full.max() - e_full.min()
        metrics["energy_wasserstein"] = (
            wasserstein_distance(e_full, e_sel) / rng_ if rng_ > 1e-12 else 0.0
        )
        if force_norms is not None:
            f_full = np.asarray(force_norms, dtype=float)
            f_sel = f_full[sel_idx]
            frng = f_full.mean() if f_full.mean() > 1e-12 else 1.0
            metrics["force_wasserstein"] = wasserstein_distance(f_full, f_sel) / frng
        if virial_norms is not None:
            v_full = np.asarray(virial_norms, dtype=float)
            v_sel = v_full[sel_idx]
            vrng = v_full.mean() if v_full.mean() > 1e-12 else 1.0
            metrics["virial_wasserstein"] = wasserstein_distance(v_full, v_sel) / vrng
    # the exploration's (T, P) conditions: judged together, as the share of
    # the pool's conditions that hold a selected frame; the two marginal
    # distributions cannot tell a missing (T, P) combination
    if cond is not None and len(sel_idx) >= 1:
        c_full = np.asarray(cond, dtype=int)
        pool_conds = np.unique(c_full[c_full >= 0])
        if pool_conds.size:
            c_sel = c_full[np.asarray(sel_idx, dtype=int)]
            hit = np.unique(c_sel[c_sel >= 0])
            metrics["pt_coverage"] = float(
                np.intersect1d(pool_conds, hit).size) / pool_conds.size
    return metrics


# the metrics that have to stay below their threshold; the others (the
# coverages) have to reach it
_UPPER_BOUND = ("kde_js", "energy_wasserstein", "force_wasserstein",
                "virial_wasserstein")


def check_thresholds(metrics, thresholds):
    for key, bound in thresholds.items():
        val = metrics.get(key)
        if val is None:
            continue
        if key in _UPPER_BOUND:
            if val > bound:
                return False
        else:  # coverage-type: bigger is better
            if val < bound:
                return False
    return True


def format_metrics(metrics, thresholds=None):
    """The metrics of one line: {'hull_coverage': 0.98 ≥ 0.85, 'kde_js': 0.016 ≤ 0.3},
    every value followed by the bound it has to satisfy (≥ for the coverages,
    ≤ for the rest); the values alone without thresholds."""
    parts = []
    for key, val in metrics.items():
        bound = (thresholds or {}).get(key)
        if bound is None:
            parts.append(f"'{key}': {val}")
        else:
            parts.append(f"'{key}': {val} {'≤' if key in _UPPER_BOUND else '≥'} {bound:g}")
    return "{" + ", ".join(parts) + "}"


def select_frames(features, n_select, method="pca-kmeans", seed=42, embedding=None):
    """Row indices of `n_select` representative frames of `features` (n, d).

    `embedding`: an exact PCA(2) embedding of the same frames in the same
    order; computed when not given.
    """
    n = features.shape[0]
    if n_select >= n:
        return np.arange(n)
    if method == "fps":
        feats = _pca(n, features.shape[1], min(50, features.shape[1]), seed).fit_transform(
            StandardScaler().fit_transform(np.asarray(features, dtype=float))
        )
        idx = [0]
        dmin = np.linalg.norm(feats - feats[0], axis=1)
        for _ in range(n_select - 1):
            far = int(np.argmax(dmin))
            idx.append(far)
            dmin = np.minimum(dmin, np.linalg.norm(feats - feats[far], axis=1))
        return np.array(sorted(idx))
    # default: pca-kmeans, nearest-to-centroid per cluster
    if embedding is None:
        embedding = _pca(n, features.shape[1], 2, seed).fit_transform(
            StandardScaler().fit_transform(np.asarray(features, dtype=float))
        )
    pcs = np.asarray(embedding, dtype=float)
    k = min(n_select, len(np.unique(pcs.round(6), axis=0)))
    # one thread: with several OpenMP threads the centre updates are summed
    # in a thread-dependent order and the partition changes with the thread
    # count (measured on a bit-identical embedding). Single-threaded k-means
    # is deterministic and, at this size, no slower.
    with threadpool_limits(limits=1):
        labels = KMeans(
            n_clusters=k, random_state=seed, n_init=10 if k <= _MANY_CLUSTERS else 1
        ).fit_predict(pcs)
    chosen = []
    for c in range(k):
        members = np.where(labels == c)[0]
        center = pcs[members].mean(axis=0)
        chosen.append(int(members[np.argmin(np.linalg.norm(pcs[members] - center, axis=1))]))
    while len(chosen) < n_select:  # degenerate clusters
        rest = [i for i in range(n) if i not in chosen]
        if not rest:
            break
        chosen.append(rest[0])
    return np.array(sorted(set(chosen))[:n_select])


# The search for the smallest share of the pool that passes the thresholds.
# Coarse levels first, 1% and then 20/40/60/80% (100% when even 80% fails);
# between two neighbouring levels of different outcome the interval is
# quartered, again and again, until it is narrower than the tolerance (1%).
# When 1% passes the search goes on between the floor of 0.1% and 1%, quartered
# until narrower than 0.1%.
_COARSE_LEVELS = (0.01, 0.2, 0.4, 0.6, 0.8, 1.0)
_FLOOR = 0.001
_FINE_WIDTH = 0.001


def _quarter_points(lo, hi):
    """The three interior quarter points of the fraction interval (lo, hi)."""
    width = (hi - lo) / 4.0
    return [round(lo + width * k, 6) for k in (1, 2, 3)]


def _percent(frac):
    return f"{100 * frac:.4g}%"


def select_minimal_subset(features, ref, thresholds, energy=None, force_norms=None,
                          virial_norms=None, tolerance=1.0, method="pca-kmeans",
                          seed=42, min_select=1, cond=None,
                          strata_physical=None, n_strata=_PHYSICAL_STRATA):
    """The smallest share of the pool whose selection passes the thresholds.

    The levels 1%, 20%, 40%, 60%, 80% (and 100% when even 80% fails) are
    tried in that order. Between the largest level that fails and the
    smallest that passes, the interval is quartered and the three new points
    tried from the bottom, until the interval is narrower than `tolerance`.
    When 1% passes, the search moves on below it: 0.1% (the floor) is
    tried, and when that fails the interval between 0.1% and 1% is quartered
    the same way until narrower than 0.1%. The result is the selection of
    the smallest passing share that was tried. Returns (selected_idx sorted,
    trajectory [(fraction, metrics, passed)]).

    strata_physical ({energy, force_norm, temp, press}, in the row order of
    `features`) makes every trial pick its frames as the kmeans methods do,
    stratified by these quantities; without it a trial is a KMeans on the
    PC plane that keeps the frame nearest to every cluster centre, which can
    stay far off the pool's energies, forces and (T, P) conditions whatever
    its size. `cond` holds the (T, P) condition of every frame (see
    evaluate_metrics).

    Parameters
    ----------
    tolerance : float
        Width in percent at which the quartering of an interval stops
        (default 1.0 like select_configs, at least 1%).
    """
    n = features.shape[0]
    if n <= min_select:
        idx = np.arange(n)
        m = evaluate_metrics(idx, ref, features, energy, force_norms, virial_norms,
                             cond)
        return idx, [(1.0, m, check_thresholds(m, thresholds))]

    def _n_sel(frac):
        return min(n, max(min_select, int(np.ceil(frac * n))))

    tried = {}  # frames selected -> (idx, metrics, passed)

    def _try(frac):
        n_sel = _n_sel(frac)
        if n_sel not in tried:
            t_try = time.time()
            if strata_physical:
                idx = np.asarray(kmeans_representatives(
                    [features], n_sel, seed=seed, physical=strata_physical,
                    n_strata=n_strata, embedding=ref["pcs_2d"]))
            else:
                idx = select_frames(features, n_sel, method=method, seed=seed,
                                    embedding=ref["pcs_2d"])
            m = evaluate_metrics(idx, ref, features, energy, force_norms, virial_norms,
                                 cond)
            ok = check_thresholds(m, thresholds)
            log.info("scout_select: %s -> %6d frames %s %s (%.0fs)", _percent(frac), len(idx),
                     "pass" if ok else "fail",
                     format_metrics(_shown_metrics(m, thresholds, ok), thresholds),
                     time.time() - t_try)
            tried[n_sel] = (idx, m, ok)
        return tried[n_sel]

    traj = []

    def _visit(frac):
        idx, m, ok = _try(frac)
        traj.append((frac, m, ok))

    def _narrow(lo, hi, width):
        """lo fails and hi passes: quarter the interval until it is narrower
        than `width`; returns the smallest passing share that was tried."""
        while hi - lo >= width:
            points = _quarter_points(lo, hi)
            new_lo = lo
            for q in points:
                _visit(q)
                if tried[_n_sel(q)][2]:
                    hi = q
                    break
                new_lo = q
            else:
                new_lo = points[-1]
            lo = new_lo
        return hi

    passed = None
    failed = None
    for frac in _COARSE_LEVELS:
        _visit(frac)
        if tried[_n_sel(frac)][2]:
            passed = frac
            break
        failed = frac
    if passed is None:
        return np.arange(n), traj  # nothing passed: keep everything

    width = max(tolerance / 100.0, _FINE_WIDTH)
    if passed == _COARSE_LEVELS[0]:  # 1% passes: on down to the floor
        _visit(_FLOOR)
        passed = (_FLOOR if tried[_n_sel(_FLOOR)][2]
                  else _narrow(_FLOOR, passed, _FINE_WIDTH))
    else:
        passed = _narrow(failed, passed, width)
    return tried[_n_sel(passed)][0], traj


def _physical_strata(values, n_strata, seed):
    """(stratum of every frame, number of strata): KMeans on the standardized
    physical quantities (the columns of `values`, the model's)."""
    values = np.asarray(values, dtype=np.float64)
    spread = values.std(axis=0)
    z = (values - values.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    n_c = min(int(n_strata), len(np.unique(z.round(6), axis=0)))
    if n_c < 2:
        return np.zeros(len(z), dtype=int), 1
    with threadpool_limits(limits=1):  # deterministic, see select_frames
        return KMeans(n_clusters=n_c, random_state=seed, n_init=4).fit_predict(z), n_c


def kmeans_representatives(feature_blocks, n_clusters, seed=42, return_embedding=False,
                           physical=None, n_strata=_PHYSICAL_STRATA, embedding=None):
    """Global indices (into the concatenated blocks) of one frame per cluster.

    StandardScaler -> exact PCA(2) -> KMeans. The embedding is computed in
    float64 and rounded to float32 and KMeans runs on one thread, so the
    result depends neither on BLAS threading nor on the column order of the
    features. With sklearn's default randomized solver the embedding changes
    slightly from run to run and k-means ends in a different local optimum.

    With `physical` (the exploration's quantities of the frames, in the row
    order of the blocks: {"energy", "force_norm", "temp", "press", as far as
    present}) the pool is stratified first: KMeans on the standardized
    values cuts it into `n_strata` strata, every stratum gets a share of the
    clusters proportional to its size (at least one), and the share is picked
    inside the stratum by KMeans on the embedding. The representatives then
    spread over the energies, forces, temperatures and pressures as the pool
    does. Clustering in one space that holds both does the opposite
    (measured): KMeans spreads its centres uniformly, and the energies and
    forces of a pool are far from uniform.

    return_embedding adds the (n_frames, 2) embedding used for the clustering;
    `embedding` is that embedding when the caller already has it (the search
    of the representative methods works on one).
    """
    lengths = [np.asarray(block).shape[0] for block in feature_blocks]
    n_total = int(sum(lengths))
    n_c = min(int(n_clusters), n_total)
    if n_c < 1:
        return ([], None) if return_embedding else []
    X = None if embedding is not None else np.concatenate(
        [np.asarray(block, dtype=np.float32) for block in feature_blocks], axis=0
    )
    emb = (np.asarray(embedding, dtype=np.float32) if embedding is not None
           else exact_embedding(X, 2, seed).astype(np.float32))
    del X  # the features are not used once the embedding is there
    picked = []
    if physical is None:
        with threadpool_limits(limits=1):  # deterministic, see select_frames
            km = KMeans(n_clusters=n_c, random_state=seed, n_init=4).fit(emb)
        for ci, center in enumerate(km.cluster_centers_):
            idx = np.flatnonzero(km.labels_ == ci)
            if idx.size == 0:
                continue
            picked.append(int(idx[((emb[idx] - center) ** 2).sum(axis=1).argmin()]))
    else:
        columns = [physical[k] for k in ("energy", "force_norm", "temp", "press")
                   if physical.get(k) is not None]
        strata, n_strata = _physical_strata(np.column_stack(columns), n_strata, seed)
        sizes = np.bincount(strata, minlength=n_strata).tolist()
        for si, share in enumerate(allocate_clusters(n_c, sizes)):
            idx = np.flatnonzero(strata == si)
            if share > 0 and idx.size:
                inside = select_frames(emb[idx], min(share, idx.size), seed=seed,
                                       embedding=emb[idx])
                picked.extend(int(idx[i]) for i in inside)
    return (picked, emb) if return_embedding else picked


def allocate_clusters(total, sizes):
    """Split `total` clusters over the pools in proportion to `sizes`.

    Every pool with frames keeps at least one cluster (as long as there are
    enough), no pool gets more clusters than frames, and the rest is shared
    proportionally with the largest remainder first.
    """
    total = int(total)
    sizes = [int(s) for s in sizes]
    quotas = [int(s > 0) for s in sizes]
    if sum(quotas) >= total:  # fewer clusters than pools: the largest pools first
        quotas = [0] * len(sizes)
        for i in sorted(range(len(sizes)), key=lambda i: sizes[i], reverse=True)[:total]:
            quotas[i] = 1
        return quotas
    left = total - sum(quotas)
    while left > 0:
        active = [i for i in range(len(sizes)) if quotas[i] < sizes[i]]
        if not active:
            break
        weight = sum(sizes[i] for i in active)
        share = {i: left * sizes[i] / weight for i in active}
        give = {i: min(int(np.floor(share[i])), sizes[i] - quotas[i]) for i in active}
        if sum(give.values()) == 0:
            for i in sorted(active, key=lambda i: share[i], reverse=True)[:left]:
                quotas[i] += 1
                left -= 1
            break
        for i in active:
            quotas[i] += give[i]
            left -= give[i]
    return quotas


# ============================================================
# Orchestration
# ============================================================


def _cell_ids(cache, pcs):
    """The grid cell of every point, one integer per point, the cells counted
    as the grid coverage counts them (np.histogramdd on the pool's edges)."""
    ids = np.zeros(len(pcs), dtype=np.int64)
    for axis, edges in enumerate(cache["edges"]):
        n = len(edges) - 1
        ids = ids * n + np.clip(np.searchsorted(edges, pcs[:, axis], side="right") - 1, 0, n - 1)
    return ids


def _pool_cells(ref):
    """The pool as the coverage metrics see it: its points (the PCs they are
    judged in), the grid cell of every pool frame and the number of cells,
    for either definition of the metrics (scout: the pool's own grid; legacy:
    PC1-PC2 and a 10 x 10 grid)."""
    if ref.get("metrics") == "scout":
        cache = _scout_pool_grid(ref)
        pcs = ref["pcs"][:, :ref["dim"]]
    else:
        pcs = np.asarray(ref["pcs"], dtype=float)
        lo, hi = pcs.min(axis=0), pcs.max(axis=0)
        hi = np.where(hi - lo < 1e-12, lo + 1e-9, hi)
        cache = {"edges": [np.linspace(lo[a], hi[a], 11) for a in range(pcs.shape[1])]}
    n_cells = int(np.prod([len(e) - 1 for e in cache["edges"]]))
    return pcs, _cell_ids(cache, pcs), n_cells


def budget_select(ref, X, cand, physical, n_select, seed=42, cond=None):
    """`n_select` of the candidate frames: those that reproduce the pool best.

    Called when the screening selected more candidates than go to the fp
    stage. The candidates already pass the thresholds; the subset keeps every
    metric as good as a subset can be:

    - grid coverage: every occupied grid cell of the pool that has a
      candidate gets one, the candidate nearest to the centre of the pool
      frames of that cell (when there is no room for every cell, the cells
      with more pool frames come first);
    - (T, P) conditions: one candidate for every condition that has one, the
      candidate nearest to the condition's centre in the joint space (when
      there is no room for all, the conditions holding more pool frames
      first): the temperature-pressure coverage of the candidates survives
      the cut;
    - hull coverage: the candidates on the convex hull of the candidates, so
      the subset spans what the candidates span. They are rare in the pool
      by nature and all of them go in: with many of them they weigh more in
      the subset than in the pool, which is the price of the hull;
    - the distributions, on the PC plane and in energy, force, temperature
      and pressure: the rest of the budget is a systematic sample of the
      other candidates on an order stratified by grid cell and physical
      stratum, at random inside a stratum.

    `cand` holds the candidates as row numbers of `X`, the features of the
    pool; `physical` holds the pool's quantities in the same row order;
    `cond` holds the (T, P) condition of every pool frame (see
    evaluate_metrics), None when the tasks carry none.
    Returns the positions in `cand` of the rows to keep, in the order they
    were taken.
    """
    n_select = int(n_select)
    cand = np.asarray(cand, dtype=int)
    if len(cand) <= n_select:
        return cand
    full, cell_full, n_cells = _pool_cells(ref)
    columns = [full] + [np.asarray(physical[k], dtype=float)[:, None]
                        for k in ("energy", "force_norm", "temp", "press")
                        if physical.get(k) is not None]
    z = np.hstack(columns)
    spread = z.std(axis=0)
    z = (z - z.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    pts = full[cand]
    joint = z[cand]
    cell_cand = cell_full[cand]
    # 1. the grid: a candidate for every cell that has one
    counts = np.bincount(cell_full, minlength=n_cells)
    centre = np.vstack([np.divide(np.bincount(cell_full, weights=z[:, a], minlength=n_cells),
                                  counts, out=np.zeros(n_cells), where=counts > 0)
                        for a in range(z.shape[1])]).T
    by_cell = np.argsort(cell_cand, kind="stable")
    cells, starts = np.unique(cell_cand[by_cell], return_index=True)
    grid = []
    for cell, start, stop in zip(cells, starts, list(starts[1:]) + [len(by_cell)]):
        members = by_cell[start:stop]
        grid.append((int(counts[cell]), int(members[
            np.argmin(((joint[members] - centre[cell]) ** 2).sum(axis=1))])))
    grid.sort(key=lambda pick: (-pick[0], pick[1]))  # the cells with more pool frames first
    order = [pick[1] for pick in grid]
    # 2. the (T, P) conditions: one candidate for every condition that has one
    if cond is not None:
        c_full = np.asarray(cond, dtype=int)
        c_cand = c_full[cand]
        present = np.unique(c_cand[c_cand >= 0])
        present = sorted(
            (int(c) for c in present),
            key=lambda c: (-int((c_full == c).sum()), c))
        taken = set(order)
        for ci in present:
            members = np.flatnonzero(c_cand == ci)
            members = members[[int(i) not in taken for i in members]]
            if not members.size:
                continue
            center = z[c_full == ci].mean(axis=0)
            pick = int(members[np.argmin(((joint[members] - center) ** 2).sum(axis=1))])
            order.append(pick)
            taken.add(pick)
    # 3. the hull: the candidates that span the candidates
    try:
        hull = ConvexHull(pts)
    except Exception:  # noqa: BLE001  collinear candidates
        hull = None
    taken = set(order)
    if hull is not None:
        order.extend(int(i) for i in hull.vertices if int(i) not in taken)
    del order[n_select:]  # more cells and vertices than room: the grid came first
    if len(order) == n_select:
        return np.array(order, dtype=int)
    del order[n_select:]  # more cells and vertices than room: the grid came first
    if len(order) == n_select:
        return np.array(order, dtype=int)
    # 4. the distributions: a systematic sample on an order stratified by grid
    #    cell and physical stratum. Every stratum gets picks in proportion to
    #    its size, and inside a stratum the picks are a random sample: the
    #    frame nearest to the centre of its cluster would not do, it is
    #    biased wherever the pool is dense at one side of the cluster.
    rest = np.setdiff1d(np.arange(len(cand)), np.array(order, dtype=int))
    quota = n_select - len(order)
    columns = [np.asarray(physical[k], dtype=float)[cand]
               for k in ("energy", "force_norm", "temp", "press") if physical.get(k) is not None]
    if columns:
        strata, n_strata = _physical_strata(np.column_stack(columns), _PHYSICAL_STRATA, seed)
    else:
        strata, n_strata = np.zeros(len(cand), dtype=int), 1
    key = np.random.default_rng(seed).random(len(cand))
    stratified = (cell_cand * n_strata + strata)[rest]
    ordered = rest[np.lexsort((key[rest], stratified))]
    take = ordered[np.unique(np.linspace(0, len(ordered) - 1, quota).round().astype(int))]
    order.extend(int(i) for i in take)
    return np.array(order, dtype=int)


def scout_select_fp_candidates(iter_index, jdata, mdata):
    """Candidates of one iteration: [(task, frame, sys_idx, ...)], report.

    The pool is screened group by group (same atom count, same magnetic
    flag), each group pooling its reference and its new frames; see the
    module docstring for the two steps. Returns the candidate list and a
    report dict.
    """
    cfg = jdata.get("scout_select") or {}
    spec = method_spec(cfg)
    type_map = jdata["type_map"]
    cache_dir = os.environ.get("SCOUT_CACHE_DIR")
    shard_i, shard_k = _shard()
    modd_path = os.path.join(f"iter.{iter_index:06d}", "01.model_devi")
    tasks = sorted(glob.glob(os.path.join(modd_path, "task.*")))
    if not tasks:
        return [], {"error": "empty pool"}

    settings = n_jobs = None
    if spec["feature"] == "soap":
        settings = soap_settings(cfg, type_map)
        n_jobs = int((cfg.get("soap") or {}).get("n_jobs", 0)) or None

    if shard_k > 1:
        # feature shard: only compute and cache the SOAP features of this
        # share of the trajectories; the merge step selects
        if settings is None or not cache_dir:
            raise RuntimeError("scout_select: feature shards need SOAP features and a cache dir")
        n_hit = n_computed = 0
        for ti, task in enumerate(tasks):
            if ti % shard_k != shard_i:
                continue
            system = load_modd_frames(task, type_map, magnetic=False, model_quantities=False)
            if system is None:
                continue
            fn = _feature_cache_file(cache_dir, task, settings, system["digest"])
            if _key_says(fn, system["digest"], system["coord"].shape[0]):
                n_hit += 1
            elif _load_cached(fn, system["coord"].shape[0]) is not None:
                n_hit += 1
                _write_cache_key(fn, task, system["digest"], system["coord"].shape[0])
            else:
                _save_cached(fn, soap_features(system, settings, n_jobs), task, system["digest"])
                n_computed += 1
        log.info("scout_select: shard %d/%d cached: %d hits, %d computed",
                 shard_i, shard_k, n_hit, n_computed)
        return [], {"note": f"soap features cached, shard {shard_i}/{shard_k}",
                    "cache_hits": n_hit, "computed": n_computed}

    t_start = time.time()
    skip = screening_skip(jdata, iter_index)
    pool = load_pool(jdata, iter_index, skip=skip)
    log.info("scout_select: %s (%s metrics): pool of %d systems loaded in %.0fs, skip %d steps",
             spec["method"], spec["metrics"], len(pool), time.time() - t_start, skip)
    labeled = [s for s in pool if s["source"] != "modd"]
    new = [s for s in pool if s["source"] == "modd"]
    if not new:
        return [], {"error": "no exploration frames"}
    # exploration tasks without a single frame (a run that crashed before its first dump)
    absent = [t for t in tasks if t not in {s["origin"] for s in new}]

    labeled_fps = set()
    for system in labeled:
        labeled_fps |= system_fingerprints(system)
    models = [None] if spec["feature"] == "soap" else committee_models(iter_index, mdata)
    model_names = ["soap" if m is None else os.path.basename(m) for m in models]
    labeled_groups = pool_groups(labeled)

    # ---- first pass, group by group: features, exact duplicates, outside filter
    plan = []
    unusual, inadmissible = {}, {}  # task -> what is unusual about it / frames outside the bounds
    for key, systems in pool_groups(new).items():
        refs = labeled_groups.get(key, [])
        feats, ref_feats = [], []
        for model in models:
            f, owner, local = group_features(
                systems, spec["feature"], settings, model, cache_dir, n_jobs)
            feats.append(f)
            if refs:
                r, _o, _l = group_features(
                    refs, spec["feature"], settings, model, cache_dir, n_jobs)
                ref_feats.append(r)
        n_frames = feats[0].shape[0]
        # exact duplicates of labeled frames, and of earlier new frames, go first
        keep = np.ones(n_frames, dtype=bool)
        seen = set()
        for row in range(n_frames):
            system = systems[owner[row]]
            fr = int(local[row])
            fp = frame_fingerprint(system["box"][fr], system["coord"][fr])
            if fp in labeled_fps or fp in seen:
                keep[row] = False
            else:
                seen.add(fp)
        counts = {"n_frames": int(n_frames), "n_duplicates": int((~keep).sum())}
        if spec["outside_first"]:
            outside = np.zeros(n_frames, dtype=bool)
            for m in range(len(models)):
                outside |= outside_mask(feats[m], ref_feats[m] if ref_feats else None,
                                        spec["outside_ratio"])
            counts["n_inside_reference"] = int((keep & ~outside).sum())
            keep &= outside
        if spec["physical"]:
            # frames outside the bounds never enter the pool; what is unusual
            # about a trajectory goes to the report, its frames stay
            admissible = np.ones(n_frames, dtype=bool)
            # the frames outside the bounds: one trajectory at a time, in worker
            # processes when the job has them (the same function, the same order)
            oks = in_parallel(frame_admissible, [(system, spec["checks"]) for system in systems])
            for i, (system, ok) in enumerate(zip(systems, oks)):
                rows = np.flatnonzero(owner == i)
                admissible[rows] = ok[local[rows]]
                dropped = int((keep[rows] & ~ok[local[rows]]).sum())
                if dropped:
                    inadmissible[system["origin"]] = dropped
                in_time = rows[np.argsort(local[rows], kind="stable")]
                found = trajectory_flags(system, feats[0][in_time], spec["checks"])
                if found:
                    unusual[system["origin"]] = found
            counts["n_inadmissible"] = int((keep & ~admissible).sum())
            keep &= admissible
        counts["n_pool"] = int(keep.sum())
        # what the exploration recorded for the frames, in the row order of feats
        physical = {}
        if spec["physical"]:
            for name, field in (("energy", "model_energy"), ("force_norm", "model_force_norm"),
                                ("temp", "frame_temp"), ("press", "frame_press")):
                values = [system.get(field) for system in systems]
                if (all(v is not None for v in values)
                        and all(len(v) == system["coord"].shape[0]
                                for v, system in zip(values, systems))):
                    physical[name] = np.concatenate(values).astype(float)
        counts["n_physical"] = len(physical)
        # the (T, P) condition of every frame (the exploration task's targets)
        cond = _group_conditions(systems, owner) if spec["physical"] else None
        if cond is not None:
            pool_cond = cond[keep]
            counts["n_conditions"] = int(np.unique(pool_cond[pool_cond >= 0]).size)
        plan.append({"key": key, "systems": systems, "owner": owner, "local": local,
                     "feats": feats, "keep": keep, "counts": counts, "physical": physical,
                     "cond": cond})
        log.info("scout_select: %s: %s", group_label(key), counts)

    # ---- second pass: representatives inside every group
    n_clusters = int(cfg.get("n_clusters", 0)) or int(jdata.get("fp_task_max", 400))
    quotas = allocate_clusters(n_clusters, [p["counts"]["n_pool"] for p in plan]) \
        if spec["step2"] == "kmeans" else [0] * len(plan)

    candidates = []
    report = {
        "method": spec["method"],
        "metrics": spec["metrics"],
        "physical": spec["physical"],
        "feature": spec["feature"],
        "select": spec["select"],
        "skip_steps": skip,
        "n_pool_systems": len(pool),
        "n_new_frames": int(sum(p["counts"]["n_frames"] for p in plan)),
        "n_pool_frames": int(sum(p["counts"]["n_pool"] for p in plan)),
        "n_candidates": 0,
        "groups": {},
    }
    if spec["grid_weighting"] != "none":  # the reports of runs without the key are as before
        report["grid_weighting"] = spec["grid_weighting"]
    if spec["physical"]:
        without = {t: (exploration_task(t).get("error") or "no frames") for t in absent}
        report["anomalies"] = {"trajectories": unusual, "inadmissible_frames": inadmissible,
                               "without_frames": without}
        if unusual or inadmissible or without:
            tally = {}
            for flags in unusual.values():
                for flag in flags:
                    tally[flag] = tally.get(flag, 0) + 1
            warning = (
                "scout_select: %d of %d exploration trajectories with something unusual %s; "
                "%d frames outside the bounds in %d trajectories; %d tasks without a frame "
                "(scout.log and the report have them)"
                % (len(unusual), len(new), tally, sum(inadmissible.values()),
                   len(inadmissible), len(without))
            )
            log.warning(warning)
            brief.warning(warning)
            for task, flags in sorted(unusual.items()):
                log.info("scout_select: unusual trajectory %s: %s", task, flags)
            for task, n in sorted(inadmissible.items()):
                log.info("scout_select: %d frames outside the bounds in %s", n, task)
            for task, why in sorted(without.items()):
                log.info("scout_select: task without a frame %s: %s", task, why)
    for gi, p in enumerate(plan):
        rows = np.flatnonzero(p["keep"])
        n_pool = rows.size
        greport = dict(p["counts"], models=[])
        picked = {}  # row -> {model names that picked it}
        for m, model in enumerate(models):
            ref = None
            X = p["feats"][m][rows]
            phys = {k: v[rows] for k, v in p["physical"].items()}
            cond = None if p["cond"] is None else p["cond"][rows]
            mrep = {"selected": 0}
            if n_pool == 0:
                sel = []
            elif spec["step2"] == "kmeans":
                # a fixed number of representatives: the thresholds are not
                # searched here, the selection is only judged by them
                sel = kmeans_representatives([X], quotas[gi], spec["seed"],
                                             physical=phys or None,
                                             n_strata=spec["n_strata"]) if quotas[gi] else []
                mrep = {"selected": len(sel), "n_clusters": int(quotas[gi])}
                if sel:
                    ref = _fit_reference(X, spec["metrics"], spec["grid_weighting"])
                    mrep["metrics"] = _round_metrics(
                        evaluate_metrics(sel, ref, X, phys.get("energy"),
                                         phys.get("force_norm"), None, cond=cond), 4)
                if spec["grid_weighting"] != "none":
                    mrep["grid_weighting"] = spec["grid_weighting"]
            else:
                ref = _fit_reference(X, spec["metrics"], spec["grid_weighting"])
                idx, traj = select_minimal_subset(
                    X, ref, spec["thresholds"], energy=phys.get("energy"),
                    force_norms=phys.get("force_norm"), cond=cond,
                    strata_physical=(phys or None) if spec["representative_strata"] else None,
                    n_strata=spec["n_strata"],
                    tolerance=spec["tolerance"], method=spec["select"],
                    seed=spec["seed"], min_select=spec["min_select"])
                sel = [int(i) for i in idx]
                mrep = {"selected": len(sel), "fraction": len(sel) / n_pool}
                if spec["metrics"] == "scout":
                    # where the thresholds were evaluated
                    mrep.update(
                        dim=ref["dim"],
                        pc_variance=round(float(np.cumsum(
                            ref["pca"].explained_variance_ratio_)[ref["dim"] - 1]), 4),
                        grid_bins=_scout_n_bins(n_pool),
                    )
                if spec["grid_weighting"] != "none":
                    mrep["grid_weighting"] = spec["grid_weighting"]
                mrep["trajectory"] = [
                    {"fraction": round(float(f), 6),
                     "metrics": _round_metrics(mt, 6),
                     "passed": bool(ok)}
                    for f, mt, ok in traj]
            for li in sel:
                picked.setdefault(int(rows[li]), set()).add(model_names[m])
            greport["models"].append(mrep)
            if m == 0:  # what a selection inside the candidates needs
                p["ref"], p["X"], p["phys"] = ref, X, phys
        greport["n_selected"] = len(picked)
        greport["fraction"] = len(picked) / n_pool if n_pool else 0.0
        report["groups"][group_label(p["key"])] = greport
        p["picked"] = picked

    # more candidates than go to the fp stage: choose again inside them
    fp_task_max = int(jdata.get("fp_task_max", 400))
    n_sel = sum(len(p["picked"]) for p in plan)
    if spec["step2"] == "representative" and n_sel > fp_task_max:
        quotas = allocate_clusters(fp_task_max, [len(p["picked"]) for p in plan])
        for p, quota in zip(plan, quotas):
            picked = p["picked"]
            if not picked or quota >= len(picked):
                continue
            rows = np.flatnonzero(p["keep"])
            cand = np.searchsorted(rows, sorted(picked))
            cond_rows = None if p["cond"] is None else p["cond"][rows]
            keep = cand[budget_select(p["ref"], p["X"], cand, p["phys"], quota,
                                          seed=spec["seed"], cond=cond_rows)]
            keep_rows = [int(rows[i]) for i in keep]
            m_budget = evaluate_metrics(
                keep, p["ref"], p["X"], p["phys"].get("energy"), p["phys"].get("force_norm"),
                None, cond=cond_rows)
            metrics = _round_metrics(m_budget, 4)
            label = group_label(p["key"])
            report["groups"][label]["n_selected"] = len(keep_rows)
            report["groups"][label]["fraction"] = len(keep_rows) / rows.size
            report["groups"][label]["budget"] = {"from": len(picked), "to": len(keep_rows),
                                                 "metrics": metrics}
            p["picked"] = {row: picked[row] for row in keep_rows}
            note = (
                "scout_select: %s: the search selected %d candidates, more than fp_task_max: "
                "%d of them go to the fp stage, chosen again from those: every occupied grid "
                "cell, every (T, P) condition, the hull of the candidates, the rest a sample "
                "stratified by grid cell and physical stratum): %s"
                % (label, len(picked), len(keep_rows),
                   format_metrics(_shown_metrics(m_budget, spec["thresholds"],
                                                 check_thresholds(m_budget, spec["thresholds"])),
                                  spec["thresholds"])))
            log.info(note)
            brief.info(note)
        report["n_truncated_from"] = n_sel

    for p in plan:
        rows = np.flatnonzero(p["keep"])
        for row in sorted(p["picked"]):
            system = p["systems"][int(p["owner"][row])]
            fr = int(p["local"][row])
            candidate = {
                "task": system["origin"],
                "frame": int(system["frame_idx"][fr]),
                "sys_idx": _sys_of_modd_task(system["origin"]),
                "models": sorted(p["picked"][row]),
                "magnetic": system["magnetic"],
            }
            if system["origin"] in unusual:  # what is unusual about its trajectory
                candidate["flags"] = sorted(unusual[system["origin"]])
            candidates.append(candidate)
        p["feats"] = p["X"] = None
    report["n_candidates"] = len(candidates)
    summary = (
        "scout_select: %s (%s metrics): %d exploration frames after the skip, %d left "
        "to screen -> %d candidates in %.0fs"
        % (spec["method"], spec["metrics"], report["n_new_frames"],
           report["n_pool_frames"], len(candidates), time.time() - t_start)
    )
    log.info(summary)
    brief.info(summary)
    return candidates, report
