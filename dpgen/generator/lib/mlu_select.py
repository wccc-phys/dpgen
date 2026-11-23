"""Committee descriptor-union selection for the MLU workflow (M5).

Productionized port of the user's validated ``select_configs.py`` pipeline
(test0): each committee model independently computes descriptors over the
full data pool (initial data + all previous iterations' labeled data + the
current exploration frames), a per-system convergence loop finds the minimal
representative fraction for that model, and the union over models — minus
already-labeled frames — becomes the new fp candidate set. Magnetic and
non-magnetic pools are selected independently so the minority phase is not
swallowed. Model deviation is deliberately NOT used for selection (it is
recorded for monitoring only).

Data loading bypasses dpdata so fparam/aparam/uparam survive every hop.
"""

import glob
import hashlib
import json
import os

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FP_TOL = 6  # fingerprint rounding digits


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

    def _join(key, validator=None):
        n_have = len(parts[key])
        if n_have == 0:
            return None
        if n_have != len(set_dirs):
            raise RuntimeError(
                f"inconsistent system {path}: {key}.npy present in "
                f"{n_have}/{len(set_dirs)} sets"
            )
        arr = np.concatenate(parts[key], axis=0)
        return arr if validator is None or validator(arr) else arr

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
        "origin": origin,  # for exploration frames: the modd task dir
        "frame_idx": None,
    }


def retypes_to_workflow(system, type_map):
    """Re-index system["atom_types"] to the workflow type_map, in place.

    DeepMD npy systems number their types in their own type_map.raw order
    (e.g. "Mg Si O"), while exploration frames and the models use the
    workflow type_map (e.g. "Ca Mg Si O"). Types left unconverted assign the
    wrong species to every descriptor computed for the system.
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


def load_modd_frames(modd_task, type_map, magnetic=False, devi_range=None):
    """Load frames of one model_devi task's trajectory as a system dict.

    source='modd'; origin is the task dir so selected frames can be turned
    into fp candidates (task, frame). When devi_range=(lo, hi) is given,
    frames whose max_devi_f (from <task>/model_devi.out) falls outside
    [lo, hi] are dropped and the kept per-frame deviations are returned in
    'max_devi_f' for reporting.
    """
    import dpdata

    merged = glob.glob(os.path.join(modd_task, "all.lammpstrj"))
    traj_files = merged or sorted(
        glob.glob(os.path.join(modd_task, "traj", "*.lammpstrj"))
    )
    if not traj_files:
        return None
    sys_ = dpdata.System(traj_files[0], fmt="lammps/dump", type_map=type_map)
    n_frames = len(sys_)
    devi = None
    out_f = os.path.join(modd_task, "model_devi.out")
    if os.path.exists(out_f):
        try:
            dv = np.loadtxt(out_f)
            dv = np.atleast_2d(dv)
            devi = dv[:, 2]  # max_devi_f column
        except (ValueError, IndexError):
            devi = None
    keep = np.arange(n_frames)
    if devi_range is not None and devi is not None and len(devi):
        if len(devi) >= n_frames:
            idx = np.linspace(0, len(devi) - 1, n_frames).astype(int)
            devi = devi[idx]
        lo, hi = devi_range
        keep = np.where((devi >= lo) & (devi <= hi))[0]
        if len(keep) == 0:
            return None
    sys_ = sys_.sub_system(keep) if hasattr(sys_, "sub_system") else sys_[keep]
    return {
        "name": os.path.basename(modd_task),
        "path": modd_task,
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
        "frame_idx": np.asarray(keep),
        "max_devi_f": (np.asarray(devi)[keep] if devi is not None and len(devi) >= len(keep) else None),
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


# ============================================================
# Descriptors (per committee model)
# ============================================================


def compute_descriptors(system, model_path):
    """Frame-mean DP descriptors from one committee model.

    Passes fparam/aparam/uparam when both the model and the data provide
    them (the deepmd-kit fork's DeepPot.eval accepts uparam).
    """
    import gc as _gc
    import os as _os

    # must precede torch/CUDA initialization
    _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from deepmd.infer import DeepPot

    dp = DeepPot(model_path)
    # frozen/compressed models often carry a placeholder neighbor selection
    # (None or a huge value like [999999]); the nlist build then allocates
    # dense tensors and OOMs. Set an explicit physically-sized sel: the
    # largest cell here is ~80 atoms, so 256/type caps well above the real
    # neighbor count and truncates nothing.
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
    atypes = np.asarray(system["atom_types"], dtype=int)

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
        if uparam.ndim == 2 and uparam.shape[1] == 1:
            uparam = uparam  # frame mode (nframes, 1)
        else:
            uparam = uparam.reshape(nframes, system["natoms"])  # atomic mode
    # chunked evaluation: feeding the whole pool at once builds a
    # frames x nnei neighbor tensor that OOMs even large GPUs
    import os as _os

    chunk = max(1, int(_os.environ.get("MLU_SELECT_BATCH", "64")))
    desc_chunks = []
    n_chunk = 0
    for s in range(0, nframes, chunk):
        e = min(s + chunk, nframes)
        kwargs = {}
        if fparam is not None and dp.get_dim_fparam() > 0:
            kwargs["fparam"] = fparam[s:e]
        if aparam is not None and dp.get_dim_aparam() > 0:
            kwargs["aparam"] = aparam[s:e]
        if getattr(dp, "get_dim_uparam", lambda: 0)() > 0 and uparam is not None:
            kwargs["uparam"] = uparam[s:e]
        import torch

        with torch.no_grad():
            d = dp.eval_descriptor(coord[s:e], box[s:e], atypes, **kwargs)
        d = np.asarray(d)
        if (s // chunk) % 20 == 0:
            de2 = getattr(dp, "deep_eval", dp)
            print(
                "chunk %d/%d sel=%s dev_type=%s peak_MB=%.0f"
                % (
                    s // chunk,
                    (nframes + chunk - 1) // chunk,
                    getattr(de2, "_sel", None),
                    type(de2).__name__,
                    torch.cuda.max_memory_allocated() / 1e6,
                ),
                flush=True,
            )
        if d.ndim == 3:  # (nframes, natoms, dim)
            d = d.mean(axis=1)
        elif d.ndim == 2 and d.shape[0] == (e - s) * system["natoms"]:
            d = d.reshape(e - s, system["natoms"], -1).mean(axis=1)
        desc_chunks.append(d)
        n_chunk += 1
        # the pt_expt backend retains CUDA workspace per eval call; on long
        # pools this accumulates until OOM. Periodically rebuild the DeepPot
        # object and release cached blocks.
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if n_chunk % 16 == 0 and s + chunk < nframes:
            del dp
            _gc.collect()
            dp = DeepPot(model_path)
    return np.concatenate(desc_chunks, axis=0)


# ============================================================
# Selection core (ported from select_configs.py, simplified)
# ============================================================


def _fit_reference(features):
    """Reference of ONE system's full feature set: scaler + exact PCA(2)."""
    scaler = StandardScaler().fit(features)
    pca = PCA(n_components=2, random_state=0, svd_solver="full").fit(
        scaler.transform(features)
    )
    pcs = pca.transform(scaler.transform(features))
    try:
        hull = ConvexHull(pcs)
    except Exception:  # noqa: BLE001  degenerate (<3 distinct points)
        hull = None
    return {"scaler": scaler, "pca": pca, "pcs": pcs, "hull": hull}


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
        h = np.bincount(flat, minlength=ngrid * ngrid).astype(float)
        return h

    p = _hist(pcs_full) + 1e-12
    q = _hist(pcs_sel) + 1e-12
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return 0.5 * (kl_pm + kl_qm)


def evaluate_metrics(sel_idx, ref, features, energy, force_norms, virial_norms):
    """Metrics for a candidate subset against the group reference.

    Descriptor-space metrics always computed; physical metrics only when the
    system carries labels (unlabeled exploration frames are judged by
    diversity alone).
    """
    metrics = {}
    pcs_sel = _project(ref, np.asarray(features, dtype=float)[sel_idx])
    pcs_full = ref["pcs"]
    metrics["hull_coverage"] = (
        float(_hull_contains(ref["hull"], pcs_sel).mean())
        if ref["hull"] is not None
        else 1.0
    )
    metrics["grid_coverage"] = _grid_coverage(pcs_full, pcs_sel)
    metrics["kde_js"] = float(_kde_js(pcs_full, pcs_sel))
    if energy is not None and len(sel_idx) >= 2:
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
    return metrics


def check_thresholds(metrics, thresholds):
    for key, bound in thresholds.items():
        val = metrics.get(key)
        if val is None:
            continue
        if key in ("kde_js", "energy_wasserstein", "force_wasserstein",
                   "virial_wasserstein"):
            if val > bound:
                return False
        else:  # coverage-type: bigger is better
            if val < bound:
                return False
    return True


def select_frames(features, n_select, method="pca-kmeans", seed=42):
    """Select n_select frame indices from features (n, d)."""
    n = features.shape[0]
    if n_select >= n:
        return np.arange(n)
    if method == "fps":
        scaler = StandardScaler().fit(features)
        feats = PCA(
            n_components=min(50, features.shape[1]), random_state=seed, svd_solver="full"
        ).fit_transform(
            scaler.transform(features)
        )
        idx = [0]
        dmin = np.linalg.norm(feats - feats[0], axis=1)
        for _ in range(n_select - 1):
            far = int(np.argmax(dmin))
            idx.append(far)
            dmin = np.minimum(dmin, np.linalg.norm(feats - feats[far], axis=1))
        return np.array(sorted(idx))
    # default: pca-kmeans, nearest-to-centroid per cluster
    scaler = StandardScaler().fit(features)
    pcs = PCA(n_components=2, random_state=seed, svd_solver="full").fit_transform(
        scaler.transform(features)
    )
    k = min(n_select, len(np.unique(pcs.round(6), axis=0)))
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):  # deterministic, see kmeans_representatives
        labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(pcs)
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


def select_minimal_subset(features, ref, thresholds, energy=None, force_norms=None,
                          virial_norms=None, tolerance=1.0, method="pca-kmeans",
                          seed=42, min_select=1):
    """Two-phase convergence (coarse sweep + downward refinement).

    Phase 1 sweeps 20/40/60/80/100% and finds the first passing fraction;
    phase 2 walks that fraction downward in `tolerance`-percent steps while
    the thresholds still pass. Returns (selected_idx sorted, trajectory
    [(fraction, metrics, passed)]).

    Parameters
    ----------
    tolerance : float
        Refinement step in percent (default 1.0 like select_configs).
    """
    n = features.shape[0]
    if n <= min_select:
        idx = np.arange(n)
        m = evaluate_metrics(idx, ref, features, energy, force_norms, virial_norms)
        return idx, [(1.0, m, check_thresholds(m, thresholds))]

    def _try(frac):
        n_sel = min(n, max(min_select, int(np.ceil(frac * n))))
        idx = select_frames(features, n_sel, method=method, seed=seed)
        m = evaluate_metrics(idx, ref, features, energy, force_norms, virial_norms)
        return idx, m, check_thresholds(m, thresholds)

    traj = []
    best = None
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        idx, m, ok = _try(frac)
        traj.append((frac, m, ok))
        if ok:
            best = idx
            first_pass = frac
            break
    else:
        return np.arange(n), traj  # nothing passed: keep everything

    step = max(tolerance / 100.0, 0.01)
    frac = first_pass
    while frac - step >= 0.05:
        cand = round(frac - step, 4)
        idx, m, ok = _try(cand)
        traj.append((cand, m, ok))
        if ok:
            frac, best = cand, idx
        else:
            break
    return best, traj


# ============================================================
# Orchestration: pool assembly, committee union, fp candidates
# ============================================================


def _sys_of_modd_task(modd_task):
    """sys index of a model_devi task dir named task.SYS.NNN."""
    return int(os.path.basename(modd_task).split(".")[1])


def load_pool(jdata, iter_index, devi_range=None):
    """Assemble the selection pool.

    init data (init_data_prefix/init_data_sys) + all previous iterations'
    02.fp/data.* + the current iteration's exploration frames. Magnetic flags
    come from magnetic_sys_idx (systems are grouped by their sys index, which
    labels both fp data.SYS dirs and model_devi task.SYS dirs).
    """
    type_map = jdata["type_map"]
    magnetic_sys = set(expand_sys_idx(jdata.get("magnetic_sys_idx", [])))
    pool = []

    prefix = os.path.abspath(jdata["init_data_prefix"])
    for sys_rel in jdata["init_data_sys"]:
        # init systems carry the magnetic flag only through an optional
        # per-entry annotation; the common case maps them by order is not
        # robust, so init systems default to the magnetic flag of their
        # basename appearing in magnetic_init_sys, else False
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
            sysd = load_system(
                data_dir,
                name=f"iter{ii}/{os.path.basename(data_dir)}",
                magnetic=sys_idx in magnetic_sys,
                source=f"iter{ii}",
            )
            if sysd is not None:
                pool.append(retypes_to_workflow(sysd, type_map))

    modd_path = os.path.join(f"iter.{iter_index:06d}", "01.model_devi")
    for task in sorted(glob.glob(os.path.join(modd_path, "task.*"))):
        mag = _sys_of_modd_task(task) in magnetic_sys
        sysd = load_modd_frames(task, type_map, magnetic=mag, devi_range=devi_range)
        if sysd is not None:
            pool.append(sysd)
    return pool


def _infer_magnetic_from_name(sys_rel):
    """Best-effort magnetic annotation for init systems from directory names."""
    name = os.path.basename(os.path.normpath(sys_rel)).lower()
    return any(tag in name for tag in ("mag", "bcc", "hcp", "fcc"))


def expand_sys_idx(sys_idx):
    out = []
    for ii in sys_idx if isinstance(sys_idx, (list, tuple)) else [sys_idx]:
        if isinstance(ii, str) and ".." in ii:
            a, b = ii.split("..")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(ii))
    return out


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


def mlu_select_fp_candidates(iter_index, jdata, mdata):
    """Run the committee descriptor-union selection for one iteration.

    Returns (candidates, report): candidates is a list of
    (modd_task_dir, frame_idx, sys_idx) for exploration frames that entered
    the union but are not yet labeled; the report dict mirrors what
    select_configs wrote (per-model per-system fractions and metrics).
    """
    cfg = jdata["mlu_select"]
    method = cfg.get("method", "pca-kmeans")
    if method == "soap-pca-kmeans":
        return _soap_pca_kmeans_candidates(iter_index, jdata, mdata, cfg)
    mdev_filter = cfg.get("model_devi_filter", False)
    devi_lo = cfg.get("model_devi_trust_lo", 0.0)
    devi_hi = cfg.get("model_devi_trust_hi", float("inf"))
    seed = cfg.get("seed", 42)
    tolerance = cfg.get("convergence_tolerance", 1.0)
    min_select = cfg.get("min_select", 1)
    thresholds = {
        k: cfg[k]
        for k in (
            "hull_coverage",
            "grid_coverage",
            "kde_js",
            "energy_wasserstein",
            "force_wasserstein",
            "virial_wasserstein",
        )
        if k in cfg
    }

    devi_range = (devi_lo, devi_hi) if mdev_filter else None
    pool = load_pool(jdata, iter_index, devi_range=devi_range)
    if not pool:
        return [], {"error": "empty pool"}

    # fingerprints of already-labeled frames for the union subtraction
    labeled_fps = set()
    for sysd in pool:
        if sysd["source"] != "modd":
            labeled_fps |= system_fingerprints(sysd)

    # committee models of THIS iteration
    suffix = mdata.get("model_suffix", ".pth")
    model_files = sorted(
        glob.glob(os.path.join(f"iter.{iter_index:06d}", "00.train", f"graph*{suffix}"))
    )
    if not model_files:
        model_files = sorted(
            glob.glob(os.path.join(f"iter.{iter_index:06d}", "00.train", "graph*"))
        )
    # prefer the compressed twin for descriptor eval: the uncompressed pt2
    # AOTI kernel builds a dense neighbor list that OOMs on large pools
    comp = [
        f
        for f in model_files
        if "-c." in os.path.basename(f) or "compressed" in os.path.basename(f)
    ]
    if comp:
        model_files = comp
        import logging

        logging.getLogger("dpgen").info(
            "mlu_select: descriptor eval uses compressed model(s)"
        )
    if not model_files:
        return [], {"error": "no committee models found in 00.train"}

    report = {"models": [], "groups": {}}
    union = {}  # (pool_sys_name, frame_global_idx) -> set of model names

    for group_name, magnetic in (("magnetic", True), ("non_magnetic", False)):
        group = [s for s in pool if s["magnetic"] == magnetic]
        if not group:
            continue
        # descriptors per model; the reference is fitted per system below
        for model_path in model_files:
            model_name = os.path.basename(model_path)
            descs = []
            for sysd in group:
                descs.append(compute_descriptors(sysd, model_path))
            offset = 0
            model_rep = {"model": model_name, "systems": []}
            for sysd, desc in zip(group, descs):  # noqa: B905
                n = desc.shape[0]
                # per-system reference (select_configs semantics): judge the
                # subset against its own system's full set. A group-global
                # reference makes the coverage/KDE bounds unsatisfiable for
                # single trajectories, degrading the selection to "keep all".
                ref = _fit_reference(desc)
                energy, force_norms, virial_norms = _labels_for(sysd)
                idx, traj = select_minimal_subset(
                    desc,
                    ref,
                    thresholds,
                    energy=energy,
                    force_norms=force_norms,
                    virial_norms=virial_norms,
                    tolerance=tolerance,
                    method=method,
                    seed=seed,
                    min_select=min_select,
                )
                for gi in idx:
                    union.setdefault((sysd["name"], int(gi)), set()).add(model_name)
                model_rep["systems"].append(
                    {
                        "system": sysd["name"],
                        "n_frames": n,
                        "selected": len(idx),
                        "fraction": round(len(idx) / max(n, 1), 4),
                        "trajectory": [
                            {
                                "fraction": round(f, 4),
                                "metrics": {k: round(v, 6) for k, v in m.items()},
                                "passed": ok,
                            }
                            for f, m, ok in traj
                        ],
                    }
                )
                offset += n
            report["models"].append(model_rep)
        report["groups"][group_name] = len(group)

    # union -> candidates: exploration frames not already labeled
    name_to_sys = {s["name"]: s for s in pool}
    candidates = []
    seen_fps = set()
    for (sys_name, gidx), models in sorted(union.items()):
        sysd = name_to_sys[sys_name]
        if sysd["source"] != "modd":
            continue
        fp = frame_fingerprint(sysd["box"][gidx], sysd["coord"][gidx])
        if fp in labeled_fps or fp in seen_fps:
            continue
        seen_fps.add(fp)
        candidates.append(
            {
                "task": sysd["origin"],
                "frame": int(gidx),
                "sys_idx": _sys_of_modd_task(sysd["origin"]),
                "models": sorted(models),
                "magnetic": sysd["magnetic"],
            }
        )
    report["n_pool_systems"] = len(pool)
    report["n_union_frames"] = len(union)
    report["n_candidates"] = len(candidates)
    return candidates, report



# ============================================================
# SOAP + PCA + KMeans screening
# ============================================================

# atomic numbers of the elements the SOAP path can treat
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
        raise ValueError(f"soap-pca-kmeans: no atomic number for types {missing}")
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


def _feature_cache_file(cache_dir, block_id, settings):
    """Cache file of one block's features.

    The key covers the block identity and every setting that changes the
    features (type_map, SOAP parameters, feature code revision), so a
    changed setting never reuses stale features.
    """
    import hashlib

    digest = hashlib.md5(("v3|" + settings["key"] + "|" + block_id).encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"soapfeat_{digest}.npy")


def _load_cached(fn, n_frames):
    """Cached feature block with `n_frames` rows, or None."""
    if not fn or n_frames < 1 or not os.path.exists(fn):
        return None
    try:
        block = np.load(fn)
    except Exception:  # noqa: BLE001  truncated by an interrupted write
        return None
    if block.ndim != 2 or block.shape[0] != n_frames or not np.isfinite(block).all():
        return None
    return np.asarray(block, dtype=np.float32)


def _atomic_save(fn, block):
    """Write a feature block so that an interrupted job leaves no truncated file."""
    if not fn:
        return
    tmp = f"{fn}.tmp{os.getpid()}.npy"
    np.save(tmp, block)
    os.replace(tmp, fn)


def cached_soap_features(block_id, system, settings, cache_dir, n_jobs=None):
    """(features, from_cache) of one system block."""
    fn = _feature_cache_file(cache_dir, block_id, settings) if cache_dir else None
    block = _load_cached(fn, system["coord"].shape[0])
    if block is not None:
        return block, True
    block = soap_features(system, settings, n_jobs)
    _atomic_save(fn, block)
    return block, False


def _count_frames(task):
    """Number of frames of a model_devi task, without parsing the trajectory."""
    merged = os.path.join(task, "all.lammpstrj")
    if os.path.exists(merged):
        with open(merged, "rb") as fp:
            return fp.read().count(b"ITEM: TIMESTEP")
    return len(glob.glob(os.path.join(task, "traj", "*.lammpstrj")))


def kmeans_representatives(feature_blocks, n_clusters, seed=42, return_embedding=False):
    """Global indices (into the concatenated blocks) of one frame per cluster.

    StandardScaler -> exact PCA(2) -> KMeans. The embedding is computed in
    float64 and rounded to float32, so it depends neither on BLAS threading
    nor on the column order of the features. With sklearn's default
    randomized solver the embedding changes slightly from run to run and
    k-means ends in a different local optimum.

    return_embedding adds the (n_frames, 2) embedding used for the clustering.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    lengths = [np.asarray(block).shape[0] for block in feature_blocks]
    n_total = int(sum(lengths))
    n_c = min(int(n_clusters), n_total)
    if n_c < 1:
        return ([], None) if return_embedding else []
    X = np.concatenate(
        [np.asarray(block, dtype=np.float32) for block in feature_blocks], axis=0
    )
    Xs = StandardScaler().fit_transform(X.astype(np.float64))
    del X
    # exact solvers only; the covariance route is the light one for n >> p
    solver = "covariance_eigh" if Xs.shape[0] >= 5 * Xs.shape[1] else "full"
    emb = PCA(n_components=2, svd_solver=solver, random_state=seed).fit_transform(Xs)
    del Xs
    emb = emb.astype(np.float32)
    # one thread: with several OpenMP threads the centre updates are summed
    # in a thread-dependent order and the partition changes with the thread
    # count (measured on a bit-identical embedding: different inertia and
    # clusters at 1 and 4 threads). Single-threaded k-means is deterministic
    # and, at this size, no slower.
    with threadpool_limits(limits=1):
        km = KMeans(n_clusters=n_c, random_state=seed, n_init=4).fit(emb)
    labels = km.labels_
    picked = []
    for ci, center in enumerate(km.cluster_centers_):
        idx = np.flatnonzero(labels == ci)
        if idx.size == 0:
            continue
        picked.append(int(idx[((emb[idx] - center) ** 2).sum(axis=1).argmin()]))
    return (picked, emb) if return_embedding else picked


def _soap_pca_kmeans_candidates(iter_index, jdata, mdata, cfg):
    """SOAP features + exact PCA(2) + KMeans representative-frame selection.

    Structure-based screening (dscribe, CPU): every exploration frame gets a
    SOAP fingerprint, the pool is embedded by StandardScaler + exact PCA(2),
    and KMeans keeps the frame closest to each cluster center. The screening
    runner may split the feature computation over shard jobs:
    MLU_SELECT_DESCI_ONLY=1 with MLU_SELECT_SHARD=i/K only computes and caches
    the features of trajectories i, i+K, ...; the merge step reads the cache
    and selects.
    """
    modd_path = os.path.join(f"iter.{iter_index:06d}", "01.model_devi")
    tasks = sorted(glob.glob(os.path.join(modd_path, "task.*")))
    if not tasks:
        return [], {"error": "empty pool"}
    type_map = jdata["type_map"]
    settings = soap_settings(cfg, type_map)
    cache_dir = os.environ.get("MLU_SELECT_CACHE_DIR")
    shard = os.environ.get("MLU_SELECT_SHARD")
    desc_only = os.environ.get("MLU_SELECT_DESCI_ONLY") == "1"
    shard_i, shard_k = 0, 1
    if shard and desc_only:
        shard_i, shard_k = (int(x) for x in shard.split("/"))
    n_clusters = int(cfg.get("n_clusters", 0)) or int(jdata.get("fp_task_max", 400))
    seed = int(cfg.get("seed", 42))
    n_jobs = int((cfg.get("soap") or {}).get("n_jobs", 0)) or None

    feats, meta = [], []
    n_hit = n_computed = 0
    for ti, task in enumerate(tasks):
        if ti % shard_k != shard_i:
            continue
        fn = _feature_cache_file(cache_dir, task, settings) if cache_dir else None
        block = _load_cached(fn, _count_frames(task))
        if block is None:
            system = load_modd_frames(task, type_map, magnetic=False, devi_range=None)
            if system is None:
                continue
            block = soap_features(system, settings, n_jobs)
            _atomic_save(fn, block)
            n_computed += 1
            print(f"[soap] computed {task} {block.shape}", flush=True)
        else:
            n_hit += 1
        if desc_only:
            continue
        feats.append(block)
        meta.append(task)
    if desc_only:
        print(f"[soap] shard {shard}: {n_hit} from cache, {n_computed} computed", flush=True)
        return [], {"note": f"soap features cached, shard={shard}",
                    "cache_hits": n_hit, "computed": n_computed}
    print(f"[soap] {len(meta)} trajectories, {n_hit} from cache, {n_computed} computed",
          flush=True)

    lengths = [block.shape[0] for block in feats]
    offs = np.cumsum([0] + lengths)
    candidates = []
    for gi in kmeans_representatives(feats, n_clusters, seed):
        mi = int(np.searchsorted(offs, gi, side="right") - 1)
        task = meta[mi]
        candidates.append(
            {
                "sys_idx": int(os.path.basename(task).split(".")[1]),
                "task": task,
                "frame": int(gi - offs[mi]),
            }
        )
    report = {
        "method": "soap-pca-kmeans",
        "pool_trajectories": len(meta),
        "pool_frames": int(sum(lengths)),
        "pool_dim": int(feats[0].shape[1]),
        "n_clusters": int(min(n_clusters, sum(lengths))),
        "candidates": len(candidates),
        "soap": {k: settings[k] for k in _SOAP_DEFAULTS},
        "cache_hits": n_hit,
    }
    print(f"[select] candidates: {len(candidates)}", flush=True)
    return candidates, report
