"""Tests for the SCOUT screening (scout_select).

Synthetic systems with monkeypatched features (no models needed): pool
assembly, type re-indexing, skipped frames, pooling by atom count, the
outside filter, both representative steps, and the two-stage barostat input.
"""

import json
import os

import numpy as np
import pytest

from dpgen.generator.lib import scout_select


def _write_system(root, name, nframes=20, natoms=4, seed=0, labeled=True,
                  with_uparam=True, coords=None, types=None, type_map=None):
    sys_dir = os.path.join(root, name)
    set_dir = os.path.join(sys_dir, "set.000")
    os.makedirs(set_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    box = np.tile(np.eye(3).reshape(9) * 5.0, (nframes, 1))
    coord = coords if coords is not None else rng.random((nframes, natoms * 3)) * 4
    np.save(os.path.join(set_dir, "box.npy"), box)
    np.save(os.path.join(set_dir, "coord.npy"), coord)
    if labeled:
        np.save(os.path.join(set_dir, "energy.npy"), rng.normal(size=nframes))
        np.save(os.path.join(set_dir, "force.npy"), rng.normal(size=(nframes, natoms * 3)))
        np.save(os.path.join(set_dir, "virial.npy"), rng.normal(size=(nframes, 9)) * 0.1)
    np.save(os.path.join(set_dir, "fparam.npy"), np.full((nframes, 1), 300.0))
    if with_uparam:
        np.save(os.path.join(set_dir, "uparam.npy"), rng.uniform(3, 4, (nframes, 1)))
    with open(os.path.join(sys_dir, "type.raw"), "w") as fp:
        fp.write("".join(f"{t}\n" for t in (types if types is not None else [0] * natoms)))
    with open(os.path.join(sys_dir, "type_map.raw"), "w") as fp:
        fp.write("".join(f"{t}\n" for t in (type_map if type_map is not None else ["Fe"])))
    return sys_dir


def _write_traj(task_dir, nframes=10, natoms=4, seed=1, first_step=10, step=10,
                coords=None, cell=6.0, forces=None, energy=None):
    """One merged dump with `nframes` frames; timesteps first_step, first_step+step, ...

    forces (nframes, natoms, 3) adds the force columns; energy (nframes,) also
    writes a LAMMPS log with one thermo line per frame (the model's values).
    """
    os.makedirs(task_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    lines = []
    for f in range(nframes):
        lines.append("ITEM: TIMESTEP")
        lines.append(str(first_step + f * step))
        lines += ["ITEM: NUMBER OF ATOMS", str(natoms), "ITEM: BOX BOUNDS pp pp pp"]
        for i in range(3):
            lines.append(f"0.0 {cell:.6f}")
        lines.append("ITEM: ATOMS id type x y z" + (" fx fy fz" if forces is not None else ""))
        pos = (coords[f].reshape(natoms, 3) if coords is not None
               else rng.random((natoms, 3)) * (cell - 0.5))
        for a in range(natoms):
            ln = f"{a + 1} 1 {pos[a][0]:.6f} {pos[a][1]:.6f} {pos[a][2]:.6f}"
            if forces is not None:
                ln += " " + " ".join(f"{v:.6f}" for v in forces[f][a])
            lines.append(ln)
    with open(os.path.join(task_dir, "all.lammpstrj"), "w") as fp:
        fp.write("\n".join(lines) + "\n")
    if energy is not None:
        with open(os.path.join(task_dir, "model_devi.log"), "w") as fp:
            fp.write("LAMMPS (30 Sep 2026 - Update 1)\n")
            fp.write("   Step          Temp          PotEng          KinEng         TotEng"
                     "          Press          Volume\n")
            for f in range(nframes):
                fp.write(f"{first_step + f * step:>10d}   300.0   {energy[f]:14.8f}"
                         f"      1.5000000   {energy[f] + 1.5:14.8f}   1000.0000    469.30558\n")
            fp.write("Loop time of 5.3 on 1 procs for 2000 steps with 40 atoms\n")


def _models(root, iter_idx, names=("graph.000.pth",)):
    train = os.path.join(root, f"iter.{iter_idx:06d}", "00.train")
    os.makedirs(train, exist_ok=True)
    for name in names:
        open(os.path.join(train, name), "w").close()


def _coords_as_features(monkeypatch):
    monkeypatch.setattr(
        scout_select,
        "compute_descriptors",
        lambda system, model_path: np.asarray(system["coord"], dtype=float).copy(),
    )


# ---------------------------------------------------------------- loading


def test_load_system_multiset_and_params(tmp_path):
    sys_dir = _write_system(tmp_path, "sys")
    rng = np.random.default_rng(9)
    os.makedirs(os.path.join(sys_dir, "set.001"))
    for key, shape in (("box", (5, 9)), ("coord", (5, 12)), ("energy", (5,)),
                       ("force", (5, 12)), ("virial", (5, 9)), ("fparam", (5, 1)),
                       ("uparam", (5, 1))):
        np.save(os.path.join(sys_dir, "set.001", f"{key}.npy"), rng.normal(size=shape))
    sysd = scout_select.load_system(sys_dir)
    assert sysd["coord"].shape == (25, 12)
    assert sysd["uparam"].shape == (25, 1)
    assert sysd["fparam"].shape == (25, 1)
    assert sysd["natoms"] == 4
    unlab = _write_system(tmp_path, "unlabeled", labeled=False, with_uparam=False)
    ud = scout_select.load_system(unlab)
    assert ud["energy"] is None and ud["uparam"] is None


def test_fingerprint_dedup(tmp_path):
    sysd = scout_select.load_system(_write_system(tmp_path, "s", nframes=3))
    fps = scout_select.system_fingerprints(sysd)
    assert len(fps) == 3
    assert scout_select.frame_fingerprint(sysd["box"][0], sysd["coord"][0]) in fps


def test_labeled_types_follow_their_own_type_map(tmp_path, monkeypatch):
    """A system stored as Mg Si O must not be read with the workflow order Ca Mg Si O."""
    _write_system(tmp_path, "init", nframes=4, natoms=3, types=[0, 1, 2],
                  type_map=["Mg", "Si", "O"])
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Ca", "Mg", "Si", "O"], "init_data_prefix": str(tmp_path),
             "init_data_sys": ["init"]}
    pool = scout_select.load_pool(jdata, 0)
    assert pool[0]["atom_types"].tolist() == [1, 2, 3]


def test_frames_carry_what_the_model_predicted(tmp_path):
    """The energy of a frame comes from the LAMMPS log, its mean force norm
    from the dumps: what the physical-quantity coverage is judged on."""
    task = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    forces = np.zeros((10, 4, 3))
    forces[:, 1] = [3.0, 4.0, 0.0]  # one atom in four with a force of norm 5
    energy = np.arange(10) - 40.0
    _write_traj(task, nframes=10, seed=1, forces=forces, energy=energy)
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert np.allclose(system["model_energy"], energy / 4)  # per atom
    assert np.allclose(system["model_force_norm"], 5.0 / 4)  # mean over the atoms
    tail = scout_select.load_modd_frames(task, ["Fe"], skip=50)  # steps 50, ..., 100
    assert np.allclose(tail["model_energy"], energy[4:] / 4)
    assert np.allclose(tail["model_force_norm"], 5.0 / 4)
    # the log of a job resumed from a restart holds a second block with the
    # steps of the second attempt: they line up by the timestep
    with open(os.path.join(task, "model_devi.log"), "a") as fp:
        fp.write("   Step          Temp          PotEng          KinEng         TotEng"
                 "          Press          Volume\n")
        for f in range(4, 10):
            fp.write(f"{10 * (f + 1):>10d}   300.0   {energy[f] - 1.0:14.8f}"
                     f"      1.5000000   {energy[f] + 0.5:14.8f}   1000.0000    469.30558\n")
        fp.write("Loop time of 2.1 on 1 procs for 1000 steps with 4 atoms\n")
    resumed = scout_select.load_modd_frames(task, ["Fe"])
    assert np.allclose(resumed["model_energy"][:4], energy[:4] / 4)
    assert np.allclose(resumed["model_energy"][4:], (energy[4:] - 1.0) / 4)
    # dumps without force columns: the forces cannot be judged, the energies can
    _write_traj(task, nframes=10, seed=1)
    plain = scout_select.load_modd_frames(task, ["Fe"])
    assert plain["model_force_norm"] is None and plain["model_energy"] is not None
    # and without a log either there is nothing to judge
    os.remove(os.path.join(task, "model_devi.log"))
    plain = scout_select.load_modd_frames(task, ["Fe"])
    assert plain["model_energy"] is None
    # a call that only wants the features does not parse them
    _write_traj(task, nframes=10, seed=1, forces=forces, energy=energy)
    bare = scout_select.load_modd_frames(task, ["Fe"], model_quantities=False)
    assert bare["model_energy"] is None and bare["model_force_norm"] is None


def test_frames_before_skip_are_not_screened(tmp_path, monkeypatch):
    task = os.path.join("iter.000000", "01.model_devi", "task.000.000000")
    _write_traj(os.path.join(tmp_path, task), nframes=10)  # steps 10, 20, ..., 100
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "model_devi_skip": 50}
    pool = scout_select.load_pool(jdata, 0)
    assert pool[0]["steps"].tolist() == [50, 60, 70, 80, 90, 100]
    assert pool[0]["frame_idx"].tolist() == [4, 5, 6, 7, 8, 9]  # frame number in the file
    # a job-level skip overrides the workflow-wide one
    jdata["model_devi_jobs"] = [{"model_devi_skip": 70}]
    assert scout_select.screening_skip(jdata, 0) == 70
    assert scout_select.screening_skip(jdata, 3) == 50  # no such job: workflow value


# ---------------------------------------------------------------- selection core


def test_selection_convergence_and_metrics():
    rng = np.random.default_rng(0)
    n = 60
    feats = rng.normal(size=(n, 8))
    ref = scout_select._fit_reference(feats)
    energy = rng.normal(size=n)
    force_norms = np.abs(rng.normal(size=n)) + 0.5
    thresholds = {"hull_coverage": 0.5, "kde_js": 0.3}
    idx, traj = scout_select.select_minimal_subset(
        feats, ref, thresholds, energy=energy, force_norms=force_norms
    )
    assert len(idx) <= n
    assert 0.001 - 1e-9 <= len(idx) / n <= 1.0 + 1e-9
    assert any(ok for _, _, ok in traj)
    assert traj[-1][0] >= 0.001 - 1e-9  # never below the lower bound
    m_full = scout_select.evaluate_metrics(np.arange(n), ref, feats, energy,
                                           force_norms, None)
    assert m_full["kde_js"] < 0.05
    assert m_full["hull_coverage"] == 1.0


def _record_search(monkeypatch, n, failing=()):
    """Stand-ins for the selection and the metrics: every fraction passes
    except those in `failing`; returns the list of fractions tried."""
    tried = []

    def fake_metrics(sel_idx, *_args, **_kw):
        frac = len(sel_idx) / n
        tried.append(round(frac, 6))
        return {"kde_js": 1.0 if any(abs(frac - f) < 1e-9 for f in failing) else 0.0}

    monkeypatch.setattr(scout_select, "select_frames",
                        lambda feats, n_sel, **kw: np.arange(n_sel))
    monkeypatch.setattr(scout_select, "evaluate_metrics", fake_metrics)
    return tried


N = 1000  # every fraction of the search is a whole number of frames
REF = {"pcs_2d": None}  # the selection is replaced; only the key is looked at


def test_search_goes_down_to_one_percent_then_in_tenth_percent_steps(monkeypatch):
    tried = _record_search(monkeypatch, N)
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    # 20% passes at once; then 1% steps down to exactly 1%, then 0.1% steps
    # down to exactly 0.1%
    assert tried == ([0.2] + [round(0.2 - 0.01 * i, 6) for i in range(1, 20)]
                     + [round(0.01 - 0.001 * i, 6) for i in range(1, 10)])
    assert tried[-2:] == [0.002, 0.001]
    assert len(idx) == 1 and all(ok for _, _, ok in traj)


def test_search_stops_at_the_first_failing_fraction(monkeypatch):
    tried = _record_search(monkeypatch, N, failing=(0.07,))
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    assert tried[-2:] == [0.08, 0.07]
    assert len(idx) == 80  # the last passing fraction before the failure
    assert [ok for _, _, ok in traj] == [True] * (len(tried) - 1) + [False]


def test_search_stops_inside_the_tenth_percent_range(monkeypatch):
    tried = _record_search(monkeypatch, N, failing=(0.004,))
    idx, _traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    assert tried[-2:] == [0.005, 0.004]
    assert len(idx) == 5


def test_search_starts_from_the_first_passing_coarse_fraction(monkeypatch):
    tried = _record_search(monkeypatch, N, failing=(0.2,))
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    assert tried[:3] == [0.2, 0.4, 0.39]  # 20% fails, 40% is the first to pass
    # walking down from 40% meets 20% again, which fails again
    assert tried[-2:] == [0.21, 0.2] and len(idx) == 210
    assert [ok for _, _, ok in traj][:2] == [False, True]
    # nothing passes: everything is kept
    tried = _record_search(monkeypatch, N, failing=(0.2, 0.4, 0.6, 0.8, 1.0))
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    assert tried == [0.2, 0.4, 0.6, 0.8, 1.0] and len(idx) == N
    assert not any(ok for _, _, ok in traj)


def test_coarse_steps_still_land_exactly_on_one_percent(monkeypatch):
    tried = _record_search(monkeypatch, N)
    scout_select.select_minimal_subset(np.zeros((N, 3)), REF, {"kde_js": 0.5},
                                       tolerance=5.0)
    # 5% steps from 20% would overshoot 1%: the last one is shortened
    assert tried[:6] == [0.2, 0.15, 0.1, 0.05, 0.01, 0.009]


# ---------------------------------------------------------------- metric definitions


def _rectangle_pool(n=4000, seed=0):
    """Frames spread uniformly over a 1 x 0.6 rectangle, features = the two
    coordinates."""
    feats = np.random.default_rng(seed).random((n, 2)) * [1.0, 0.6]
    return feats, scout_select._fit_reference(feats, "scout")


def test_scout_hull_coverage_is_the_pool_fraction_inside_the_selection_hull():
    feats, ref = _rectangle_pool()
    # the frames of a rectangle in the middle of the pool
    lo, hi = np.array([0.31, 0.186]), np.array([0.69, 0.414])
    central = np.flatnonzero(np.all((feats >= lo) & (feats <= hi), axis=1))
    m = scout_select.evaluate_metrics(central, ref, feats, None, None, None)
    # the hull of the selection is that rectangle: it covers exactly the
    # pool frames inside it and nothing outside
    assert m["hull_coverage"] == pytest.approx(len(central) / len(feats), abs=0.003)
    assert m["hull_coverage"] == pytest.approx(0.38 * 0.228 / 0.6, abs=0.005)
    # about the 8 x 8 grid cells the rectangle spans, of 20 x 20
    assert 0.12 <= m["grid_coverage"] <= 0.20
    assert 0.0 <= m["kde_js"] <= 1.0
    # every selection lies inside the pool's own hull: that direction would
    # give 1.0 for any selection and could not tell selections apart
    assert m["hull_coverage"] < 0.95


def test_scout_hull_coverage_degenerate_selections():
    feats, ref = _rectangle_pool()
    metrics = scout_select.evaluate_metrics
    corner = np.flatnonzero(np.all(feats < [0.04, 0.024], axis=1))[:3]
    assert len(corner) == 3
    assert metrics(corner[:2], ref, feats, None, None, None)["hull_coverage"] is None
    # three frames of a corner enclose almost nothing of the pool
    assert metrics(corner, ref, feats, None, None, None)["hull_coverage"] < 0.01
    # the whole pool
    assert metrics(np.arange(len(feats)), ref, feats, None, None, None)["hull_coverage"] == 1.0
    # three frames on a line span no area
    feats[:3] = [[0.1, 0.06], [0.2, 0.12], [0.3, 0.18]]
    ref = scout_select._fit_reference(feats, "scout")
    assert metrics(np.arange(3), ref, feats, None, None, None)["hull_coverage"] == 0.0
    # a threshold on a metric that is None is satisfied
    assert scout_select.check_thresholds({"hull_coverage": None}, {"hull_coverage": 0.95})


def test_scout_coverage_metrics_of_the_whole_pool():
    feats, ref = _rectangle_pool(n=2000)
    m = scout_select.evaluate_metrics(np.arange(len(feats)), ref, feats, None, None, None)
    assert m["hull_coverage"] == 1.0 and m["grid_coverage"] == 1.0
    assert m["kde_js"] == pytest.approx(0.0, abs=1e-9)  # no subsampling below 3000 frames


def test_scout_reference_dimension_follows_the_explained_variance():
    rng = np.random.default_rng(0)
    n = 3000
    # two well separated clouds: PC1-PC2 explain most of the variance
    cloud = np.vstack([rng.normal(size=(n // 2, 20)) + 3.0,
                       rng.normal(size=(n // 2, 20)) - 3.0])
    feats = cloud @ rng.normal(size=(20, 20))
    ref = scout_select._fit_reference(feats, "scout")
    assert ref["dim"] == 2 and ref["pcs_2d"].shape == (n, 2)
    assert ref["pca"].explained_variance_ratio_[:2].sum() >= 0.6
    # isotropic noise: the metrics are taken in three dimensions
    feats = rng.normal(size=(n, 60))
    ref = scout_select._fit_reference(feats, "scout")
    assert ref["dim"] == 3
    m = scout_select.evaluate_metrics(rng.choice(n, 400, replace=False), ref, feats,
                                      None, None, None)
    assert 0.0 <= m["hull_coverage"] <= 1.0 and 0.0 <= m["kde_js"] <= 1.0


def test_kmeans_representatives_ignore_the_column_order():
    rng = np.random.default_rng(3)
    feats = rng.normal(size=(300, 20))
    perm = rng.permutation(20)
    a = scout_select.kmeans_representatives([feats], 12, 42)
    b = scout_select.kmeans_representatives([feats[:, perm]], 12, 42)
    assert a == b and len(a) == 12


def test_allocate_clusters():
    assert scout_select.allocate_clusters(10, [80, 20]) == [8, 2]
    # a one-frame pool keeps one cluster, the rest follows the sizes
    assert scout_select.allocate_clusters(5, [1, 100]) == [1, 4]
    # never more clusters than frames
    assert scout_select.allocate_clusters(10, [0, 5]) == [0, 5]
    # fewer clusters than pools: the largest pools first
    assert scout_select.allocate_clusters(2, [50, 30, 20]) == [1, 1, 0]
    assert scout_select.allocate_clusters(3, [50, 30, 20]) == [1, 1, 1]


def test_unknown_method_names_the_replacement():
    with pytest.raises(ValueError, match="method 'kmeans' with feature 'soap'"):
        scout_select.method_spec({"method": "soap-pca-kmeans"})


def test_outside_mask():
    rng = np.random.default_rng(5)
    ref = rng.normal(size=(30, 6))
    near = ref[:5] + 0.001 * rng.normal(size=(5, 6))   # inside the reference spacing
    far = ref[5:10] + 200.0                             # far from every reference frame
    mask = scout_select.outside_mask(np.concatenate([near, far]), ref)
    assert mask.tolist() == [False] * 5 + [True] * 5
    # a single reference frame cannot span a region
    assert scout_select.outside_mask(near, ref[:1]).all()


# ---------------------------------------------------------------- screening


# ---------------------------------------------------------------- legacy and scout metrics


def test_legacy_metrics_are_the_default_and_unchanged():
    """Runs with existing parameters keep the definitions of the first release."""
    assert scout_select.method_spec({})["metrics"] == "legacy"
    assert scout_select.method_spec({"metrics": "scout"})["metrics"] == "scout"
    with pytest.raises(ValueError, match="unknown metrics"):
        scout_select.method_spec({"metrics": "Scout"})
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(600, 6))
    ref = scout_select._fit_reference(feats)
    assert "metrics" not in ref and ref["pca"].n_components_ == 2
    assert ref["pcs_2d"] is ref["pcs"]
    # the legacy hull coverage asks whether the selected frames lie inside
    # the pool's hull, which they always do
    for sel in (rng.choice(600, 3, replace=False), rng.choice(600, 50, replace=False)):
        m = scout_select.evaluate_metrics(sel, ref, feats, None, None, None)
        assert m["hull_coverage"] == 1.0
    assert scout_select._grid_coverage.__defaults__ == (10,)
    assert scout_select._kde_js.__defaults__ == (20,)


def test_scout_kde_bandwidth_is_never_narrower_than_the_grid_spacing():
    bandwidth = scout_select._scout_kde_bandwidth
    scott = 3000 ** (-1 / 6)
    assert bandwidth(3000, 2, 0.01) == pytest.approx(scott)
    assert bandwidth(3000, 2, 3.2) == 3.2  # the pool of the project: 0.26 against 3.2
    assert bandwidth(300, 3, 0.01) == pytest.approx(300 ** (-1 / 7))


@pytest.mark.parametrize("pool_kind", ["two clouds", "wide tails"])
def test_scout_kde_has_no_floor_for_a_selection_distributed_like_the_pool(pool_kind):
    """A selection that is a random share of the pool differs from it by
    sampling noise only: the KDE divergence must stay near 0 whatever the
    sizes. With Scott's bandwidth alone, a kernel far narrower than the
    grid spacing turned that noise into 0.19 for 3000 frames."""
    rng = np.random.default_rng(0)
    n = 20000
    if pool_kind == "two clouds":  # bandwidth from Scott's rule
        cloud = np.vstack([rng.normal(size=(n // 2, 6)) + 3.0,
                           rng.normal(size=(n // 2, 6)) - 3.0])
        feats = cloud @ rng.normal(size=(6, 6))
    else:  # heavy tails stretch the PC plane: the bandwidth is the grid spacing
        feats = rng.standard_t(df=2, size=(n, 2))
    ref = scout_select._fit_reference(feats, "scout")
    assert ref["dim"] == 2

    def kde_js(sel):
        return scout_select.evaluate_metrics(sel, ref, feats, None, None, None)["kde_js"]

    assert kde_js(np.arange(n)) == 0.0  # the selection is the pool
    for size in (3000, 500):
        sel = np.sort(rng.choice(n, size, replace=False))
        assert kde_js(sel) < 0.01, (pool_kind, size, kde_js(sel))
    # a selection from one half of the pool (by the first PC) is still told
    # apart (not checked on the heavy-tailed pool: its few extreme frames
    # stretch the grid so much that little resolution is left)
    half = np.flatnonzero(ref["pcs"][:, 0] < np.median(ref["pcs"][:, 0]))
    assert kde_js(half) > (0.1 if pool_kind == "two clouds" else 0.01)


def test_scout_grid_follows_the_size_of_the_pool():
    n_bins = scout_select._scout_n_bins
    assert [n_bins(n) for n in (1, 500, 512)] == [10, 10, 10]
    assert n_bins(513) == 11
    assert [n_bins(n) for n in (14_472, 198_990, 2_000_000)] == [15, 19, 22]
    feats = np.random.default_rng(0).normal(size=(1500, 5))  # 1500 frames -> 12 per axis
    ref = scout_select._fit_reference(feats, "scout")
    cache = scout_select._scout_pool_grid(ref)
    assert all(len(e) == 13 for e in cache["edges"])
    assert cache["full_hist"].shape == (12,) * ref["dim"]


def test_scout_grid_coverage_counts_the_occupied_cells_of_the_pool():
    cache = {"edges": [np.linspace(0, 1, 3), np.linspace(0, 1, 3)],
             # the pool holds no frame in the cell (0, 1)
             "full_hist": np.array([[1.0, 0.0], [1.0, 1.0]]),
             "full_occupied": 3}
    sel = np.array([[0.1, 0.1], [0.9, 0.9]])
    assert scout_select._scout_grid_coverage(cache, sel) == pytest.approx(2 / 3)
    assert scout_select._scout_grid_coverage(cache, sel[:1]) == pytest.approx(1 / 3)


@pytest.mark.parametrize("metrics", ["legacy", "scout"])
def test_representative_method_runs_with_both_metric_definitions(
        tmp_path, monkeypatch, metrics):
    _coords_as_features(monkeypatch)
    _write_traj(os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000"),
                nframes=10, seed=1)
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "representative", "feature": "dp",
                              "metrics": metrics}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert report["metrics"] == metrics
    assert len(candidates) == report["n_candidates"] > 0
    model = report["groups"]["natoms=4"]["models"][0]
    assert 0 < model["fraction"] <= 1.0 and model["trajectory"]
    if metrics == "scout":  # where the thresholds were evaluated
        assert {"dim", "pc_variance", "grid_bins"} <= set(model)
    else:
        assert not {"dim", "pc_variance", "grid_bins"} & set(model)


def test_frames_with_the_same_atom_count_are_screened_together(tmp_path, monkeypatch):
    """Two 4-atom trajectories form one pool, a 6-atom trajectory another."""
    _coords_as_features(monkeypatch)
    base = os.path.join(tmp_path, "iter.000000", "01.model_devi")
    _write_traj(os.path.join(base, "task.000.000000"), nframes=10, seed=1)
    _write_traj(os.path.join(base, "task.001.000000"), nframes=10, seed=2)
    _write_traj(os.path.join(base, "task.002.000000"), nframes=6, natoms=6, seed=3)
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "representative", "feature": "dp", "seed": 1,
                              "kde_js": 0.4}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert sorted(report["groups"]) == ["natoms=4", "natoms=6"]
    assert report["n_candidates"] == len(candidates)
    # the 4-atom group: one selection over the 20 frames of both trajectories
    tasks = [os.path.join("iter.000000", "01.model_devi", "task.000.000000"),
             os.path.join("iter.000000", "01.model_devi", "task.001.000000")]
    pool = np.concatenate([scout_select.load_modd_frames(t, ["Fe"])["coord"] for t in tasks])
    idx, _traj = scout_select.select_minimal_subset(
        pool, scout_select._fit_reference(pool), {"kde_js": 0.4}, seed=1)
    expected = {(tasks[int(i) // 10], int(i) % 10) for i in idx}
    picked = {(c["task"], c["frame"]) for c in candidates if c["sys_idx"] in (0, 1)}
    assert picked == expected
    assert len(report["groups"]["natoms=4"]["models"]) == 1  # one record for the whole group
    assert all(c["sys_idx"] in (0, 1, 2) for c in candidates)


@pytest.mark.parametrize("method", ["outside-kmeans", "outside-representative"])
def test_outside_methods_keep_only_frames_outside_the_reference(tmp_path, monkeypatch, method):
    _coords_as_features(monkeypatch)
    rng = np.random.default_rng(7)
    ref_coords = rng.random((12, 12)) * 4
    _write_system(tmp_path, "ref", nframes=12, seed=7, coords=ref_coords)
    # frames 0-4 next to reference frames (inside), frames 5-9 far away (outside)
    new_coords = np.concatenate([ref_coords[:5] + 0.01, ref_coords[5:10] + 50.0])
    _write_traj(os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000"),
                nframes=10, coords=new_coords)
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": ["ref"],
             "fp_task_max": 10,
             "scout_select": {"method": method, "feature": "dp", "seed": 1, "n_clusters": 10}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    group = report["groups"]["natoms=4"]
    assert group["n_frames"] == 10 and group["n_duplicates"] == 0
    assert group["n_inside_reference"] == 5 and group["n_pool"] == 5
    frames = sorted(c["frame"] for c in candidates)
    assert all(5 <= f <= 9 for f in frames)
    if method == "outside-kmeans":
        assert frames == [5, 6, 7, 8, 9]  # as many clusters as outside frames
    else:
        assert 1 <= len(frames) <= 5


def test_kmeans_without_outside_filter_sees_every_frame(tmp_path, monkeypatch):
    _coords_as_features(monkeypatch)
    rng = np.random.default_rng(7)
    ref_coords = rng.random((12, 12)) * 4
    _write_system(tmp_path, "ref", nframes=12, seed=7, coords=ref_coords)
    new_coords = np.concatenate([ref_coords[:5] + 0.01, ref_coords[5:10] + 50.0])
    _write_traj(os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000"),
                nframes=10, coords=new_coords)
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": ["ref"],
             "fp_task_max": 10,
             "scout_select": {"method": "kmeans", "feature": "dp", "seed": 1, "n_clusters": 10}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert sorted(c["frame"] for c in candidates) == list(range(10))
    assert "n_inside_reference" not in report["groups"]["natoms=4"]


def test_frames_identical_to_labeled_ones_are_dropped(tmp_path, monkeypatch):
    _coords_as_features(monkeypatch)
    rng = np.random.default_rng(11)
    shared = rng.random((6, 12)) * 4
    _write_system(tmp_path, "ref", nframes=6, seed=11, coords=shared)
    _write_traj(os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000"),
                nframes=6, coords=shared, cell=5.0)  # same box as the reference
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": ["ref"],
             "fp_task_max": 10,
             "scout_select": {"method": "kmeans", "feature": "dp", "seed": 1, "n_clusters": 10}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert candidates == []
    assert report["groups"]["natoms=4"]["n_duplicates"] == 6


def test_committee_models_are_united(tmp_path, monkeypatch):
    """feature dp with several models: every model's selection goes into the candidates."""
    base = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    _write_traj(os.path.join(base), nframes=10, seed=1)
    _models(tmp_path, 0, ("graph.000.pth", "graph.001.pth"))
    calls = []

    def fake(system, model_path):
        calls.append(os.path.basename(model_path))
        return np.asarray(system["coord"], dtype=float).copy()

    monkeypatch.setattr(scout_select, "compute_descriptors", fake)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "kmeans", "feature": "dp", "seed": 1, "n_clusters": 3}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert sorted(calls) == ["graph.000.pth", "graph.001.pth"]
    assert len(report["groups"]["natoms=4"]["models"]) == 2
    assert len(candidates) == 3
    assert all(1 <= len(c["models"]) <= 2 for c in candidates)


# ---------------------------------------------------------------- feature cache


def test_feature_cache_follows_the_trajectory_content(tmp_path, monkeypatch):
    """dpgen reuses task names: a regenerated trajectory must not hit the
    cache of the old one, even with the same number of frames."""
    calls = []
    monkeypatch.setattr(
        scout_select, "soap_features",
        lambda system, settings, n_jobs=None: calls.append(1)
        or np.asarray(system["coord"], dtype=np.float32),
    )
    settings = {"key": "soap|Fe", "species": [26], "r_cut": 6.0, "n_max": 8, "l_max": 6}
    task = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    cache = os.path.join(tmp_path, "cache")
    os.makedirs(cache)

    def load():
        return scout_select.cached_soap_features(
            task, scout_select.load_modd_frames(task, ["Fe"]), settings, cache)

    _write_traj(task, nframes=5, seed=1)
    first, hit = load()
    assert not hit and len(calls) == 1
    again, hit = load()
    assert hit and len(calls) == 1 and np.array_equal(first, again)

    _write_traj(task, nframes=5, seed=2)  # same task name, new trajectory
    third, hit = load()
    assert not hit and len(calls) == 2 and not np.array_equal(first, third)

    # labeled systems are keyed by their frames
    labeled = scout_select.load_system(_write_system(tmp_path, "lab", nframes=4))
    _f, hit = scout_select.cached_soap_features("labeled:lab", labeled, settings, cache)
    assert not hit and len(calls) == 3
    _f, hit = scout_select.cached_soap_features("labeled:lab", labeled, settings, cache)
    assert hit and len(calls) == 3


def test_feature_cache_holds_whole_trajectories_whatever_the_skip(tmp_path, monkeypatch):
    """A run with another model_devi_skip must reuse the cache, not replace it
    (each run then computed every trajectory again)."""
    calls = []
    monkeypatch.setattr(
        scout_select, "soap_features",
        lambda system, settings, n_jobs=None: calls.append(system["coord"].shape[0])
        or np.arange(system["coord"].shape[0] * 3, dtype=np.float32).reshape(-1, 3),
    )
    settings = {"key": "soap|Fe", "species": [26], "r_cut": 6.0, "n_max": 8, "l_max": 6}
    task = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    cache = os.path.join(tmp_path, "cache")
    os.makedirs(cache)

    def load(skip):
        return scout_select.cached_soap_features(
            task, scout_select.load_modd_frames(task, ["Fe"], skip=skip), settings, cache)

    _write_traj(task, nframes=10, seed=1)  # steps 10, 20, ..., 100
    whole, hit = load(0)
    assert not hit and calls == [10] and whole.shape == (10, 3)
    files = os.listdir(cache)
    tail, hit = load(50)  # steps 50, 60, ..., 100
    assert hit and calls == [10] and np.array_equal(tail, whole[4:])
    head, hit = load(25)  # steps 30, ..., 100
    assert hit and calls == [10] and np.array_equal(head, whole[2:])
    assert os.listdir(cache) == files  # one file, still the whole trajectory
    again, hit = load(0)
    assert hit and calls == [10] and np.array_equal(again, whole)
    # a cache written per part (151 rows for a skip of 500, as before) is replaced
    fn = os.path.join(cache, files[0])
    np.save(fn, whole[:6])
    tail, hit = load(50)
    assert not hit and calls == [10, 10] and np.array_equal(tail, whole[4:])
    whole_again, hit = load(0)
    assert hit and calls == [10, 10] and np.array_equal(whole_again, whole)


def test_physical_coverage_is_on_by_default():
    spec = scout_select.method_spec({})
    assert spec["physical"] is True
    assert spec["thresholds"] == {"energy_wasserstein": 0.12, "force_wasserstein": 0.25}
    spec = scout_select.method_spec({"energy_wasserstein": 0.05, "hull_coverage": 0.9})
    assert spec["thresholds"]["energy_wasserstein"] == 0.05
    off = scout_select.method_spec({"physical": False, "force_wasserstein": 0.05,
                                    "hull_coverage": 0.9})
    assert off["physical"] is False and off["thresholds"] == {"hull_coverage": 0.9}


@pytest.mark.parametrize("physical,expected", [(True, "more than one"), (False, 1)])
def test_representative_search_stops_at_the_physical_coverage(tmp_path, monkeypatch,
                                                               physical, expected):
    """Two kinds of frames in the pool, soft and hard ones (by the forces the
    model gave them). One frame per kind covers the structures; with the
    physical coverage on, a selection of a single kind is refused however
    well it covers the structures."""
    _coords_as_features(monkeypatch)
    task = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    rng = np.random.default_rng(0)
    # two structures, ten frames each, every frame a little different (identical
    # frames would be dropped as duplicates)
    coords = (np.vstack([np.tile(rng.random(12), (10, 1)), np.tile(rng.random(12), (10, 1))])
              + rng.normal(scale=0.01, size=(20, 12)))
    forces = np.zeros((20, 4, 3))
    forces[:10, :, :] = 0.25   # mean force norm 0.433 on a soft frame
    forces[10:, :, :] = 1.25   # 2.165 on a hard one
    _write_traj(task, nframes=20, coords=coords, forces=forces, energy=np.linspace(-4, -3, 20))
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "representative", "feature": "dp", "physical": physical,
                              "force_wasserstein": 0.05}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert report["physical"] is physical
    group = report["groups"]["natoms=4"]
    assert group["n_physical"] == (2 if physical else 0)
    assert (len(candidates) > 1) if physical else (len(candidates) == expected)
    tried = group["models"][0]["trajectory"]
    if physical:
        assert all("force_wasserstein" in t["metrics"] for t in tried)
        # the one-frame selection is structurally fine and refused by the forces alone
        assert group["n_pool"] == 20
        last = tried[-1]
        assert last["metrics"]["hull_coverage"] == 1.0 and not last["passed"]
        assert last["metrics"]["force_wasserstein"] > 0.05
    else:
        # the method as it was: the forces are never looked at
        assert group["n_pool"] == 20
        assert all("force_wasserstein" not in t["metrics"] for t in tried)
        assert group["fraction"] == pytest.approx(1 / 20)  # one frame of the twenty


@pytest.mark.parametrize("physical", [True, False])
def test_kmeans_with_physical_coverage_spreads_like_the_pool(tmp_path, monkeypatch,
                                                             physical):
    """The pool is a quarter soft frames and three quarters hard ones (by the
    forces the model gave them). With the physical coverage on, so is the
    selection: the strata get shares by size."""
    _coords_as_features(monkeypatch)
    base = os.path.join(tmp_path, "iter.000000", "01.model_devi")
    _write_traj(os.path.join(base, "task.000.000000"), nframes=10, seed=1,
                forces=np.full((10, 4, 3), 0.25), energy=np.full(10, -4.0))
    _write_traj(os.path.join(base, "task.001.000000"), nframes=30, seed=2,
                forces=np.full((30, 4, 3), 0.75), energy=np.full(30, -2.0))
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "kmeans", "feature": "dp", "n_clusters": 8,
                              "physical": physical}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert len(candidates) == 8
    # the selection is judged by the metrics in either case
    metrics = report["groups"]["natoms=4"]["models"][0]["metrics"]
    n_soft = sum(1 for c in candidates if c["sys_idx"] == 0)
    if physical:
        assert n_soft == 2
        assert metrics["force_wasserstein"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["energy_wasserstein"] == pytest.approx(0.0, abs=1e-6)
    else:  # the method as it was: the forces play no part
        assert "force_wasserstein" not in metrics
        assert "energy_wasserstein" not in metrics


def test_physical_strata_follow_the_quantities():
    values = np.array([[0.0, 0.0]] * 10 + [[10.0, 0.0]] * 30 + [[0.0, 10.0]] * 60)
    strata, n = scout_select._physical_strata(values, 30, seed=42)
    assert n == 3 and sorted(np.bincount(strata).tolist()) == [10, 30, 60]
    one, n = scout_select._physical_strata(np.zeros((5, 2)), 30, seed=42)
    assert n == 1 and one.tolist() == [0] * 5


# ---------------------------------------------------------------- candidate task dirs


def test_candidate_task_dirs_hold_the_named_frames(tmp_path, monkeypatch):
    """make_fp's candidate dirs carry POSCAR / conf.dump / job.json of exactly
    the frame each candidate names (candidate paths are relative to the run
    root, so nothing in the loop may change directory)."""
    pytest.importorskip("dpdispatcher")  # dpgen.generator.run needs it
    import dpdata
    from dpgen.generator import run as R

    base = os.path.join(tmp_path, "iter.000000", "01.model_devi")
    _write_traj(os.path.join(base, "task.000.000000"), nframes=8, seed=1)
    _write_traj(os.path.join(base, "task.001.000000"), nframes=8, seed=5)
    for t in ("task.000.000000", "task.001.000000"):
        json.dump({"ensemble": "npt", "press": 1.0},
                  open(os.path.join(base, t, "job.json"), "w"))
    candidates = [
        {"task": "iter.000000/01.model_devi/task.000.000000", "frame": 5, "sys_idx": 0},
        {"task": "iter.000000/01.model_devi/task.000.000000", "frame": 1, "sys_idx": 0},
        {"task": "iter.000000/01.model_devi/task.001.000000", "frame": 7, "sys_idx": 1},
    ]
    monkeypatch.setattr(
        R, "_scout_select_run",
        lambda index, jdata, mdata: (candidates, {"n_pool_systems": 2, "n_pool_frames": 16}))
    monkeypatch.chdir(tmp_path)
    tasks = R._make_fp_scout_configs(0, {"fp_task_max": 10, "type_map": ["Fe"]}, {})
    assert [os.path.basename(t) for t in tasks] == [
        "task.000.000000", "task.000.000001", "task.001.000000"]
    for task, cand in zip(tasks, candidates):
        assert os.path.isabs(task)
        poscar = dpdata.System(os.path.join(task, "POSCAR"), fmt="vasp/poscar").data
        dump = dpdata.System(os.path.join(tmp_path, cand["task"], "all.lammpstrj"),
                             fmt="lammps/dump", type_map=["Fe"]).data
        assert np.allclose(poscar["coords"][0], dump["coords"][cand["frame"]], atol=1e-6)
        assert np.allclose(poscar["cells"][0], dump["cells"][cand["frame"]], atol=1e-6)
        assert os.path.getsize(os.path.join(task, "conf.dump")) > 0
        assert os.path.islink(os.path.join(task, "job.json"))
        assert open(os.path.join(task, "job.json")).read().startswith("{")
    assert sorted(os.listdir(tasks[0])) == ["POSCAR", "conf.dump", "job.json"]


def test_candidate_without_trajectory_is_an_error(tmp_path, monkeypatch):
    pytest.importorskip("dpdispatcher")
    from dpgen.generator import run as R

    candidates = [{"task": "iter.000000/01.model_devi/task.000.000009", "frame": 3,
                   "sys_idx": 9}]
    monkeypatch.setattr(R, "_scout_select_run", lambda *a: (candidates, {}))
    monkeypatch.chdir(tmp_path)
    os.makedirs(os.path.join("iter.000000", "01.model_devi"))
    with pytest.raises(RuntimeError, match="no trajectory dump found"):
        R._make_fp_scout_configs(0, {"fp_task_max": 10, "type_map": ["Fe"]}, {})


# ---------------------------------------------------------------- two-stage barostat


TWO_STAGE = [  # ensemble, pressure coupling of the first stage, axis of the second
    ("npt+npt-x", "iso", "x"), ("npt+npt-y", "iso", "y"), ("npt+npt-z", "iso", "z"),
    ("npt-i+npt-x", "iso", "x"), ("npt-iso+npt-x", "iso", "x"),
    ("npt-a+npt-x", "aniso", "x"), ("npt-a+npt-y", "aniso", "y"),
    ("npt-a+npt-z", "aniso", "z"), ("npt-aniso+npt-z", "aniso", "z"),
    ("npt-t+npt-x", "tri", "x"), ("npt-t+npt-y", "tri", "y"),
    ("npt-t+npt-z", "tri", "z"), ("npt-tri+npt-y", "tri", "y"),
]


@pytest.mark.parametrize("ensemble,coupling,axis", TWO_STAGE)
def test_two_stage_ensemble_runs_the_first_stage_then_the_uniaxial_barostat(
        ensemble, coupling, axis):
    from dpgen.generator.lib.lammps import make_lammps_input

    text = make_lammps_input(
        ensemble, "conf.lmp", ["graph.000.pb"], nsteps=2000, dt=0.002, neidelay=10,
        trj_freq=10, mass_map=[24.3], temp=300.0, pres=100000.0, jdata={},
        nsteps_eq=500, deepmd_version="1",
    )
    lines = text.splitlines()
    assert "variable        NSTEPS_EQ       equal 500" in lines
    # the step reached before the first stage decides whether it runs at all
    assert "variable        STEP0           equal $(step)" in lines
    step0 = lines.index("variable        STEP0           equal $(step)")
    # first stage: the coupled barostat up to NSTEPS_EQ, as one-line `if` commands
    guard = 'if "${STEP0} < ${NSTEPS_EQ}" then '
    guarded = [ln[len(guard):] for ln in lines if ln.startswith(guard)]
    assert guarded == [
        f'"fix 1 all npt temp ${{TEMP}} ${{TEMP}} ${{TAU_T}} {coupling} '
        f'${{PRES}} ${{PRES}} ${{TAU_P}}"',
        '"run ${NSTEPS_EQ} upto"',
        '"unfix 1"',
    ]
    assert step0 < lines.index(guard + guarded[0])
    assert all(i > step0 for i, ln in enumerate(lines) if ln.startswith(guard))
    # nothing else in the input depends on the stage (no if/endif block: this
    # LAMMPS only accepts the one-line form)
    assert not any(ln.split()[:1] == ["endif"] for ln in lines)
    # second stage: the uniaxial barostat up to NSTEPS, unconditionally
    plain_fix = [ln for ln in lines if ln.startswith("fix ")]
    assert len(plain_fix) == 1
    assert plain_fix[0].rstrip().endswith(f"{axis} ${{PRES}} ${{PRES}} ${{TAU_P}}")
    assert [ln for ln in lines if ln.startswith("run ")] == ["run             ${NSTEPS} upto"]
    assert lines.index(guard + guarded[2]) < lines.index(plain_fix[0])
    # velocities are created once, before the first stage
    assert any(ln.startswith('if "${restart} == 0" then "velocity') for ln in lines)
    assert not any(ln.startswith("velocity") for ln in lines[step0:])


@pytest.mark.parametrize("ensemble", [
    "nvt+npt-x", "nve+npt-x",            # the first stage must be an npt
    "npt-x+npt-a", "npt+npt", "npt-a+npt-t",  # the second must be uniaxial
    "npt+npt-x+npt-y", "npt+", "+npt-x", "npt++npt-x",
])
def test_unknown_two_stage_ensembles_are_rejected(ensemble):
    from dpgen.generator.lib.lammps import make_lammps_input

    with pytest.raises(RuntimeError, match="unknown ensemble"):
        make_lammps_input(
            ensemble, "conf.lmp", ["graph.000.pb"], nsteps=2000, dt=0.002, neidelay=10,
            trj_freq=10, mass_map=[24.3], temp=300.0, pres=100000.0, jdata={},
            nsteps_eq=500, deepmd_version="1",
        )


def test_two_stage_ensemble_is_not_supported_with_pimd():
    from dpgen.generator.lib.lammps import make_lammps_input

    with pytest.raises(RuntimeError, match="not supported with PIMD"):
        make_lammps_input(
            "npt-a+npt-x", "conf.lmp", ["graph.000.pth"], nsteps=2000, dt=0.002,
            neidelay=10, trj_freq=10, mass_map=[24.3], temp=300.0, pres=100000.0,
            jdata={}, nsteps_eq=500, deepmd_version="1", nbeads=4,
        )


def test_two_stage_ensemble_needs_a_valid_skip():
    from dpgen.generator.lib.lammps import make_lammps_input

    common = dict(conf_file="conf.lmp", graphs=["graph.000.pb"], dt=0.002, neidelay=10,
                  trj_freq=10, mass_map=[24.3], temp=300.0, pres=100000.0, jdata={},
                  deepmd_version="1")
    for bad in (None, -1, 2000, 3000):
        with pytest.raises(RuntimeError, match="model_devi_skip"):
            make_lammps_input("npt+npt-y", nsteps=2000, nsteps_eq=bad, **common)
