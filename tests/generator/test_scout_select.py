"""Tests for the SCOUT screening (scout_select).

Synthetic systems with monkeypatched features (no models needed): pool
assembly, type re-indexing, skipped frames, pooling by atom count, the
outside filter, both representative steps, and the two-stage barostat input.
"""

import json
import logging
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
                coords=None, cell=6.0, forces=None, energy=None, thermo=None,
                temp=300.0, press=1000.0):
    """One merged dump with `nframes` frames; timesteps first_step, first_step+step, ...

    forces (nframes, natoms, 3) adds the force columns; energy (nframes,) also
    writes a LAMMPS log with one thermo line per frame (the model's values);
    thermo {keyword: (nframes,)} adds the columns v_th_<keyword> that an
    exploration made with the physical-quantity coverage writes into its dumps;
    temp and press are the constant values of the log's thermo lines.
    """
    os.makedirs(task_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    thermo = {k: np.asarray(v) for k, v in (thermo or {}).items()}
    lines = []
    for f in range(nframes):
        lines.append("ITEM: TIMESTEP")
        lines.append(str(first_step + f * step))
        lines += ["ITEM: NUMBER OF ATOMS", str(natoms), "ITEM: BOX BOUNDS pp pp pp"]
        for i in range(3):
            lines.append(f"0.0 {cell:.6f}")
        lines.append("ITEM: ATOMS id type x y z" + (" fx fy fz" if forces is not None else "")
                     + "".join(f" v_th_{k}" for k in thermo))
        pos = (coords[f].reshape(natoms, 3) if coords is not None
               else rng.random((natoms, 3)) * (cell - 0.5))
        for a in range(natoms):
            ln = f"{a + 1} 1 {pos[a][0]:.6f} {pos[a][1]:.6f} {pos[a][2]:.6f}"
            if forces is not None:
                ln += " " + " ".join(f"{v:.6f}" for v in forces[f][a])
            ln += "".join(f" {v[f]:.6g}" for v in thermo.values())
            lines.append(ln)
    with open(os.path.join(task_dir, "all.lammpstrj"), "w") as fp:
        fp.write("\n".join(lines) + "\n")
    if energy is not None:
        with open(os.path.join(task_dir, "model_devi.log"), "w") as fp:
            fp.write("LAMMPS (30 Sep 2026 - Update 1)\n")
            fp.write("   Step          Temp          PotEng          KinEng         TotEng"
                     "          Press          Volume\n")
            for f in range(nframes):
                fp.write(f"{first_step + f * step:>10d}   {temp:.1f}   {energy[f]:14.8f}"
                         f"      1.5000000   {energy[f] + 1.5:14.8f}   {press:.4f}    469.30558\n")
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


def test_the_labeled_frames_of_earlier_iterations_are_in_the_pool(tmp_path, monkeypatch):
    """dpgen puts the system of the fp data in a directory of its formula below
    02.fp/data.<sys>. On 2026-11-27 the screening of iter 1 of Mg-Ca-Si-O had a
    pool of 1540 systems: its 1536 trajectories and the 4 initial ones; none of
    the 4151 frames labeled in iter 0, so they were no reference to anything."""
    tm = ["Ca", "Mg", "Si", "O"]
    _write_system(tmp_path, "init", nframes=3, natoms=4, type_map=tm)
    # what the fp stage leaves behind: the system of the formula below data.<sys>
    _write_system(tmp_path, os.path.join("iter.000000", "02.fp", "data.004", "Ca4Mg4Si8O24"),
                  nframes=5, natoms=4, seed=2, type_map=tm)
    # a system in data.<sys> itself is found as before
    _write_system(tmp_path, os.path.join("iter.000000", "02.fp", "data.020"),
                  nframes=2, natoms=4, seed=3, type_map=tm)
    # the data of a later iteration is no reference
    _write_system(tmp_path, os.path.join("iter.000002", "02.fp", "data.005", "Ca4Mg4Si8O24"),
                  nframes=7, natoms=4, seed=4, type_map=tm)
    _write_traj(os.path.join(tmp_path, "iter.000001", "01.model_devi", "task.000.000000"), nframes=6)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": tm, "init_data_prefix": str(tmp_path), "init_data_sys": ["init"]}
    pool = scout_select.load_pool(jdata, 1)
    assert [(s["source"], s["name"], s["coord"].shape[0]) for s in pool if s["source"] != "modd"] == [
        ("init", "init", 3),
        ("iter0", "iter0/data.004/Ca4Mg4Si8O24", 5),
        ("iter0", "iter0/data.020", 2)]
    assert [s["source"] for s in pool if s["source"] == "modd"] == ["modd"]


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
    assert np.allclose(system["model_force_max"], 5.0)  # and the largest on one atom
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
    assert bare["model_force_max"] is None and bare["frame_temp"] is None


def test_the_dump_is_the_reference_for_the_energy(tmp_path):
    """An exploration made with the physical-quantity coverage on carries the
    thermo quantities in its dumps: the energy comes from there and the
    LAMMPS log behind it is not consulted."""
    task = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    forces = np.zeros((10, 4, 3))
    forces[:, 1] = [3.0, 4.0, 0.0]
    energy = np.arange(10) - 40.0
    thermo = {"pe": 4.0 * energy, "temp": 300.0 + 10.0 * np.arange(10),
              "press": 1e5 * (1 + np.arange(10))}
    # the log disagrees on purpose
    _write_traj(task, nframes=10, seed=1, forces=forces, energy=energy - 7.0, thermo=thermo)
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert np.allclose(system["model_energy"], energy)  # the dump's, per atom
    assert np.allclose(system["model_force_norm"], 5.0 / 4)
    assert np.allclose(system["frame_temp"], thermo["temp"])  # the log says 300 K
    assert np.allclose(system["frame_press"], thermo["press"])  # and 1000 bar
    tail = scout_select.load_modd_frames(task, ["Fe"], skip=50)  # steps 50, ..., 100
    assert tail["model_energy"].shape == (6,)
    assert np.allclose(tail["model_energy"], energy[4:])
    assert np.allclose(tail["frame_temp"], thermo["temp"][4:])
    # and without any log there is nothing missing
    os.remove(os.path.join(task, "model_devi.log"))
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert np.allclose(system["model_energy"], energy)
    bare = scout_select.load_modd_frames(task, ["Fe"], model_quantities=False)
    assert bare["model_energy"] is None and bare["frame_temp"] is None


def test_dumps_without_the_thermo_columns_fall_back_to_the_log(tmp_path):
    """Trajectories written before the columns existed are judged as before:
    all three quantities from the LAMMPS log."""
    task = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    energy = np.arange(10) - 40.0
    _write_traj(task, nframes=10, seed=1, energy=energy)
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert np.allclose(system["model_energy"], energy / 4)
    assert np.allclose(system["frame_temp"], 300.0)
    assert np.allclose(system["frame_press"], 1000.0)
    # a column that not every frame carries is not trusted: the log serves
    _write_traj(task, nframes=10, seed=1, energy=energy, thermo={"pe": 4.0 * energy})
    fn = os.path.join(task, "all.lammpstrj")
    text = open(fn).read()
    header = "ITEM: ATOMS id type x y z v_th_pe"
    i = text.index(header)
    first = text[i:]  # from the first frame's atom header on
    first, rest = first[:first.index("ITEM: TIMESTEP")], first[first.index("ITEM: TIMESTEP"):]
    first = first.replace(header, "ITEM: ATOMS id type x y z", 1)  # the first frame lost the column
    first = "\n".join(ln.rsplit(" ", 1)[0] for ln in first.splitlines()) + "\n"
    open(fn, "w").write(text[:i] + first + rest)
    assert scout_select._dump_thermo([fn]) == {}
    # and back on a trajectory without the columns and without a log
    os.remove(os.path.join(task, "model_devi.log"))
    _write_traj(task, nframes=10, seed=1)
    assert scout_select.load_modd_frames(task, ["Fe"])["model_energy"] is None


def test_thermo_columns_of_one_file_per_snapshot(tmp_path):
    """model_devi_merge_traj off: one dump file per snapshot, each carrying
    the thermo quantities."""
    task = os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000")
    energy = np.arange(10) - 40.0
    _write_traj(task, nframes=10, seed=1, energy=energy - 7.0,
                thermo={"pe": 4.0 * energy, "temp": np.full(10, 350.0)})
    merged = os.path.join(task, "all.lammpstrj")
    frames = open(merged).read().split("ITEM: TIMESTEP\n")[1:]
    assert len(frames) == 10
    os.remove(merged)
    os.makedirs(os.path.join(task, "traj"))
    for i, frame in enumerate(frames):
        with open(os.path.join(task, "traj", f"frame.{i:06d}.lammpstrj"), "w") as fp:
            fp.write("ITEM: TIMESTEP\n" + frame)
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert system["model_energy"].shape == (10,)
    assert np.allclose(system["model_energy"], energy)  # the dump's
    assert np.allclose(system["frame_temp"], 350.0)
    assert np.allclose(system["frame_press"], 1000.0)  # not dumped: the log serves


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
    """Stand-ins for the selection and the metrics: every share of the pool
    passes except those in `failing` (a container of shares, or a function of
    the share); returns the shares that were evaluated, in order."""
    tried = []

    def fake_metrics(sel_idx, *_args, **_kw):
        frac = len(sel_idx) / n
        tried.append(round(frac, 6))
        if callable(failing):
            fail = failing(frac)
        else:
            fail = any(abs(frac - f) < 1e-9 for f in failing)
        return {"kde_js": 1.0 if fail else 0.0}

    monkeypatch.setattr(scout_select, "select_frames",
                        lambda feats, n_sel, **kw: np.arange(n_sel))
    monkeypatch.setattr(scout_select, "evaluate_metrics", fake_metrics)
    return tried


N = 1000  # every fraction of the search is a whole number of frames
REF = {"pcs_2d": None}  # the selection is replaced; only the key is looked at


def test_search_tries_one_percent_first_and_the_floor_when_it_passes(monkeypatch):
    tried = _record_search(monkeypatch, N)
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    # 1% passes at once: the levels above it are never tried, and neither is
    # anything between 1% and the floor of 0.1%, which passes too
    assert tried == [0.01, 0.001]
    assert len(idx) == 1 and all(ok for _, _, ok in traj)
    assert [f for f, _, _ in traj] == tried


def test_search_quarters_the_range_between_the_floor_and_one_percent(monkeypatch):
    # passes from 0.7% of the pool on
    tried = _record_search(monkeypatch, N, failing=lambda frac: frac < 0.007 - 1e-9)
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    # 1% passes, 0.1% fails; 0.325% (4 frames) and 0.55% (6 frames) fail,
    # 0.775% (8 frames) passes
    assert tried[:5] == [0.01, 0.001, 0.004, 0.006, 0.008]
    # 0.55% fails and 0.775% passes: quartered again; 0.60625% of 1000 frames
    # is 7 frames, which passes (shares are kept to six decimals)
    assert tried[5:] == [0.007] and len(idx) == 7
    visited = [f for f, _, _ in traj]
    assert visited == [0.01, 0.001, 0.00325, 0.0055, 0.00775, 0.006063]
    # what fails and what passes end up less than 0.1% apart
    below = max(f for f, _, ok in traj if not ok and f < visited[-1])
    assert 0 < visited[-1] - below < 0.001


def test_search_quarters_between_one_percent_and_the_next_level(monkeypatch):
    # 1% fails, 20% passes: 40/60/80% are not tried
    tried = _record_search(monkeypatch, N, failing=lambda frac: frac < 0.2 - 1e-9)
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    assert tried[:2] == [0.01, 0.2] and 0.4 not in tried
    # 5.75, 10.5, 15.25% fail; then 16.44, 17.63, 18.81%; then 19.1, 19.4, 19.7%
    assert tried[2:] == [0.058, 0.105, 0.153, 0.165, 0.177, 0.189, 0.192, 0.195, 0.198]
    assert len(idx) == 200
    visited = [f for f, _, _ in traj]
    below = max(f for f, _, ok in traj if not ok and f < visited[-1])
    assert 0 < visited[-1] - below < 0.01  # narrower than the tolerance


def test_search_between_two_neighbouring_levels(monkeypatch):
    # passes from 30% on: 1% and 20% fail, 40% passes
    tried = _record_search(monkeypatch, N, failing=lambda frac: frac < 0.3 - 1e-9)
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    # 25% fails, 30% passes at once, then nothing between 25% and 30% passes
    assert tried == [0.01, 0.2, 0.4, 0.25, 0.3, 0.263, 0.275, 0.288, 0.291, 0.294, 0.297]
    assert len(idx) == 300
    assert [ok for _, _, ok in traj][:5] == [False, False, True, False, True]


def test_search_when_nothing_passes_keeps_everything(monkeypatch):
    tried = _record_search(monkeypatch, N, failing=lambda frac: True)
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    # the levels, 100% included when 80% fails; nothing in between: all fail
    assert tried == [0.01, 0.2, 0.4, 0.6, 0.8, 1.0] and len(idx) == N
    assert not any(ok for _, _, ok in traj)


def test_search_when_only_everything_passes(monkeypatch):
    tried = _record_search(monkeypatch, N, failing=lambda frac: frac < 1.0 - 1e-9)
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((N, 3)), REF, {"kde_js": 0.5})
    assert tried[:6] == [0.01, 0.2, 0.4, 0.6, 0.8, 1.0] and len(idx) == N
    # 80% fails and 100% passes: quartered like any other interval
    assert tried[6:9] == [0.85, 0.9, 0.95] and sum(ok for _, _, ok in traj) == 1


def test_search_ends_on_a_small_pool_where_shares_share_a_selection(monkeypatch):
    # 50 frames: many shares of the pool give the same number of frames
    n = 50
    tried = _record_search(monkeypatch, n, failing=lambda frac: frac < 0.5 - 1e-9)
    idx, traj = scout_select.select_minimal_subset(
        np.zeros((n, 3)), REF, {"kde_js": 0.5})
    # 1% of 50 frames is one frame, 2%: fails like 20% and 40%; 60% passes
    assert tried[:4] == [0.02, 0.2, 0.4, 0.6]
    # 45% (23 frames) fails, 50% (25 frames) passes; 46.25% (24 frames) fails
    assert tried[4:] == [0.46, 0.5, 0.48] and len(idx) == 25 and traj[-1][2]
    # 47.5% and 48.75%, 47.8125% and 48.125% are 24 and 25 frames again:
    # served from the trials above, not computed again
    assert [f for f, _, _ in traj][7:] == [0.475, 0.4875, 0.478125, 0.48125]
    assert len(tried) == 7


def test_search_line_shows_the_bound_of_every_metric(monkeypatch, caplog):
    _record_search(monkeypatch, N)
    with caplog.at_level(logging.INFO, logger="dpgen.generator.lib.scout_select"):
        scout_select.select_minimal_subset(
            np.zeros((N, 3)), REF, {"kde_js": 0.5, "grid_coverage": 0.7})
    lines = [r.getMessage() for r in caplog.records if "frames" in r.getMessage()]
    # the bound of every metric that has a value; grid_coverage has none here
    assert lines[0] == "scout_select: 1% ->     10 frames pass {'kde_js': 0.0 ≤ 0.5} (0s)"
    assert lines[1].startswith("scout_select: 0.1% ->      1 frames pass {'kde_js': 0.0 ≤ 0.5}")


def test_a_line_never_shows_a_value_on_the_other_side_of_its_bound(monkeypatch, caplog):
    """2026-11-26, iter 1 of Mg-Ca-Si-O: "1.297% -> 4662 frames fail {... 'grid_coverage':
    0.5 ≥ 0.5 ...}"; the grid coverage was just below 0.5."""
    def fake_metrics(sel_idx, *_args, **_kw):
        return {"grid_coverage": 0.4996 if len(sel_idx) == 10 else 0.6}  # the trial of 1% fails

    monkeypatch.setattr(scout_select, "select_frames",
                        lambda feats, n_sel, **kw: np.arange(n_sel))
    monkeypatch.setattr(scout_select, "evaluate_metrics", fake_metrics)
    with caplog.at_level(logging.INFO, logger="dpgen.generator.lib.scout_select"):
        idx, traj = scout_select.select_minimal_subset(np.zeros((N, 3)), REF, {"grid_coverage": 0.5})
    lines = [r.getMessage() for r in caplog.records if "frames" in r.getMessage()]
    assert lines[0] == "scout_select: 1% ->     10 frames fail {'grid_coverage': 0.4996 ≥ 0.5} (0s)"
    assert lines[1] == "scout_select: 20% ->    200 frames pass {'grid_coverage': 0.6 ≥ 0.5} (0s)"
    assert all("pass" in ln and "0.6 ≥ 0.5" in ln for ln in lines[2:])  # three digits are enough there
    # the verdicts are those of the real values: 1% fails, and the search ends at 1.2969% (13 frames)
    assert not traj[0][2] and traj[1][2] and len(idx) == 13


def test_shown_metrics_take_as_many_digits_as_the_verdict_needs():
    bounds = {"grid_coverage": 0.5, "kde_js": 0.3}
    # a fail by 0.0004: three digits would make it 0.5
    assert scout_select._shown_metrics({"grid_coverage": 0.4996, "kde_js": 0.0512}, bounds, False) == {
        "grid_coverage": 0.4996, "kde_js": 0.0512}
    # a pass well above the bound keeps three digits
    assert scout_select._shown_metrics({"grid_coverage": 0.50004}, bounds, True) == {"grid_coverage": 0.5}
    # nearer than four digits can tell
    assert scout_select._shown_metrics({"grid_coverage": 0.49996}, bounds, False) == {"grid_coverage": 0.49996}
    # a metric with an upper bound, just above it
    shown = scout_select._shown_metrics({"kde_js": 0.30004}, bounds, False)
    assert shown == {"kde_js": 0.30004} and scout_select.format_metrics(shown, bounds) == "{'kde_js': 0.30004 ≤ 0.3}"


def test_format_metrics():
    values = {"hull_coverage": 0.98, "grid_coverage": 0.68, "kde_js": 0.016,
              "energy_wasserstein": 0.004, "force_wasserstein": 0.005,
              "pt_coverage": 1.0}
    bounds = {"hull_coverage": 0.85, "grid_coverage": 0.7, "kde_js": 0.3,
              "energy_wasserstein": 0.12, "force_wasserstein": 0.25,
              "pt_coverage": 1.0, "virial_wasserstein": 0.25}
    assert scout_select.format_metrics(values, bounds) == (
        "{'hull_coverage': 0.98 ≥ 0.85, 'grid_coverage': 0.68 ≥ 0.7, 'kde_js': 0.016 ≤ 0.3, "
        "'energy_wasserstein': 0.004 ≤ 0.12, 'force_wasserstein': 0.005 ≤ 0.25, "
        "'pt_coverage': 1.0 ≥ 1}")
    # without thresholds the values alone; a metric without a value stays None
    assert scout_select.format_metrics({"kde_js": 0.016, "virial_wasserstein": None}) == (
        "{'kde_js': 0.016, 'virial_wasserstein': None}")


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


def test_scout_grid_coverage_can_weigh_a_cell_by_the_frames_it_holds():
    """grid_weighting 'frames': a cell counts the pool frames it holds. The
    pool below holds 98 frames in one cell and 1 in each of two others."""
    cache = {"edges": [np.linspace(0, 1, 3), np.linspace(0, 1, 3)],
             "full_hist": np.array([[98.0, 0.0], [1.0, 1.0]]),
             "full_occupied": 3}
    sel = np.array([[0.1, 0.1], [0.9, 0.9]])
    small = np.array([[0.9, 0.1]])  # a cell with a single frame of the pool
    assert scout_select._scout_grid_coverage(cache, sel) == pytest.approx(2 / 3)  # as at first
    assert scout_select._scout_grid_coverage(cache, sel, "none") == pytest.approx(2 / 3)
    assert scout_select._scout_grid_coverage(cache, sel, "frames") == pytest.approx(0.99)
    assert scout_select._scout_grid_coverage(cache, sel[:1], "frames") == pytest.approx(0.98)
    assert scout_select._scout_grid_coverage(cache, small, "none") == pytest.approx(1 / 3)
    assert scout_select._scout_grid_coverage(cache, small, "frames") == pytest.approx(0.01)


def test_the_grid_weighting_is_off_unless_the_key_names_it():
    """Runs with existing parameters keep the grid coverage that counts cells."""
    spec = scout_select.method_spec
    assert spec({})["grid_weighting"] == "none"
    assert spec({"metrics": "scout"})["grid_weighting"] == "none"
    assert spec({"metrics": "scout", "grid_weighting": "frames"})["grid_weighting"] == "frames"
    with pytest.raises(ValueError, match="unknown grid_weighting"):
        spec({"grid_weighting": "Frames"})
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(600, 6))
    sel = rng.choice(600, 60, replace=False)

    def metrics(weighting):
        ref = scout_select._fit_reference(feats, "scout", weighting)
        return scout_select.evaluate_metrics(sel, ref, feats, None, None, None)

    as_before = scout_select._fit_reference(feats, "scout")
    plain = scout_select.evaluate_metrics(sel, as_before, feats, None, None, None)
    assert as_before["grid_weighting"] == "none"
    assert plain == metrics("none")
    assert "grid_weighting" not in scout_select._fit_reference(feats)  # the legacy reference
    for key in ("hull_coverage", "kde_js"):  # the other metrics do not depend on the key
        assert metrics("frames")[key] == plain[key]


def _cloud_and_four_far_frames():
    rng = np.random.default_rng(1)
    return np.vstack([rng.normal(scale=0.05, size=(400, 4)),
                      5.0 + rng.normal(scale=0.01, size=(4, 4))])


def test_the_weighted_grid_coverage_is_the_share_of_the_pool_frames_in_the_covered_cells():
    """A dense cloud and four frames far out: the cloud fills the cells of
    its row, the four far frames one cell of their own."""
    feats = _cloud_and_four_far_frames()
    sel = np.arange(400)  # the cloud
    ref = scout_select._fit_reference(feats, "scout", "frames")
    cache = scout_select._scout_pool_grid(ref)
    have, _ = np.histogramdd(ref["pcs"][sel, :ref["dim"]], bins=cache["edges"])
    covered = (cache["full_hist"] > 0) & (have > 0)
    m = scout_select.evaluate_metrics(sel, ref, feats, None, None, None)
    assert m["grid_coverage"] == pytest.approx(cache["full_hist"][covered].sum() / 404)
    plain = scout_select.evaluate_metrics(
        sel, scout_select._fit_reference(feats, "scout"), feats, None, None, None)
    assert plain["grid_coverage"] < m["grid_coverage"] == pytest.approx(400 / 404)


def test_the_search_judges_the_grid_coverage_with_the_weighting(monkeypatch):
    """Every trial takes frames of the dense cloud, spread over the row of
    its cells; the cell of the four far frames stays empty. A coverage of
    0.95 counted in cells is never reached before the whole pool; counted in
    frames it is reached with a few frames of the cloud."""
    feats = _cloud_and_four_far_frames()

    def cloud_spread_over_pc2(features, n_select, method="pca-kmeans", seed=42, embedding=None):
        order = np.argsort(np.asarray(embedding)[:400, 1])
        return np.sort(order[np.linspace(0, 399, n_select).round().astype(int)])

    monkeypatch.setattr(scout_select, "select_frames", cloud_spread_over_pc2)
    thresholds = {"grid_coverage": 0.95}

    def search(weighting):
        return scout_select.select_minimal_subset(
            feats, scout_select._fit_reference(feats, "scout", weighting), thresholds, seed=1)

    idx, traj = search("none")
    assert not any(ok for f, _m, ok in traj if f < 1.0)  # the empty far cell: 10 of 11
    assert len(idx) == 404
    idx, traj = search("frames")
    assert len(idx) < 40 and (idx < 400).all()
    passed = [m for f, m, ok in traj if ok]
    assert passed and all(m["grid_coverage"] >= 0.95 for m in passed)


@pytest.mark.parametrize("method", ["representative", "kmeans"])
def test_the_report_names_the_grid_weighting_when_it_is_set(tmp_path, monkeypatch, method):
    _coords_as_features(monkeypatch)
    _write_traj(os.path.join(tmp_path, "iter.000000", "01.model_devi", "task.000.000000"),
                nframes=10, seed=1)
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    for weighting, named in (("none", False), ("frames", True)):
        jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
                 "scout_select": {"method": method, "feature": "dp", "metrics": "scout",
                                  "n_clusters": 3, "grid_weighting": weighting}}
        candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
        assert len(candidates) == report["n_candidates"] > 0
        model = report["groups"]["natoms=4"]["models"][0]
        assert ("grid_weighting" in report) == named
        assert ("grid_weighting" in model) == named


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
    # one block and the file next to it that says what it holds
    assert sorted(os.path.splitext(f)[1] for f in files) == [".key", ".npy"]
    fn = os.path.join(cache, next(f for f in files if f.endswith(".npy")))
    assert json.load(open(fn[:-len(".npy")] + ".key"))["frames"] == 10
    tail, hit = load(50)  # steps 50, 60, ..., 100
    assert hit and calls == [10] and np.array_equal(tail, whole[4:])
    head, hit = load(25)  # steps 30, ..., 100
    assert hit and calls == [10] and np.array_equal(head, whole[2:])
    assert os.listdir(cache) == files  # one file, still the whole trajectory
    again, hit = load(0)
    assert hit and calls == [10] and np.array_equal(again, whole)
    # a cache written per part (151 rows for a skip of 500, as before) is replaced
    np.save(fn, whole[:6])
    tail, hit = load(50)
    assert not hit and calls == [10, 10] and np.array_equal(tail, whole[4:])
    whole_again, hit = load(0)
    assert hit and calls == [10, 10] and np.array_equal(whole_again, whole)


def test_physical_coverage_is_on_by_default():
    spec = scout_select.method_spec({})
    assert spec["physical"] is True
    assert set(spec["thresholds"]) == set(scout_select.PHYSICAL_KEYS)
    assert spec["thresholds"] == dict(scout_select._PHYSICAL_DEFAULTS)
    assert scout_select._PHYSICAL_DEFAULTS["energy_wasserstein"] == 0.12
    assert scout_select._PHYSICAL_DEFAULTS["force_wasserstein"] == 0.25
    assert scout_select._PHYSICAL_DEFAULTS["pt_coverage"] == 1.0
    spec = scout_select.method_spec({"energy_wasserstein": 0.05, "pt_coverage": 0.9,
                                     "hull_coverage": 0.9})
    assert spec["thresholds"]["energy_wasserstein"] == 0.05
    assert spec["thresholds"]["pt_coverage"] == 0.9
    off = scout_select.method_spec({"physical": False, "pt_coverage": 0.5,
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
    assert group["n_physical"] == (4 if physical else 0)
    assert (len(candidates) > 1) if physical else (len(candidates) == expected)
    tried = group["models"][0]["trajectory"]
    if physical:
        assert all("force_wasserstein" in t["metrics"] for t in tried)
        # the one-frame selection is structurally fine and refused by the forces alone
        assert group["n_pool"] == 20
        one = min(tried, key=lambda t: t["fraction"])
        assert one["metrics"]["hull_coverage"] == 1.0 and not one["passed"]
        assert one["metrics"]["force_wasserstein"] > 0.05
        # what is selected is the smallest share that passed
        assert group["n_selected"] == min(
            int(np.ceil(t["fraction"] * group["n_pool"] - 1e-9)) for t in tried if t["passed"])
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


def test_coverage_is_judged_on_the_dumps_alone(tmp_path, monkeypatch):
    """The same pool twice: with the thermo quantities in the dumps and no
    LAMMPS log at all, and as trajectories dumped before the columns existed
    (a log, no columns). Both are judged on the same values."""
    _coords_as_features(monkeypatch)
    base = os.path.join(tmp_path, "iter.000000", "01.model_devi")
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "kmeans", "feature": "dp", "n_clusters": 8}}
    tasks = {"task.000.000000": (10, 1, 0.25, -4.0), "task.001.000000": (30, 2, 0.75, -2.0)}

    def write(kind):
        for name, (nframes, seed, force, energy) in tasks.items():
            task = os.path.join(base, name)
            log = os.path.join(task, "model_devi.log")
            if os.path.exists(log):
                os.remove(log)
            frames = {"nframes": nframes, "seed": seed,
                      "forces": np.full((nframes, 4, 3), force)}
            if kind == "dump":
                frames["thermo"] = {"pe": np.full(nframes, 4.0 * energy),
                                    "temp": np.full(nframes, 300.0),
                                    "press": np.full(nframes, 1000.0)}
            else:
                frames["energy"] = np.full(nframes, energy)
            _write_traj(task, **frames)

    for kind in ("log", "dump"):
        write(kind)
        candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
        group = report["groups"]["natoms=4"]
        assert group["n_physical"] == 4  # energies, forces, temperatures, pressures
        metrics = group["models"][0]["metrics"]
        assert metrics["energy_wasserstein"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["force_wasserstein"] == pytest.approx(0.0, abs=1e-6)
        picked = sorted((c["task"], c["frame"]) for c in candidates)
        assert sum(1 for t, _ in picked if "task.000" in t) == 2  # a quarter soft
        if kind == "log":
            from_log = picked
        else:
            assert picked == from_log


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


THERMO_VARIABLES = [  # dump custom takes atom-style variables only
    "variable        eq_pe           equal pe",
    "variable        th_pe           atom v_eq_pe",
    "variable        eq_temp         equal temp",
    "variable        th_temp         atom v_eq_temp",
    "variable        eq_press        equal press",
    "variable        th_press        atom v_eq_press",
]
THERMO_COLUMNS = ["v_th_pe", "v_th_temp", "v_th_press"]


def _exploration_input(jdata, ensemble="npt", **extra):
    from dpgen.generator.lib.lammps import make_lammps_input

    return make_lammps_input(
        ensemble, "conf.lmp", ["graph.000.pb"], nsteps=2000, dt=0.002, neidelay=10,
        trj_freq=10, mass_map=[24.3], temp=300.0, pres=100000.0, jdata=jdata,
        deepmd_version="1", **extra,
    )


@pytest.mark.parametrize("jdata,on", [
    ({}, False),                                                # the trust-level scan
    ({"scout_select": None}, False),
    ({"scout_select": {}}, False),                              # empty: no screening
    ({"scout_select": {"method": "kmeans"}}, True),             # on by default
    ({"scout_select": {"physical": True}}, True),
    ({"scout_select": {"method": "kmeans", "physical": False}}, False),
])
def test_when_an_exploration_dumps_the_thermo_quantities(jdata, on):
    assert scout_select.dump_thermo_on(jdata) is on


@pytest.mark.parametrize("merge_traj,nbeads,dump_file", [
    (True, None, "all.lammpstrj"), (False, None, "traj/*.lammpstrj"),
    (True, 4, "all.lammpstrj${ibead}"), (False, 4, "traj/*.lammpstrj${ibead}"),
])
def test_the_dumps_carry_the_thermo_quantities_under_the_coverage(merge_traj, nbeads,
                                                                   dump_file):
    """The physical-quantity coverage is judged on what the dumps hold, so an
    exploration made with it writes the thermo quantities into every frame."""
    lines = _exploration_input({"scout_select": {"method": "kmeans"}, "model_devi_merge_traj": merge_traj},
                               nbeads=nbeads).splitlines()
    assert [ln for ln in lines if ln.startswith(("variable        eq_", "variable        th_"))] == THERMO_VARIABLES
    dump = [ln for ln in lines if ln.startswith("dump ")]
    assert len(dump) == 1
    assert dump[0].split()[5:] == [dump_file, "id", "type", "x", "y", "z", "fx", "fy", "fz"] \
        + THERMO_COLUMNS
    # defined between the thermo style, whose keywords they evaluate, and the
    # dump that reads them
    thermo = [i for i, ln in enumerate(lines) if ln.startswith("thermo_style ")][0]
    i_dump = lines.index(dump[0])
    assert all(thermo < lines.index(v) < i_dump for v in THERMO_VARIABLES)


def test_two_stage_ensemble_dumps_the_thermo_quantities_too():
    lines = _exploration_input({"scout_select": {"method": "kmeans"}, "model_devi_merge_traj": True},
                               "npt-a+npt-x", nsteps_eq=500).splitlines()
    assert [ln for ln in lines if ln.startswith(("variable        eq_", "variable        th_"))] == THERMO_VARIABLES
    assert [ln for ln in lines if ln.startswith("dump ")][0].split()[6:] == (
        ["id", "type", "x", "y", "z", "fx", "fy", "fz"] + THERMO_COLUMNS)


@pytest.mark.parametrize("jdata", [
    {"model_devi_merge_traj": True},                            # the trust-level scan
    {"model_devi_merge_traj": True,
     "scout_select": {"method": "kmeans", "physical": False}},  # the coverage off
])
def test_the_input_of_every_other_exploration_is_unchanged(jdata):
    text = _exploration_input(jdata)
    assert "th_" not in text
    assert "dump            1 all custom ${DUMP_FREQ} all.lammpstrj id type x y z fx fy fz\n" in text


def test_metrics_hold_the_joint_temperature_pressure_coverage():
    """pt_coverage: the share of the pool's (temperature, pressure) conditions
    that hold a selected frame. Temperature and pressure are judged together:
    the two diagonals of a 2 x 2 condition grid cover every temperature and
    every pressure of the pool, yet only half of its (T, P) conditions."""
    feats = np.random.default_rng(0).random((20, 4))
    ref = scout_select._fit_reference(feats)
    energy = np.full(20, -4.0)
    cond = np.repeat(np.arange(4), 5)  # four (T, P) conditions, five frames each
    everything = np.arange(20)
    full = scout_select.evaluate_metrics(everything, ref, feats, energy, None, None,
                                         cond=cond)
    assert full["pt_coverage"] == 1.0
    # conditions 0 and 3: both 1-D marginals equal the pool's, half the conditions lost
    diag = np.arange(20)[(cond == 0) | (cond == 3)]
    half = scout_select.evaluate_metrics(diag, ref, feats, energy, None, None, cond=cond)
    assert half["pt_coverage"] == pytest.approx(0.5)
    # not given, not judged
    assert "pt_coverage" not in scout_select.evaluate_metrics(
        diag, ref, feats, energy, None, None)
    # a coverage like the others: a lower bound
    assert not scout_select.check_thresholds(half, {"pt_coverage": 1.0})
    assert scout_select.check_thresholds(full, dict(scout_select._PHYSICAL_DEFAULTS))
    assert scout_select.check_thresholds({"pt_coverage": 0.5}, {"pt_coverage": 0.5})
    # a frame whose task asked for no condition (label -1) covers nothing
    unknown = cond.copy()
    unknown[:5] = -1
    m = scout_select.evaluate_metrics(np.arange(5), ref, feats, energy, None, None,
                                      cond=unknown)
    assert m["pt_coverage"] == 0.0


def test_representative_search_stops_at_the_pt_coverage(tmp_path, monkeypatch):
    """Two structures, ten frames each, explored at two (T, P) conditions
    (300 K / 0 GPa and 3000 K / 0 GPa). One frame per structure covers the
    structures; with the physical coverage on, a selection of one condition
    alone is refused by the (T, P) coverage."""
    _coords_as_features(monkeypatch)
    base = os.path.join(tmp_path, "iter.000000", "01.model_devi")
    rng = np.random.default_rng(0)
    coords = (np.vstack([np.tile(rng.random(12), (10, 1)), np.tile(rng.random(12), (10, 1))])
              + rng.normal(scale=0.01, size=(20, 12)))
    for i, (seed, temp, press) in enumerate(((1, 300.0, 0.0), (2, 3000.0, 0.0))):
        task = os.path.join(base, f"task.00{i}.000000")
        _write_traj(task, nframes=10, seed=seed,
                    coords=coords[10 * i:10 * (i + 1)], energy=np.full(10, -4.0), temp=temp)
        _write_task_files(task, temps=temp, press=press)
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "representative", "feature": "dp",
                              "pt_coverage": 1.0}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    group = report["groups"]["natoms=4"]
    assert group["n_physical"] == 3  # energies, temperatures, pressures; no forces
    assert group["n_conditions"] == 2
    tried = group["models"][0]["trajectory"]
    assert all("pt_coverage" in t["metrics"] for t in tried)
    # the one-frame selection is structurally fine and refused by the (T, P) conditions
    one = min(tried, key=lambda t: t["fraction"])
    assert one["metrics"]["hull_coverage"] == 1.0 and not one["passed"]
    assert one["metrics"]["pt_coverage"] == 0.5
    assert group["n_selected"] == min(
        int(np.ceil(t["fraction"] * group["n_pool"] - 1e-9)) for t in tried if t["passed"])
    assert {os.path.basename(c["task"]) for c in candidates} == {"task.000.000000",
                                                                 "task.001.000000"}


def test_kmeans_with_physical_coverage_spreads_over_the_temperatures(tmp_path, monkeypatch):
    """A quarter of the pool was explored at 300 K and three quarters at
    3000 K: so is the selection, in both (T, P) conditions."""
    _coords_as_features(monkeypatch)
    base = os.path.join(tmp_path, "iter.000000", "01.model_devi")
    for i, (nframes, temp) in enumerate(((10, 300.0), (30, 3000.0))):
        task = os.path.join(base, f"task.00{i}.000000")
        _write_traj(task, nframes=nframes, seed=i + 1,
                    energy=np.full(nframes, -4.0), temp=temp)
        _write_task_files(task, temps=temp, press=0.0)
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "kmeans", "feature": "dp", "n_clusters": 8}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert len(candidates) == 8
    assert sum(1 for c in candidates if c["sys_idx"] == 0) == 2
    metrics = report["groups"]["natoms=4"]["models"][0]["metrics"]
    assert metrics["pt_coverage"] == 1.0


# ---------------------------------------------------------------- a run that went wrong


def _write_task_files(task, last_step=100, temps=300.0, press=0.0, error=None):
    """What an exploration task holds beside its trajectory: job.json, the
    LAMMPS input (the step the run was to reach), an ERROR line in the log."""
    os.makedirs(task, exist_ok=True)
    with open(os.path.join(task, "job.json"), "w") as fp:
        json.dump({"ensemble": "npt", "press": press, "temps": temps}, fp)
    with open(os.path.join(task, "input.lammps"), "w") as fp:
        fp.write(f"variable        NSTEPS          equal {last_step}\n"
                 "variable        THERMO_FREQ     equal 10\n")
    if error:
        with open(os.path.join(task, "model_devi.log"), "a") as fp:
            fp.write(f"ERROR: {error}\n")
    scout_select.exploration_task.cache_clear()  # the task's files just changed


def _checks(**overrides):
    return dict(scout_select.CHECK_DEFAULTS, **overrides)


def test_exploration_task_is_read_from_its_files(tmp_path):
    task = os.path.join(tmp_path, "task.000.000000")
    _write_traj(task, nframes=11)
    assert scout_select.exploration_task(task) == {}
    _write_traj(task, nframes=11, energy=np.arange(11) - 40.0)
    scout_select.exploration_task.cache_clear()
    assert scout_select.exploration_task(task) == {"error": ""}
    _write_task_files(task, last_step=100, temps=300.0, press=1e5,
                      error="Lost atoms: original 4 current 3")
    assert scout_select.exploration_task(task) == {
        "temperature": 300.0, "pressure": 1e5, "last_step": 100,
        "error": "ERROR: Lost atoms: original 4 current 3"}


def test_a_crashed_run_is_recognized(tmp_path):
    """A trajectory that stopped before the step it was to reach, and whose
    log holds LAMMPS' error, is flagged as such."""
    task = os.path.join(tmp_path, "task.000.000000")
    _write_traj(task, nframes=5, energy=np.arange(5) - 40.0)  # steps 10..50
    _write_task_files(task, last_step=100, error="Lost atoms: original 4 current 3")
    system = scout_select.load_modd_frames(task, ["Fe"])
    flags = scout_select.trajectory_flags(system, None, _checks())
    assert flags == {"incomplete": 50, "error": "ERROR: Lost atoms: original 4 current 3"}
    # a run that reached its last step and reported nothing is not flagged
    _write_traj(task, nframes=11, energy=np.arange(11) - 40.0)
    _write_task_files(task, last_step=100)  # rewrites nothing of the log: the error is gone
    with open(os.path.join(task, "model_devi.log")) as fp:
        assert "ERROR" not in fp.read()
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert scout_select.trajectory_flags(system, None, _checks()) == {}


@pytest.mark.parametrize("temp,runaway,flagged", [
    (300.0, 1.5, False), (420.0, 1.5, False), (600.0, 1.5, True), (150.0, 1.5, True),
    (600.0, 3.0, False),
])
def test_a_temperature_off_its_target_is_flagged(tmp_path, temp, runaway, flagged):
    task = os.path.join(tmp_path, "task.000.000000")
    _write_traj(task, nframes=11, energy=np.full(11, -4.0), temp=temp)
    _write_task_files(task, temps=300.0)
    system = scout_select.load_modd_frames(task, ["Fe"])
    flags = scout_select.trajectory_flags(system, None, _checks(runaway_temperature=runaway))
    assert ("temperature" in flags) is flagged
    if flagged:
        assert flags["temperature"] == pytest.approx(temp / 300.0)


def test_a_pressure_off_its_target_is_flagged(tmp_path):
    """10 GPa under a target of 100 GPa is flagged with a bound of 5% of the
    target, not with one of 20%; near zero pressure the bound does not vanish."""
    task = os.path.join(tmp_path, "task.000.000000")
    _write_traj(task, nframes=11, energy=np.full(11, -4.0), press=9.0e5)
    _write_task_files(task, press=1e6)
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert scout_select.trajectory_flags(system, None, _checks(pressure_offset=0.05)) == {
        "pressure": -10.0}
    assert "pressure" not in scout_select.trajectory_flags(
        system, None, _checks(pressure_offset=0.2))
    # 0.1 GPa above a target of 0: within the bound
    _write_traj(task, nframes=11, energy=np.full(11, -4.0), press=1000.0)
    _write_task_files(task, press=0.0)
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert "pressure" not in scout_select.trajectory_flags(system, None, _checks())


def test_an_energy_jump_is_flagged(tmp_path):
    task = os.path.join(tmp_path, "task.000.000000")
    energy = np.arange(11, dtype=float)
    energy[5:] += 80.0  # +20 eV/atom between two dumped frames, on top of the 0.25 steps
    _write_traj(task, nframes=11, energy=energy)
    _write_task_files(task)
    system = scout_select.load_modd_frames(task, ["Fe"])
    assert scout_select.trajectory_flags(system, None, _checks(energy_jump=1.0)) == {
        "energy_jump": pytest.approx(20.25)}  # (81 eV) / 4 atoms
    assert "energy_jump" not in scout_select.trajectory_flags(
        system, None, _checks(energy_jump=30.0))


def test_a_structure_that_turned_is_flagged(tmp_path):
    task = os.path.join(tmp_path, "task.000.000000")
    _write_traj(task, nframes=11, energy=np.full(11, -4.0))
    _write_task_files(task)
    system = scout_select.load_modd_frames(task, ["Fe"])
    staying = np.random.default_rng(0).normal(scale=1.0, size=(11, 5))  # thermal motion
    turning = staying.copy()
    turning[8:] += 20.0  # the last frames are another structure
    checks = _checks(transform_ratio=3.0)
    assert "transformed" not in scout_select.trajectory_flags(system, staying, checks)
    assert scout_select.trajectory_flags(system, turning, checks)["transformed"] > 3.0


def test_frames_outside_the_bounds_are_not_admissible(tmp_path):
    """A non-finite frame never is; a force above max_force and two atoms
    closer than min_distance are not while the bounds are set."""
    task = os.path.join(tmp_path, "task.000.000000")
    spread = np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0], [1.0, 3.0, 1.0], [3.0, 3.0, 1.0]])
    coords = (spread[None, :, :] + 0.2 * np.random.default_rng(1).random((11, 4, 3))).reshape(11, 12)
    coords[3][:6] = [0.6, 0.6, 0.6, 0.9, 0.6, 0.6]  # two atoms 0.3 A apart
    coords[7][0] = np.nan
    _write_traj(task, nframes=11, forces=np.full((11, 4, 3), 0.25),  # norms of 0.433
                energy=np.full(11, -4.0), coords=coords)
    system = scout_select.load_modd_frames(task, ["Fe"])
    finite = [i != 7 for i in range(11)]
    assert scout_select.frame_admissible(system, _checks()).tolist() == finite
    assert scout_select.frame_admissible(system, _checks(min_distance=0.5)).tolist() == [
        i not in (3, 7) for i in range(11)]
    assert scout_select.frame_admissible(system, _checks(min_distance=0.2)).tolist() == finite
    assert scout_select.frame_admissible(system, _checks(max_force=0.2)).tolist() == [False] * 11
    assert scout_select.frame_admissible(system, _checks(max_force=0.5)).tolist() == finite


def test_a_blown_up_run_does_not_feed_the_candidates(tmp_path, monkeypatch):
    """Two trajectories: one fine, one that blew up at its end (forces of
    1000 eV/A) and crashed. With the bound set, the blown-up frames are
    neither screened nor candidates, the run is reported, and the candidates
    that come from it say so."""
    _coords_as_features(monkeypatch)
    base = os.path.join(tmp_path, "iter.000000", "01.model_devi")
    fine, blown = os.path.join(base, "task.000.000000"), os.path.join(base, "task.001.000000")
    # the screening, run from the run root, names a trajectory by its relative path
    rel = lambda p: os.path.join("iter.000000", "01.model_devi", os.path.basename(p))  # noqa: E731
    _write_traj(fine, nframes=10, seed=1, forces=np.full((10, 4, 3), 0.25),
                energy=np.full(10, -4.0))
    _write_task_files(fine)
    forces = np.full((10, 4, 3), 0.25)
    forces[7:] = 1000.0
    _write_traj(blown, nframes=10, seed=2, forces=forces, energy=np.full(10, -2.0))
    _write_task_files(blown, last_step=200, error="Lost atoms: original 4 current 3")
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": []}

    def run(scout):
        candidates, report = scout_select.scout_select_fp_candidates(
            0, dict(jdata, scout_select=scout), {})
        return candidates, report, report["groups"]["natoms=4"]

    candidates, report, group = run({"method": "kmeans", "feature": "dp", "n_clusters": 20,
                                     "max_force": 100.0})
    assert (group["n_frames"], group["n_inadmissible"], group["n_pool"]) == (20, 3, 17)
    assert group["n_physical"] == 4
    assert len(candidates) == 17  # fewer frames than clusters: all that are left
    assert all(c["frame"] < 7 for c in candidates if c["task"] == rel(blown))
    assert {c["task"] for c in candidates if "flags" in c} == {rel(blown)}
    assert all(c["flags"] == ["error", "incomplete"] for c in candidates if c["task"] == rel(blown))
    assert report["anomalies"] == {
        "trajectories": {rel(blown): {"incomplete": 100,
                                      "error": "ERROR: Lost atoms: original 4 current 3"}},
        "inadmissible_frames": {rel(blown): 3},
        "without_frames": {}}

    # without the bound the blown-up frames are screened like any other
    candidates, report, group = run({"method": "kmeans", "feature": "dp", "n_clusters": 20})
    assert (group["n_pool"], group["n_inadmissible"]) == (20, 0)
    assert len(candidates) == 20
    assert any(c["frame"] >= 7 for c in candidates if c["task"] == rel(blown))
    assert report["anomalies"]["inadmissible_frames"] == {}
    assert report["anomalies"]["trajectories"] == {
        rel(blown): {"incomplete": 100, "error": "ERROR: Lost atoms: original 4 current 3"}}

    # the method as it was: nothing is looked at
    candidates, report, group = run({"method": "kmeans", "feature": "dp", "n_clusters": 20,
                                     "physical": False})
    assert "anomalies" not in report
    assert (group["n_pool"], "n_inadmissible" in group) == (20, False)
    assert not any("flags" in c for c in candidates)


def test_the_exploration_command_lets_a_crashed_run_count_as_done(tmp_path):
    """Without the screening the command is the one it always was. With it, a
    run LAMMPS ended with an ERROR line exits 0 and leaves the files the
    screening reads; any other failure keeps its exit code, so that it is
    retried."""
    from dpgen.generator.run import _exploration_command

    lmp = "/opt/lmp -sf kk -k on g 1"
    run = (f"if [ ! -f dpgen.restart.10000 ]; then {lmp} -i input.lammps -v restart 0; "
           f"else {lmp} -i input.lammps -v restart 1; fi")
    assert _exploration_command(lmp, {}) == f"{{ {run} }}"
    assert _exploration_command(lmp, {"scout_select": None}) == f"{{ {run} }}"
    assert _exploration_command(lmp, {"scout_select": {"tolerate_crashes": False}}) == f"{{ {run} }}"
    crashed = dict(model_devi_merge_traj=True, scout_select={"method": "kmeans"})
    assert _exploration_command(lmp, crashed) == (
        f"{{ {run}; code=$?; if [ $code -ne 0 ] && grep -q '^ERROR' model_devi.log; "
        "then [ -f all.lammpstrj ] || touch all.lammpstrj; exit 0; fi; exit $code; }")
    per_frame = dict(model_devi_merge_traj=False, scout_select={"method": "kmeans"})
    assert "[ -d traj ] || mkdir traj" in _exploration_command(lmp, per_frame)

    # what the shell makes of it: a fake LAMMPS that runs, crashes, or dies
    import subprocess

    fake = os.path.join(tmp_path, "fake_lmp.sh")
    with open(fake, "w") as fp:
        fp.write(
            "#!/bin/bash\n"
            "case \"$1\" in\n"
            "  crash) echo 'ERROR: Lost atoms: original 4 current 3' >> model_devi.log; exit 1;;\n"
            "  die) echo 'Segmentation fault (core dumped)' >> model_devi.log; exit 139;;\n"
            "  *) echo 'Total wall time: 0:00:06' >> model_devi.log;;\n"
            "esac\n")
    os.chmod(fake, 0o755)

    def run_command(jdata, label, mode):
        work = os.path.join(tmp_path, label, mode)
        os.makedirs(work)
        with open(os.path.join(work, "input.lammps"), "w") as fp:
            fp.write("run 0\n")
        group = _exploration_command(f"{fake} {mode}", jdata)
        done = subprocess.run(["/bin/bash", "-c", group], cwd=work, capture_output=True,
                              text=True)
        return done.returncode, os.path.exists(os.path.join(work, "all.lammpstrj"))

    # a crash of LAMMPS' making: done, with an (empty) dump for the screening to skip
    assert run_command(crashed, "with", "crash") == (0, True)
    assert run_command(crashed, "with", "fine") == (0, False)
    assert run_command(crashed, "with", "die") == (139, False)  # still a failure: retried
    # the command as it was: the crash is a failure
    assert run_command({}, "without", "crash") == (1, False)
    assert run_command({}, "without", "fine") == (0, False)


def test_a_task_whose_run_dumped_nothing_is_reported(tmp_path, monkeypatch):
    """A run that crashed before its first dump leaves an empty dump and its
    log: the task is not in the pool, and the report names it with the error."""
    _coords_as_features(monkeypatch)
    base = os.path.join(tmp_path, "iter.000000", "01.model_devi")
    good = os.path.join(base, "task.000.000000")
    _write_traj(good, nframes=10, seed=1, energy=np.full(10, -4.0))
    _write_task_files(good)
    crashed = os.path.join(base, "task.001.000000")
    os.makedirs(crashed)
    open(os.path.join(crashed, "all.lammpstrj"), "w").close()
    _write_task_files(crashed, error="Lost atoms: original 4 current 3")
    assert scout_select.load_modd_frames(crashed, ["Fe"]) is None
    _models(tmp_path, 0)
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "kmeans", "feature": "dp", "n_clusters": 3}}
    candidates, report = scout_select.scout_select_fp_candidates(0, jdata, {})
    assert len(candidates) == 3
    assert {c["task"] for c in candidates} == {os.path.join("iter.000000", "01.model_devi",
                                                            "task.000.000000")}
    assert report["anomalies"]["without_frames"] == {
        os.path.join("iter.000000", "01.model_devi", "task.001.000000"):
            "ERROR: Lost atoms: original 4 current 3"}
    assert report["anomalies"]["trajectories"] == {}


def test_feature_shards_cache_whole_trajectories_with_their_keys(tmp_path, monkeypatch):
    for i in range(3):
        _write_traj(os.path.join(tmp_path, "iter.000000", "01.model_devi", f"task.00{i}.000000"),
                    nframes=6, seed=i)
    calls = []

    def features(system, settings, n_jobs):
        calls.append(system["origin"])
        return np.ones((system["coord"].shape[0], 3), np.float32)

    monkeypatch.setattr(scout_select, "soap_features", features)
    cache = os.path.join(tmp_path, "cache")
    os.makedirs(cache)
    monkeypatch.setenv("SCOUT_CACHE_DIR", cache)
    monkeypatch.setenv("SCOUT_DESCI_ONLY", "1")
    monkeypatch.chdir(tmp_path)
    jdata = {"type_map": ["Fe"], "init_data_prefix": str(tmp_path), "init_data_sys": [],
             "scout_select": {"method": "representative"}}
    # every shard caches its share of the trajectories, the whole trajectory each
    for shard, computed, hits in (("0/2", 2, 0), ("1/2", 1, 0)):
        monkeypatch.setenv("SCOUT_SHARD", shard)
        _, report = scout_select.scout_select_fp_candidates(0, jdata, {})
        assert (report["computed"], report["cache_hits"]) == (computed, hits)
    assert sorted(calls) == [f"iter.000000/01.model_devi/task.00{i}.000000" for i in range(3)]
    files = sorted(os.listdir(cache))
    assert [os.path.splitext(f)[1] for f in files] == [".key", ".npy"] * 3  # a block and its key each
    keys = [json.load(open(os.path.join(cache, f))) for f in files if f.endswith(".key")]
    assert sorted(k["block_id"] for k in keys) == sorted(calls)
    assert all(k["frames"] == 6 and "kept" not in k for k in keys)
    # the same shards again: every block is served from the cache
    for shard, computed, hits in (("0/2", 0, 2), ("1/2", 0, 1)):
        monkeypatch.setenv("SCOUT_SHARD", shard)
        _, report = scout_select.scout_select_fp_candidates(0, jdata, {})
        assert (report["computed"], report["cache_hits"]) == (computed, hits)
    assert len(calls) == 3 and sorted(os.listdir(cache)) == files
