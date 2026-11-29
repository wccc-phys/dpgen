"""fp_nbands_by_temp: a very hot frame of a VASP task gets more bands than VASP
takes by default -- [temperature, factor] pairs, the factor times the default
number, which follows from the valence electrons and ions of the task."""

import json
from pathlib import Path

import pytest
from pymatgen.io.vasp import Incar

from dpgen.generator import run
from dpgen.generator.arginfo import run_jdata_arginfo
from dpgen.util import normalize

KB = 8.617333262145e-5  # eV/K
TEMPLATE = "SYSTEM = x\nENCUT = 600\nISMEAR = 0\nSIGMA = 0.05\nALGO = Normal\n"
# Ca8 Si8 O24: 256 valence electrons, 40 ions; VASP's default is 153 bands
POSCAR = "Ca8 Si8 O24\n1.0\n10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\nCa Si O\n8 8 24\nDirect\n"
POTCAR = (
    "TITEL  = PAW_PBE Ca_sv\n POMASS = 40.078; ZVAL = 10.000\nEnd of Dataset\n"
    "TITEL  = PAW_PBE Si\n POMASS = 28.085; ZVAL = 4.000\nEnd of Dataset\n"
    "TITEL  = PAW_PBE O_h\n POMASS = 16.000; ZVAL = 6.000\nEnd of Dataset\n"
)


def _tasks(root, temps, template=TEMPLATE):
    """An iteration with one fp task per (name, electron temperature in K or
    None), each with the POSCAR and POTCAR above; jdata with the template."""
    incar = root / "INCAR.template"
    incar.write_text(template)
    for ii, (name, temp) in enumerate(sorted(temps.items())):
        task = root / "iter.000000" / "02.fp" / f"task.{ii:03d}.{name}"
        task.mkdir(parents=True)
        (task / "job.json").write_text(json.dumps({} if temp is None else {"ele_temp": temp}))
        (task / "POSCAR").write_text(POSCAR)
        (task / "POTCAR").write_text(POTCAR)
    return {"fp_incar": str(incar)}


def _task(root, name):
    return next((root / "iter.000000" / "02.fp").glob(f"task.*.{name}"))


def _incar(root, name):
    return Incar.from_file(str(_task(root, name) / "INCAR"))


def test_vasp_default_number_of_bands():
    """The rule of the VASP wiki; the three compositions of Mg-Ca-Si-O give
    the numbers in their OUTCARs (14,967 tasks checked)."""
    default = run._vasp_default_nbands
    assert default(240, 40) == 144 and default(248, 40) == 148 and default(256, 40) == 153
    # few electrons per ion: the first term, (NELEC+2)/2 + max(NIONS/2, 3), is the larger
    assert default(4, 1) == 6 and default(16, 4) == 12 and default(8, 2) == 8
    # many ions against the electrons: NIONS/2 adds an empty band per ion
    assert default(40, 40) == 41  # 21 + 20


def test_electrons_and_ions_of_a_task(tmp_path):
    task = tmp_path / "task.000.000000"
    task.mkdir()
    (task / "POSCAR").write_text(POSCAR)
    (task / "POTCAR").write_text(POTCAR)
    assert run._vasp_electrons_and_ions(str(task), {}) == (256.0, 40)
    assert run._vasp_electrons_and_ions(str(task), {"NELECT": 254}) == (254.0, 40)
    (task / "POTCAR").write_text(POTCAR.split("End of Dataset\n")[0] + "End of Dataset\n")
    with pytest.raises(RuntimeError, match="3 kinds of atoms in the POSCAR, 1 in the POTCAR"):
        run._vasp_electrons_and_ions(str(task), {})


def test_when_the_number_cannot_be_told_the_bands_are_left(tmp_path):
    (tmp_path / "POSCAR").write_text(POSCAR)
    hot = lambda t: run._fp_nbands_hot({}, t, {}, str(tmp_path))
    assert hot(9000) is None  # no POTCAR: a warning, no exception, NBANDS as before
    (tmp_path / "POTCAR").write_text(POTCAR)
    assert hot(9000) == 230


def test_more_bands_by_temperature_interval(tmp_path):
    (tmp_path / "POSCAR").write_text(POSCAR)
    (tmp_path / "POTCAR").write_text(POTCAR)
    hot = lambda rules, t, incar=None: run._fp_nbands_hot(
        {"fp_nbands_by_temp": rules}, t, incar or {}, str(tmp_path))
    assert hot([[7000, 1.5]], 6999.9) is None and hot([[7000, 1.5]], None) is None
    assert hot([[7000, 1.5]], 7000) == 230  # 1.5 x 153: never fewer than the factor times the default
    assert hot([[7000, 1.5]], 15000) == 230
    assert hot([[7000, 1.0]], 15000) is None and hot([], 15000) is None and hot(None, 15000) is None
    assert hot([[7000, 2]], 7000) == 306
    # several intervals: the last temperature that is not above the frame decides
    several = [[7000, 1.5], [12000, 2.0]]
    assert hot(several, 6999.9) is None and hot(several, 8000) == 230
    assert hot(several, 11999.9) == 230 and hot(several, 12000) == 306 and hot(several, 15000) == 306
    assert hot([[12000, 2.0], [7000, 1.5]], 8000) == 230  # any order
    assert hot([[7000, 1.5], [12000, 1.0]], 15000) is None  # back to the default in the top interval
    # what the INCAR sets is the number to scale, and spinors double the default
    assert hot([[7000, 1.5]], 9000, {"NBANDS": 100}) == 150
    assert hot([[7000, 1.5]], 9000, {"LNONCOLLINEAR": True}) == 459  # 1.5 x (2 x 153)
    with pytest.raises(RuntimeError, match=r"every entry is \[temperature in K, factor\]"):
        hot([7000, 1.5], 9000)  # one pair where the list of pairs belongs


def test_the_incar_of_every_task(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jdata = _tasks(tmp_path, {"cold": 3000, "hot": 7000, "veryhot": 15000, "notemp": None})
    run.make_fp_vasp_incar(0, jdata)  # the default: [[7000, 1.5]]
    cold, hot, veryhot = (_incar(tmp_path, name) for name in ("cold", "hot", "veryhot"))
    assert "NBANDS" not in cold
    assert hot["NBANDS"] == 230 and veryhot["NBANDS"] == 230
    # everything else as before: the smearing, SIGMA of each frame, the template
    assert cold["SIGMA"] == pytest.approx(3000 * KB, rel=1e-6)
    assert veryhot["SIGMA"] == pytest.approx(15000 * KB, rel=1e-6)
    for incar in (cold, hot, veryhot):
        assert incar["ISMEAR"] == -1 and incar["ALGO"] == "Normal" and incar["ENCUT"] == 600
    assert (_task(tmp_path, "notemp") / "INCAR").read_text() == TEMPLATE


def test_every_way_to_leave_the_bands_gives_the_same_incar(tmp_path, monkeypatch):
    template = TEMPLATE + "NBANDS = 100\n"
    written = set()
    for i, rules in enumerate(([[7000, 1.0]], [], [[20000, 1.5]])):
        root = tmp_path / f"case{i}"
        root.mkdir()
        j = _tasks(root, {"hot": 9000, "cold": 3000}, template=template)
        j["fp_nbands_by_temp"] = rules
        monkeypatch.chdir(root)
        run.make_fp_vasp_incar(0, j)
        got = tuple((_task(root, name) / "INCAR").read_text() for name in ("hot", "cold"))
        assert all("NBANDS = 100" in text for text in got)
        written.add(got)
    assert len(written) == 1  # one INCAR per task, whichever way the bands were left
    # the default rule scales what the INCAR sets, for the hot frame only
    root = tmp_path / "default"
    root.mkdir()
    jdata = _tasks(root, {"hot": 9000, "cold": 3000}, template=template)
    monkeypatch.chdir(root)
    run.make_fp_vasp_incar(0, jdata)
    assert "NBANDS = 150" in (_task(root, "hot") / "INCAR").read_text()
    assert "NBANDS = 100" in (_task(root, "cold") / "INCAR").read_text()


def test_the_key_passes_the_check_of_the_parameters():
    example = Path(__file__).resolve().parent.parent.parent / "examples" / "run" / "dp2.x-lammps-vasp"
    jdata = json.loads((example / "param_CH4_deepmd-kit-2.0.1.json").read_text())
    assert normalize(run_jdata_arginfo(), jdata)["fp_nbands_by_temp"] == [[7000, 1.5]]
    for rules in ([[7000, 1.5], [12000, 2.0]], [], [[7000, 1.0]]):
        assert normalize(run_jdata_arginfo(), dict(jdata, fp_nbands_by_temp=rules))["fp_nbands_by_temp"] == rules
