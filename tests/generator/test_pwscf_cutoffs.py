"""Truncation parameters of the two pwscf labeling chains.

The plain chain and the +U (HP) chain read the same fp_params keys; the
QE-style key names are aliases. The +U example param is the reference input.
"""

import copy
import json
import os

import dpdata
import pytest

import dpgen
from dpgen.generator.arginfo import run_jdata_arginfo
from dpgen.generator.lib.pwscf import make_pwscf_input
from dpgen.generator.run import (
    _fill_mlu_fp_defaults,
    _fill_scout_select_defaults,
    _is_mlu_fp,
    _qe_truncation_params,
    make_fp_pwscf_mlu,
)
from dpgen.util import load_file, normalize

EXAMPLE = os.path.join(os.path.dirname(dpgen.__file__), os.pardir,
                       "examples", "mlu", "param_mlu.json")
QE_KEYS = {"ecutwfc": 90, "ecutrho": 450, "conv_thr": 1e-6, "kspacing": 0.6,
           "smearing": "fd", "sigma": 0.01}
SCHEMA_KEYS = {"ecut": 90, "ediff": 1e-6, "ecutrho": 450, "kspacing": 0.6,
               "smearing": "fd", "sigma": 0.01}

BCC_FE = """Fe
1.0
0.0 1.43 1.43
1.43 0.0 1.43
1.43 1.43 0.0
Fe
1
Direct
0.0 0.0 0.0
"""


def _check(jdata):
    """The argument check of run_iter, on a copy of `jdata`."""
    jdata = _fill_mlu_fp_defaults(_fill_scout_select_defaults(copy.deepcopy(jdata)))
    return normalize(run_jdata_arginfo(), jdata)


def _namelist(text, card):
    """key -> value strings of one namelist card of a pw.x input (keys lower
    case); the card ends at a line holding only the slash."""
    lines = text.upper().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip() == f"&{card.upper()}")
    out = {}
    for ln in lines[start + 1:]:
        if ln.strip() == "/":
            break
        for part in ln.split(","):
            if "=" in part:
                key, value = part.split("=", 1)
                out[key.strip().lower()] = value.strip()
    return out


# ---------------------------------------------------------------- argument schema


def test_qe_style_key_names_are_aliases_of_the_schema_keys():
    jdata = copy.deepcopy(load_file(EXAMPLE))
    jdata["fp_params"] = dict(QE_KEYS)
    assert _check(jdata)["fp_params"] == SCHEMA_KEYS
    jdata["fp_params"] = dict(SCHEMA_KEYS)
    assert _check(jdata)["fp_params"] == SCHEMA_KEYS


def test_the_plus_u_example_param_passes_the_argument_check():
    jdata = _check(load_file(EXAMPLE))
    assert _is_mlu_fp(jdata)
    assert _qe_truncation_params(jdata["fp_params"]) == (80, 400, 1e-5)


def test_truncation_defaults_of_the_plus_u_chain():
    assert _qe_truncation_params({}) == (80, 400, 1e-5)
    assert _qe_truncation_params({"ecut": 60, "ecutrho": 480, "ediff": 1e-7}) == (
        60, 480, 1e-7)


def test_plus_u_workflow_does_not_need_smearing_and_sigma():
    """The +U chain never reads them: its smearing is Fermi-Dirac with degauss
    taken from every frame's temperature."""
    jdata = copy.deepcopy(load_file(EXAMPLE))
    for key in ("smearing", "sigma"):
        jdata["fp_params"].pop(key)
    assert _check(jdata)["fp_params"]["smearing"] == "fd"
    # the plain pwscf chain does read them: there they stay required
    plain = copy.deepcopy(jdata)
    plain.pop("fp_hubbard")
    assert not _is_mlu_fp(plain)
    with pytest.raises(Exception, match="smearing"):
        _check(plain)


def test_unknown_fp_params_key_is_still_rejected():
    jdata = copy.deepcopy(load_file(EXAMPLE))
    jdata["fp_params"] = dict(jdata["fp_params"], ecutrho_typo=450)
    with pytest.raises(Exception, match="ecutrho_typo"):
        _check(jdata)


# ---------------------------------------------------------------- the generated inputs


def test_plus_u_chain_writes_the_truncation_parameters(tmp_path, monkeypatch):
    task = tmp_path / "iter.000000" / "02.fp" / "task.000.000000"
    task.mkdir(parents=True)
    (task / "POSCAR").write_text(BCC_FE)
    (task / "job.json").write_text(json.dumps({"ele_temp": 1000}))
    (tmp_path / "pp").mkdir()
    (tmp_path / "pp" / "Fe.UPF").touch()
    monkeypatch.chdir(tmp_path)
    jdata = {
        "type_map": ["Fe"],
        "mass_map": [55.845],
        "use_ele_temp": 1,
        "magnetic_sys_idx": [],
        "fp_style": "pwscf",
        "fp_pp_path": "pp",
        "fp_pp_files": ["Fe.UPF"],
        "fp_params": dict(SCHEMA_KEYS),
        "fp_hubbard": {"element": "Fe"},
    }
    make_fp_pwscf_mlu(0, jdata, {})
    system = _namelist((task / "pw.scf.in").read_text(), "system")
    electrons = _namelist((task / "pw.scf.in").read_text(), "electrons")
    assert float(system["ecutwfc"]) == 90
    assert float(system["ecutrho"]) == 450
    assert float(electrons["conv_thr"]) == 1e-6
    assert (task / "run.sh").is_file() and (task / "Fe.UPF").is_symlink()


@pytest.mark.parametrize("ecutrho,expected", [(450, "450"), (None, None)])
def test_plain_chain_writes_ecutrho_only_when_it_is_set(tmp_path, ecutrho, expected):
    poscar = tmp_path / "POSCAR"
    poscar.write_text(BCC_FE)
    sys_data = dpdata.System(str(poscar)).data
    fp_params = {"ecut": 90, "ediff": 1e-6, "smearing": "fd", "sigma": 0.01, "kspacing": 0.6}
    if ecutrho is not None:
        fp_params["ecutrho"] = ecutrho
    text = make_pwscf_input(sys_data, ["Fe.UPF"], fp_params, user_input=False)
    system = _namelist(text, "system")
    assert system.get("ecutrho") == expected  # unset: QE's default (4 x ecutwfc)
    assert system["ecutwfc"] == "90"
