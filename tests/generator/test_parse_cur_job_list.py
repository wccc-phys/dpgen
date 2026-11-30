"""An exploration whose `ensemble` is a list must get its temperatures and pressures
whenever any ensemble of the list takes them, not only when the list holds a plain
"npt": on 2026-12-01 a list ["npt-a", "npt-a+npt-x"] made every task with T = P = -1
and LAMMPS stopped at the first step."""
import glob
import json
import os
import shutil
import unittest

from dpgen.generator.run import make_model_devi, parse_cur_job

TEST_DIR = os.path.dirname(__file__)


def temperatures_and_pressures(job):
    """What parse_cur_job makes of the temperatures and pressures of a job."""
    return parse_cur_job(job)[3:5]


def lammps_settings(task):
    """TEMP and PRES of the input.lammps of a task."""
    values = {}
    with open(os.path.join(task, "input.lammps")) as fp:
        for line in fp:
            words = line.split()
            if len(words) >= 4 and words[0] == "variable" and words[1] in ("TEMP", "PRES"):
                values[words[1]] = float(words[3])
    return values["TEMP"], values["PRES"]


class TestParseCurJobList(unittest.TestCase):
    grid = {"nsteps": 3000, "trj_freq": 10, "temps": [300, 1000], "press": [0.0, 100000.0]}
    read = ([300, 1000], [0.0, 100000.0])

    def test_one_ensemble(self):
        for ensemble in ("npt", "npt-a", "npt-a+npt-x"):
            self.assertEqual(temperatures_and_pressures({"ensemble": ensemble, **self.grid}), self.read)
        for ensemble in ("nvt", "nve"):
            self.assertEqual(temperatures_and_pressures({"ensemble": ensemble, **self.grid}), ([300, 1000], [-1]))
        self.assertEqual(temperatures_and_pressures({"ensemble": "csvr", **self.grid}), ([-1], [-1]))

    def test_list_with_a_plain_npt(self):
        # the lists of the first five explorations of the Mg-Ca-Si-O run
        job = {"ensemble": ["npt", "npt-a", "npt+npt-x", "npt-a+npt-x"], **self.grid}
        self.assertEqual(temperatures_and_pressures(job), self.read)

    def test_list_without_a_plain_npt(self):
        for ensemble in (["npt-a", "npt-a+npt-x"], ["npt-x", "npt-y"], ["npt-t"]):
            self.assertEqual(temperatures_and_pressures({"ensemble": ensemble, **self.grid}), self.read)

    def test_list_of_nvt_and_nve(self):
        job = {"ensemble": ["nvt", "nve"], "nsteps": 100, "trj_freq": 10, "temps": [300]}
        self.assertEqual(temperatures_and_pressures(job), ([300], [-1]))

    def test_list_of_other_ensembles(self):
        job = {"ensemble": ["csvr", "nve"], "nsteps": 100, "trj_freq": 10, "temps": [300]}
        self.assertEqual(temperatures_and_pressures(job), ([300], [-1]))

    def test_other_values_of_the_job(self):
        job = {
            "ensemble": ["npt-a", "npt-a+npt-x"],
            "nsteps": 3000,
            "trj_freq": 10,
            "temps": [300],
            "press": [1.0],
            "dt": 0.002,
            "pka_e": 100.0,
            "nbeads": 4,
        }
        self.assertEqual(
            parse_cur_job(job),
            (["npt-a", "npt-a+npt-x"], 3000, 10, [300], [1.0], 100.0, 0.002, 4),
        )

    def test_old_key_names(self):
        job = {"ens": ["npt-a"], "Ts": [500], "Ps": [2.0], "nsteps": 100, "t_freq": 5}
        self.assertEqual(temperatures_and_pressures(job), ([500], [2.0]))


class TestMakeModelDeviListEnsemble(unittest.TestCase):
    def tearDown(self):
        shutil.rmtree("iter.000000", ignore_errors=True)

    def test_every_task_gets_its_temperature_and_pressure(self):
        ensembles = ["npt-a", "npt-a+npt-x"]
        temps = [300, 1000]
        press = [0.0, 100000.0]
        # two starting configurations (scale-1.040, scale-1.060)
        poscars = "data/al.fcc.02x02x02/01.scale_pert/sys-0032/scale*/000001/POSCAR"
        nconf = len(glob.glob(os.path.join(TEST_DIR, poscars)))
        self.assertEqual(nconf, 2)
        jdata = {
            "type_map": ["Al"],
            "mass_map": [27.0],
            "numb_models": 2,
            "train_backend": "pytorch-exportable",
            "sys_format": "vasp/poscar",
            "sys_configs_prefix": TEST_DIR,
            "sys_configs": [[poscars]],
            "model_devi_dt": 0.001,
            "model_devi_merge_traj": True,
            "model_devi_jobs": [
                {"sys_idx": [0], "press": press, "temps": temps, "trj_freq": 10, "nsteps": 3000, "ensemble": ensembles}
            ],
        }
        for index in range(jdata["numb_models"]):
            path = os.path.join("iter.000000", "00.train", f"graph.{index:03d}.pt2")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as fp:
                fp.write("model")
        self.assertTrue(make_model_devi(0, jdata, {"deepmd_version": "3.2"}))
        tasks = sorted(glob.glob(os.path.join("iter.000000", "01.model_devi", "task.*")))
        self.assertEqual(len(tasks), nconf * len(ensembles) * len(temps) * len(press))
        made = set()
        for task in tasks:
            with open(os.path.join(task, "job.json")) as fp:
                job = json.load(fp)
            self.assertEqual(lammps_settings(task), (float(job["temps"]), float(job["press"])))
            made.add((job["ensemble"], job["temps"], job["press"]))
        self.assertEqual(
            made,
            {(ensemble, temp, pres) for ensemble in ensembles for temp in temps for pres in press},
        )


if __name__ == "__main__":
    unittest.main()
