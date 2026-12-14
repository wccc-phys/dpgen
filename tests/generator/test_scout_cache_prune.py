"""prune_feature_cache: after an iteration the cache keeps the labeled frames."""

import json
import os

import numpy as np

from dpgen.generator.lib import scout_select as S
from scout.screening import data as D, features as F, metrics as M, select as SEL


SETTINGS = {"key": "soap|test"}
T1 = "iter.000000/01.model_devi/task.000.000000"
T2 = "iter.000000/01.model_devi/task.000.000001"
T3 = "iter.000001/01.model_devi/task.000.000000"
LAB = "labeled:CaSiO3"


def _block(cache, block_id, rows, digest="d", key=True):
    fn = S._feature_cache_file(str(cache), block_id, SETTINGS, digest)
    S._atomic_save(fn, np.arange(rows * 4, dtype=np.float32).reshape(rows, 4))
    if key:
        S._write_cache_key(fn, block_id, digest, rows)
    return fn


def _key(fn):
    with open(S._cache_key_file(fn)) as fp:
        return json.load(fp)


def test_prune_keeps_the_labeled_frames_and_the_labeled_blocks(tmp_path):
    cache = tmp_path / "soap_cache"
    cache.mkdir()
    t1 = _block(cache, T1, 10)
    t2 = _block(cache, T2, 10)
    t3 = _block(cache, T3, 8)
    lab = _block(cache, LAB, 5)
    # cached before there were keys: it cannot be told from a dead trajectory block
    old = _block(cache, "iter.000000/01.model_devi/task.000.000002", 6, key=False)
    before = {fn: os.path.getsize(fn) for fn in (t1, t2, old)}
    info = S.prune_feature_cache(str(cache), {T1: [7, 2]}, max_iter=0)
    assert {k: v for k, v in info.items() if k != "freed_bytes"} == {
        "blocks": 5, "deleted": 2, "pruned": 1, "kept_frames": 2, "without_key": 1}
    # the two removed blocks, and the rows the kept one lost
    assert info["freed_bytes"] == before[t2] + before[old] + before[t1] - os.path.getsize(t1)
    # the kept block: the frames that were labeled, in order, their numbers in the key
    full = np.arange(40, dtype=np.float32).reshape(10, 4)
    assert np.array_equal(np.load(t1), full[[2, 7]])
    assert _key(t1) == {"block_id": T1, "digest": "d", "frames": 10, "kept": [2, 7]}
    assert not os.path.exists(t2) and not os.path.exists(S._cache_key_file(t2))
    assert not os.path.exists(old)
    # a newer iteration and the labeled data are not touched
    assert np.load(t3).shape == (8, 4) and np.load(lab).shape == (5, 4)
    assert S.prune_feature_cache(str(cache), {T1: [2, 7]}, 0)["pruned"] == 0  # nothing left to do
    assert np.load(t1).shape == (2, 4)


def test_a_block_of_an_earlier_exploration_at_the_same_path_is_removed(tmp_path):
    """2026-11-26, the labeling of iter 0 was over and nothing was pruned: 124
    blocks of the exploration of 11-24 (201 frames) sat under the paths of the
    present trajectories (301 frames), and frame 204 was looked for in them."""
    cache = tmp_path / "soap_cache"
    cache.mkdir()
    present = _block(cache, T1, 301, digest="now")
    earlier = _block(cache, T1, 201, digest="then")
    earlier_t2 = _block(cache, T2, 201, digest="then")  # the present T2 has no candidate
    before = {fn: os.path.getsize(fn) for fn in (present, earlier, earlier_t2)}
    info = S.prune_feature_cache(str(cache), {T1: [204, 7]}, max_iter=0)
    assert {k: v for k, v in info.items() if k != "freed_bytes"} == {
        "blocks": 3, "deleted": 2, "pruned": 1, "kept_frames": 2, "without_key": 0}
    assert info["freed_bytes"] == before[earlier] + before[earlier_t2] + before[present] - os.path.getsize(present)
    # the present trajectory keeps its two labeled frames
    full = np.arange(301 * 4, dtype=np.float32).reshape(301, 4)
    assert np.array_equal(np.load(present), full[[7, 204]])
    assert _key(present) == {"block_id": T1, "digest": "now", "frames": 301, "kept": [7, 204]}
    # the block of the earlier exploration, too short for frame 204, and the one without candidates
    assert not os.path.exists(earlier) and not os.path.exists(S._cache_key_file(earlier))
    assert not os.path.exists(earlier_t2) and not os.path.exists(S._cache_key_file(earlier_t2))


def test_an_earlier_block_long_enough_for_the_candidates_is_cut_as_well(tmp_path):
    """It cannot be told from the block of the present trajectory: a few rows
    are left over, never hit again (another digest)."""
    cache = tmp_path / "soap_cache"
    cache.mkdir()
    present = _block(cache, T1, 301, digest="now")
    earlier = _block(cache, T1, 250, digest="then")
    info = S.prune_feature_cache(str(cache), {T1: [7, 204]}, max_iter=0)
    assert info["deleted"] == 0 and info["pruned"] == 2 and info["kept_frames"] == 4
    assert np.load(present).shape == (2, 4) and np.load(earlier).shape == (2, 4)
    assert _key(present)["kept"] == [7, 204] == _key(earlier)["kept"]


def _trajectory(block_id, n, digest):
    return {"origin": block_id, "frame_idx": np.arange(3, n), "digest": digest,
            "type_map": ["Si", "O"], "coord": np.zeros((n - 3, 6)), "natoms": 2}


def test_a_cut_down_block_is_computed_again_as_a_whole(tmp_path, monkeypatch):
    cache = tmp_path / "soap_cache"
    cache.mkdir()
    calls = []

    def features(system, settings, n_jobs):
        calls.append(1)
        return np.full((10, 4), 5.0, np.float32)

    monkeypatch.setattr(F, "soap_features", features)
    monkeypatch.setattr(D, "load_modd_frames", lambda *a, **k: {"coord": np.zeros((10, 6))})
    system = _trajectory(T1, 10, "d")
    block, hit = S.cached_soap_features(T1, system, SETTINGS, str(cache))
    assert not hit and len(calls) == 1 and block.shape == (7, 4)
    fn = S._feature_cache_file(str(cache), T1, SETTINGS, "d")
    assert _key(fn) == {"block_id": T1, "digest": "d", "frames": 10}
    assert S.prune_feature_cache(str(cache), {T1: [4]}, 0)["pruned"] == 1
    assert np.load(fn).shape == (1, 4) and _key(fn)["kept"] == [4]
    # too few rows for the whole trajectory: not served from the cache
    block, hit = S.cached_soap_features(T1, system, SETTINGS, str(cache))
    assert not hit and len(calls) == 2 and block.shape == (7, 4)
    assert _key(fn) == {"block_id": T1, "digest": "d", "frames": 10}  # whole again
    block, hit = S.cached_soap_features(T1, system, SETTINGS, str(cache))
    assert hit and len(calls) == 2 and block.shape == (7, 4)


def test_a_block_cached_before_the_keys_existed_gets_its_key_on_a_hit(tmp_path, monkeypatch):
    cache = tmp_path / "soap_cache"
    cache.mkdir()
    fn = _block(cache, LAB, 5, key=False)
    calls = []
    monkeypatch.setattr(F, "soap_features", lambda *a, **k: calls.append(1))
    system = {"coord": np.zeros((5, 6)), "path": "CaSiO3", "digest": "d"}  # labeled data: no origin
    block, hit = S.cached_soap_features(LAB, system, SETTINGS, str(cache))
    assert hit and not calls and block.shape == (5, 4)
    assert _key(fn) == {"block_id": LAB, "digest": "d", "frames": 5}
