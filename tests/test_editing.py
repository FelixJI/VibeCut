"""Non-destructive changes to saved sequences, using original shot numbers."""

from fractions import Fraction as F

import pytest

from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
from vibecut.editing import recut_sequence, resolve_sequence


@pytest.fixture
def original():
    fps = F(30000, 1001)

    def clip(source, start, kind):
        # The camera has an explicit jump, followed by a moving shot.
        t = F(start)
        keys = ((t, CameraView(-45)), (t + 10 / fps, CameraView(15)),
                (t + 60 / fps, CameraView(65)))
        path = BoundCameraPath(source, "9:16", CameraPath(CONTRACT_VERSION, keys, kind),
                               cuts=(keys[1][0],), schema_version=2 if kind == "derived" else 1)
        return SequenceClip(source, t, keys[-1][0], path)

    return SequencePlan((clip("a", 2, "user"), clip("b", 1, "user"), clip("a", 5, "derived")),
                        fps, "9:16", audio=False)


def test_resolve_full_id_or_unique_prefix_never_guesses(original):
    first, second = "01234567a" + "1" * 23, "01234567b" + "2" * 23
    saved = {first: original, second: recut_sequence(original, keep=[2])}
    assert resolve_sequence(saved, second) == (second, saved[second])
    assert resolve_sequence(saved, first[:9]) == (first, original)
    assert resolve_sequence({first[:8]: original, second: saved[second]}, first[:8]) == (first[:8], original)
    for choices, ref in ((saved, first[:8]), ({first: original}, first[:7]), (saved, ""),
                         (saved, "ffffffff"), ({}, first)):
        with pytest.raises(ValueError):
            resolve_sequence(choices, ref)


def test_original_shot_numbers_survive_reorder_and_frame_trims(original):
    before = original.to_json()
    edited = recut_sequence(original, keep=[3, 1], trims=[(1, 10, 5), (3, 1, 0)])
    fps = original.project_fps
    assert (edited.project_fps, edited.aspect, edited.audio) == (fps, "9:16", False)
    third, first = edited.clips
    assert third.path == original.clips[2].path and first.path == original.clips[0].path
    assert third.cut_in_rel == 5 + 1 / fps and third.cut_out_rel == 5 + 60 / fps
    assert first.cut_in_rel == 2 + 10 / fps and first.cut_out_rel == 2 + 55 / fps
    assert first.path.evaluate(first.cut_in_rel).yaw_deg == 15
    assert first.path.evaluate(first.cut_in_rel + 1 / fps).yaw_deg == pytest.approx(16)
    assert edited.duration_rel * fps == 104
    assert original.to_json() == before
    assert SequencePlan.from_json(edited.to_json()) == edited


def test_keep_all_by_default_and_single_frame_remaining(original):
    assert recut_sequence(original) == original
    edited = recut_sequence(original, trims=[(2, 58, 1)])
    assert edited.clips[::2] == original.clips[::2]
    assert edited.clips[1].source_id == "b"
    assert edited.clips[1].duration_rel == 1 / original.project_fps


@pytest.mark.parametrize("keep, trims", [
    ([], None), ([0], None), ([-1], None), ([4], None), ([1, 1], None),
    ([True], None), ([1.5], None), ([2], [(1, 0, 1)]),
    (None, [(1, 59, 1)]), (None, [(1, 60, 1)]), (None, [(1, -1, 0)]),
    (None, [(1, 0, -1)]), (None, [(1, 0.0, 1)]), (None, [(3, 1, True)]),
    (None, [(False, 1, 1)]), (None, [(0, 1, 1)]), (None, [(4, 1, 1)]),
    (None, [(1, 1, 0), (1, 0, 1)]),
])
def test_refuse_invalid_or_conflicting_edits(original, keep, trims):
    before = original.to_json()
    with pytest.raises(ValueError):
        recut_sequence(original, keep=keep, trims=trims)
    assert original.to_json() == before
