"""Editing coordinates are anchored to the actual decoded saved preview."""

from dataclasses import replace

import pytest
from test_editing import original

from vibecut.core.contracts import CameraView
from vibecut.ui.timeline import Changes, keep_locked, locate, point_at


def test_pick_uses_the_saved_motion_and_the_correct_side_of_a_cut(original):
    assert locate(original, 9) == (1, 9, CameraView(-45))
    assert locate(original, 10) == (1, 10, CameraView(15))
    assert locate(original, 60) == (2, 0, CameraView(-45))
    shot, offset, camera = point_at(original, 140, .5, .5)
    assert (shot, offset) == (3, 20)
    assert camera.yaw_deg == pytest.approx(25)
    assert point_at(original, 140, .75, .25)[2].pitch_deg > 0
    assert point_at(original, 140, .75, .25)[2].yaw_deg > camera.yaw_deg
    with pytest.raises(ValueError):
        locate(original, 180)
    with pytest.raises(ValueError):
        point_at(original, 140, -.1, .25)


def test_pending_camera_is_relative_to_the_reordered_trimmed_shot(original):
    changes = Changes(trims={3: (8, 2)}, keys={3: {8: CameraView(178), 57: CameraView(-178)}})
    options = changes.options(original, [3, 1])
    assert options == ["--keep", 3, 1, "--trim", 3, 8, 2,
                       "--keyframe", 3, 0, 178, 0, 90, "--keyframe", 3, 49, -178, 0, 90]
    changes.trims[3] = (9, 2)
    with pytest.raises(ValueError, match="保留区间"):
        changes.options(original, [3, 1])
    assert locate(original, 120) == (3, 0, CameraView(-45))


def test_refill_keeps_both_locks_and_never_uses_a_conflicting_offer(original):
    # The first two offered shots use protected intervals, only the third fits.
    assert keep_locked(original, "old", original, "new") == [
        "--take", "old", 1, "--take", "old", 2, "--take", "new", 3]
    with pytest.raises(ValueError, match="不足"):
        keep_locked(original, "old", replace(original, clips=original.clips[:2]), "new")
    with pytest.raises(ValueError, match="声音"):
        keep_locked(original, "old", replace(original, audio=True), "new")
