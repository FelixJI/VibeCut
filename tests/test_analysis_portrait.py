"""The same moment and direction must survive a change of aspect."""

import pytest

from vibecut.analysis.portrait import side_proposal
from vibecut.analysis.views import ViewSpec


def image(*patches, base=(16, 128, 128)):
    # Square YUV444 at the same focal length. The landscape is rows
    # [35, 125), the centre-cropped portrait is columns [35, 125).
    planes = [bytearray([value]) * 160**2 for value in base]
    for left, top, width, height, channel, value in patches:
        for y in range(top, top + height):
            i = 160 * y + left
            planes[channel][i:i + width] = bytes([value]) * width
    return b"".join(planes)


WEST = ViewSpec("west", -90, 0)
RIGHT = (134, 76, 8, 8, 0, 220)
LEFT = (18, 76, 8, 8, 0, 220)


@pytest.mark.parametrize("view,side", [
    (WEST, RIGHT), (WEST, LEFT), (ViewSpec("seam", 150, 0), RIGHT),
    (ViewSpec("sky", 180, 55, h_fov_deg=120), RIGHT),
    (ViewSpec("ground", -90, -55, h_fov_deg=120), LEFT),
])
def test_proposal_reprojects_the_original_patch(view, side):
    held = side_proposal(view, image(side) * 3, frames=3)
    assert held is not None and held.h_fov_deg == pytest.approx(view.vfov_deg())
    assert held.roll_deg == view.roll_deg
    x, y = view.project_px(held.yaw_deg, held.pitch_deg)
    assert x / view.width == pytest.approx((side[0] + 4) / 160)
    assert y / view.height == pytest.approx(.5)


@pytest.mark.parametrize("channel,value", [(0, 16), (1, 75), (2, 180)])
def test_dark_or_chroma_only_region_can_drift_a_little(channel, value):
    frames = b"".join(image((x, 59, 8, 6, channel, value), base=(200, 128, 128))
                      for x in (138, 138, 137, 136, 135, 134))
    held = side_proposal(WEST, frames, frames=6)
    x, y = WEST.project_px(held.yaw_deg, held.pitch_deg)
    assert x / WEST.width == pytest.approx(140 / 160, abs=.01)
    assert y / WEST.height == pytest.approx((62 - 35) / 90, abs=.01)


@pytest.mark.parametrize("patches", [
    (), (RIGHT, LEFT), (RIGHT, (134, 66, 6, 5, 2, 200)),  # separate areas
    ((121, 78, 8, 8, 0, 220),), ((134, 33, 8, 8, 0, 220),),  # crops
    ((153, 75, 7, 7, 0, 220),), ((134, 76, 8, 8, 0, 29),),  # cut off / dim
    ((134, 76, 1, 1, 0, 220),), ((128, 45, 28, 65, 0, 220),),
    (RIGHT, (52, 3, 1, 1, 2, 129)), (RIGHT, (84, 64, 1, 1, 0, 17)),
])
def test_never_decide_from_a_few_samples_or_brightness_alone(patches):
    good = image(RIGHT)
    assert side_proposal(WEST, good * 7 + image(*patches) + good * 8, frames=16) is None


def test_refuse_a_jump_or_change_in_centre_over_time():
    good = image(RIGHT)
    for different in (image(LEFT), image((134, 84, 8, 8, 0, 220)),
                      image(RIGHT, base=(16, 127, 128))):
        assert side_proposal(WEST, good + different + good, frames=3) is None


def test_incomplete_or_extra_frames_cannot_suggest_a_direction():
    good = image(RIGHT)
    for data in (b"", good, good * 2 + good[:-1], good * 3 + b"\0"):
        assert side_proposal(WEST, data, frames=3) is None


def test_refuse_slow_drift_across_a_large_distance():
    data = b"".join(image((x, 76, 6, 6, 0, 220)) for x in range(130, 148, 2))
    assert side_proposal(WEST, data, frames=9) is None


def test_reject_a_single_instant_or_a_different_crop_geometry():
    good = image(RIGHT)
    assert side_proposal(WEST, good, frames=1) is None
    square = ViewSpec("square", 0, 0, width=300, height=300)
    assert side_proposal(square, good * 3, frames=3) is None


def _stats(frame, color=(16, 128, 128), *, peak=None):
    rows = [f"frame:{frame}    pts:{frame}       pts_time:{frame / 25}"]
    for plane, lo, hi in zip("YUV", color, peak or color):
        rows.extend([f"lavfi.signalstats.{plane}MIN={lo}", f"lavfi.signalstats.{plane}MAX={hi}"])
    return ("\n".join(rows) + "\n").encode("ascii")


@pytest.mark.parametrize("depth", [8, 10])
def test_matching_flat_fields_at_both_sizes_allow_the_suggestion(depth):
    from vibecut.analysis.portrait import checked_side_proposal

    sizes = []
    data = image(RIGHT) * 3

    def check(w, h):
        sizes.append((w, h))
        color = tuple(value << (depth - 8) for value in (16, 128, 128))
        return b"".join(_stats(i, color) for i in range(3))

    expected = side_proposal(WEST, data, frames=3)
    assert checked_side_proposal(WEST, data, frames=3, depth=depth, read=check) == expected
    assert expected is not None and sizes == [(360, 640), (1080, 1920)]
    assert checked_side_proposal(WEST, image() * 3, frames=3, depth=depth,
                                 read=lambda *args: pytest.fail("no proposal to verify")) is None


@pytest.mark.parametrize("size", [(360, 640), (1080, 1920)])
@pytest.mark.parametrize("middle", [
    _stats(1, peak=(17, 128, 128)), _stats(1, peak=(16, 129, 128)),
    _stats(1, peak=(16, 128, 129)), _stats(1, (16, 127, 128)),
    b"", _stats(0), _stats(1) * 2, _stats(1).replace(b"pts:1", b"pts:3"),
    _stats(1).replace(b"VMIN=128", b"VMIN=?"), _stats(1) + b"lavfi.signalstats.YMIN=16\n",
    _stats(1).replace(b"YMAX=16", b"lost=16"),
])
def test_detail_or_incomplete_measurements_protect_the_old_view(size, middle):
    from vibecut.analysis.portrait import checked_side_proposal

    def check(w, h):
        return _stats(0) + (middle if (w, h) == size else _stats(1)) + _stats(2)

    assert checked_side_proposal(WEST, image(RIGHT) * 3, frames=3, depth=8, read=check) is None


def test_veto_a_single_ten_bit_code_or_a_different_background():
    from vibecut.analysis.portrait import checked_side_proposal

    def decide(a, b):
        def check(w, h):
            return _stats(0, a) + _stats(1, a, peak=b)
        return checked_side_proposal(WEST, image(LEFT) * 2, frames=2, depth=10, read=check)

    assert decide((64, 512, 512), (64, 512, 513)) is None
    assert decide((220, 512, 512), (220, 512, 512)) is None


def _drift(i, *, side=1, channel=0, value=224):
    # A static detail near the top of the portrait and motion near one side.
    x = 110 + i
    return image((x if side > 0 else 160 - x - 12, 62, 12, 12, channel, value),
                 (77, 13, 5, 5, 0, 108))


@pytest.mark.parametrize("direction,pitch,channel", [(1, 0, 0), (-1, 0, 1), (1, 30, 2), (-1, -30, 0)])
def test_edge_motion_can_widen_without_losing_the_original_view(direction, pitch, channel):
    from dataclasses import replace
    from vibecut.analysis.portrait import motion_proposal

    view = ViewSpec("seam", 177 * direction, pitch)
    frames = [_drift(i, side=direction, channel=channel) for i in range(17)]
    assert side_proposal(view, b"".join(frames), frames=len(frames)) is None
    proposed = motion_proposal(view, b"".join(frames), frames=len(frames))
    assert proposed is not None
    assert motion_proposal(view, b"".join(reversed(frames)), frames=len(frames)) == proposed
    assert view.vfov_deg() < proposed.h_fov_deg < view.h_fov_deg
    assert direction * proposed.yaw_deg < 0  # crossed the panorama seam
    old = replace(view, width=360, height=640, h_fov_deg=view.vfov_deg())
    new = replace(old, yaw_deg=proposed.yaw_deg, pitch_deg=proposed.pitch_deg, h_fov_deg=proposed.h_fov_deg)
    for i in range(11):
        for j in range(11):
            x, y = i / 10, j / 10
            px, py = new.project_px(*old.direction_at_px(x * old.width, y * old.height))
            margin = .1 if .1 <= x <= .9 and .1 <= y <= .9 else 0
            assert margin <= px / new.width <= 1 - margin
            assert margin <= py / new.height <= 1 - margin

            ray = view.direction_at_px((.5 + x * direction / 2) * view.width, y * view.height)
            px, py = new.project_px(*ray)
            assert .05 <= px / new.width <= .95 and .05 <= py / new.height <= .95


def test_motion_preview_cache_payload_survives_project_reload():
    import json

    from vibecut.analysis.portrait import motion_proposal
    from vibecut.core.contracts import CameraView

    data = b"".join(_drift(i) for i in range(16))
    view = motion_proposal(WEST, data, frames=16)
    assert view is not None
    saved = json.dumps(view.to_json(), sort_keys=True)
    reopened = CameraView.from_json(json.loads(saved))
    # The render cache consumes JSON. Numeric equality can hide a change
    # from an integer to a float that forces a second render on first use.
    assert json.dumps(reopened.to_json(), sort_keys=True) == saved


def test_motion_is_not_a_license_to_follow_flashes_or_guess_a_subject():
    from vibecut.analysis.portrait import motion_proposal

    drift = [_drift(i) for i in range(16)]
    for frames in (
        [image(RIGHT)] * 16,
        [image(RIGHT), image()] * 8,
        [image()] * 15 + [image(RIGHT)],
        [_drift(i, value=44) for i in range(16)],
        [image((54 + i, 60, 12, 12, 0, 200)) for i in range(16)],
        [image((110 + i, 60, 12, 12, 0, 200), (29 - i, 60, 12, 12, 1, 200)) for i in range(16)],
        [image((110 + i, 45, 12, 12, 0, 200), (110 + i, 102, 12, 12, 1, 200)) for i in range(16)],
        drift[:8] + [_drift(i, side=-1) for i in range(8, 16)],
        drift[:8] + drift[:1] * 8,
        drift[:8] + list(reversed(drift[:8])),
        drift[:8] + [image((76, 2, 12, 12, 0, 224))] + drift[9:],
    ):
        assert motion_proposal(WEST, b"".join(frames), frames=16) is None


def test_side_motion_needs_persistent_evidence_inside_the_selected_landscape():
    from vibecut.analysis.portrait import motion_proposal

    # The top/bottom strips of the square were never in the landscape.
    for frames in (
        [image((116, 3 + i, 8, 9, 0, 218)) for i in range(16)],
        [image((36, 128 + i, 8, 9, 2, 218)) for i in range(16)],
        [image((112 + i // 4, 64, 16, 10, 0, 220)) if i % 4 == 2 else image() for i in range(16)],
        [image((114 + i // 15, 64, 12, 12, 0, 220)) if i % 15 == 1 else image() for i in range(60)],
    ):
        assert motion_proposal(WEST, b"".join(frames), frames=len(frames)) is None
    edge = b"".join(image((116, 45 + i, 8, 9, 0, 218)) for i in range(16))
    assert motion_proposal(WEST, edge, frames=16) is not None


def test_motion_holds_on_short_incomplete_or_unsupported_views():
    from vibecut.analysis.portrait import motion_proposal

    data = b"".join(_drift(i) for i in range(16))
    assert motion_proposal(WEST, data[:-1], frames=16) is None
    assert motion_proposal(WEST, data[:len(data) // 2], frames=8) is None
    for view in (ViewSpec("square", 0, 0, width=80, height=80), ViewSpec("rolled", 0, 0, 10),
                 ViewSpec("sky", 0, 55, h_fov_deg=120), ViewSpec("ground", 180, -55, h_fov_deg=120)):
        assert motion_proposal(view, data, frames=16) is None
