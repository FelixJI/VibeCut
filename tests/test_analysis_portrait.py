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
