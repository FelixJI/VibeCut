from fractions import Fraction
from random import Random

import pytest

from vibecut.analysis.views import ViewSpec
from vibecut.director.tracker import track_view

_VIEW = ViewSpec("seam", 179.0, 0.0, width=64, height=48)
_SIZE = 8
_SEED = (26 / _VIEW.width, 20 / _VIEW.height, _SIZE / _VIEW.width, _SIZE / _VIEW.height)
_RNG = Random(16)
_PATCH = bytes(_RNG.randrange(25, 222) for _ in range(_SIZE**2))


def _frame(*boxes: tuple[int, int], brightening: int = 0) -> bytes:
    frame = bytearray([113]) * (_VIEW.width * _VIEW.height)
    for x, y in boxes:
        for row in range(_SIZE):
            start = (y + row) * _VIEW.width + x
            pattern = _PATCH[row * _SIZE : (row + 1) * _SIZE]
            frame[start : start + _SIZE] = bytes(value + brightening for value in pattern)
    return bytes(frame)


def _frames(*images: bytes) -> list[tuple[Fraction, bytes]]:
    return [(Fraction(i + 11, 24), image) for i, image in enumerate(images)]


def test_tracks_motion_across_yaw_seam_with_exact_presentation_times():
    frames = _frames(_frame((26, 20)), _frame((30, 18), brightening=15), _frame((34, 19)))
    points = track_view(_VIEW, iter(frames), _SEED)

    assert [point.status for point in points] == ["seed", "tracked", "tracked"]
    assert [point.time for point in points] == [time for time, _ in frames]
    assert points[0].yaw > 0 > points[1].yaw
    for point, center in zip(points, [(30, 24), (34, 22), (38, 23)]):
        assert (point.yaw, point.pitch) == pytest.approx(_VIEW.direction_at_px(*center))
        assert 0 < point.confidence <= 1


@pytest.mark.parametrize(
    ("seed", "next_frame", "failure"),
    [
        (_frame((26, 20)), _frame((21, 20), (31, 20)), "ambiguous"),
        (_frame((26, 20)), _frame(), "lost"),
        (_frame(), _frame((26, 20)), "lost"),
    ],
)
def test_failure_requires_a_new_seed(seed, next_frame, failure):
    points = track_view(_VIEW, _frames(seed, next_frame, _frame((26, 20))), _SEED)

    assert [point.status for point in points] == ["seed", failure, "needs-seed"]
    assert all(point.yaw is None and point.pitch is None and point.confidence == 0 for point in points[1:])


@pytest.mark.parametrize("bbox", [(0, 0, float("nan"), 1), (-0.01, 0, 1, 1), (0.75, 0, 0.5, 1), (0, 0, 0, 1)])
def test_rejects_invalid_seed_box(bbox):
    with pytest.raises(ValueError, match="seed_bbox"):
        track_view(_VIEW, _frames(_frame()), bbox)


def test_validates_all_frames_even_after_track_is_lost():
    frames = _frames(_frame(), _frame(), b"bad length")
    with pytest.raises(ValueError, match="gray8"):
        track_view(_VIEW, frames, _SEED)

    frames = _frames(_frame(), _frame(), _frame())
    frames[-1] = frames[-2]
    with pytest.raises(ValueError, match="strictly increasing"):
        track_view(_VIEW, frames, _SEED)


def test_rejects_empty_frames_or_oversized_views():
    with pytest.raises(ValueError, match="at least one frame"):
        track_view(_VIEW, [], _SEED)
    with pytest.raises(ValueError, match="view size"):
        track_view(ViewSpec("large", 0.0, 0.0, width=257, height=48), [], _SEED)


def test_sparse_match_cannot_accept_an_inverted_dense_decoy():
    rng = Random(121)
    view = ViewSpec("alias", 0, 0, width=96, height=54)
    pixels = [[rng.randint(32, 223) for _ in range(16)] for _ in range(16)]
    seed, next_frame = [bytearray([125]) * (96 * 54) for _ in range(2)]
    for y, row in enumerate(pixels):
        for x, value in enumerate(row):
            seed[(16 + y) * 96 + 40 + x] = value
            next_frame[(16 + y) * 96 + 44 + x] = value if x % 2 and y % 2 else 255 - value
    points = track_view(view, _frames(bytes(seed), bytes(next_frame)), (40 / 96, 16 / 54, 16 / 96, 16 / 54))
    assert points[1].status == "lost"
    assert points[1].yaw is None
