"""Read FFmpeg's non-seekable AVI output, one MJPEG packet per view.

The muxer labels and length-prefixes each packet. Never split on byte
patterns in the images or rely on the order the encoders finish in.
This is only for our own bounded pipe, not a general AVI or JPEG reader.
"""

from __future__ import annotations

from collections.abc import Callable
import struct

from vibecut.analysis.errors import ExtractionError
from vibecut.analysis.jpeg import check_image
from vibecut.analysis.views import ViewSpec


def read_views(
    data: bytes, views: tuple[ViewSpec, ...], *, check: Callable[[], object] | None = None,
) -> tuple[bytes, ...]:
    """Read only complete RIFF chunks. Pipe sizes for RIFF and movi are open."""
    if not data.startswith(b"RIFF\xff\xff\xff\xffAVI LIST") or data[20:24] != b"hdrl":
        raise ExtractionError("missing perspective batch header")
    expected = {f"{i:02d}dc".encode(): i for i in range(len(views))}
    images = {}
    in_video = False
    pos = 12
    while pos + 8 <= len(data):
        tag, size = struct.unpack_from("<4sI", data, pos)
        pos += 8
        if not in_video and tag == b"LIST" and size == 0xFFFFFFFF and data[pos:pos + 4] == b"movi":
            in_video = True
            pos += 4
            continue
        end = pos + size
        if end + size % 2 > len(data):
            raise ExtractionError("truncated perspective batch")
        if in_video:
            index = expected.pop(tag, None)
            if index is None:
                raise ExtractionError("unexpected or repeated perspective stream")
            image = data[pos:end]
            check_image(image, views[index], check=check)
            images[index] = image
        elif tag not in (b"LIST", b"JUNK") or size < 4:
            raise ExtractionError("invalid perspective batch header")
        pos = end + size % 2  # RIFF pads odd-sized chunks to a word boundary.
    if expected or pos != len(data):
        raise ExtractionError("incomplete perspective batch")
    return tuple(images[i] for i in range(len(views)))
