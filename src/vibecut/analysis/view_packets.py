"""Read FFmpeg's non-seekable AVI output, one MJPEG packet per view.

The muxer labels and length-prefixes each packet. Never split on byte
patterns in the images or rely on the order the encoders finish in.
This is only for our own bounded pipe, not a general AVI or JPEG reader.
"""

from __future__ import annotations

import re
import struct

from vibecut.analysis.errors import ExtractionError
from vibecut.analysis.views import ViewSpec


def _check_image(image: bytes, view: ViewSpec) -> None:
    """Check the structure and dimensions of a single baseline MJPEG scan."""
    if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
        raise ExtractionError("incomplete perspective jpeg")
    pos = 2
    limit = len(image) - 2
    markers = set()
    while pos + 4 <= limit:
        prefix, marker, size = struct.unpack_from(">BBH", image, pos)
        pos += 2
        if prefix != 0xFF or size < 2 or pos + size > limit:
            break
        if marker == 0xDB:  # DQT: selector and 64 coefficients per 8-bit table
            if size < 67 or (size - 2) % 65:
                break
        elif marker == 0xC4:  # DHT: selector, 16 code counts, then the symbols
            cursor = pos + 2
            while cursor + 17 <= pos + size:
                symbols = sum(image[cursor + 1:cursor + 17])
                if not 1 <= symbols <= 256:
                    break
                cursor += 17 + symbols
            if cursor == pos + 2 or cursor != pos + size:
                break
        elif marker == 0xC0:  # SOF0: precision, height, width and component count
            if size != 17 or marker in markers:
                break
            precision, height, width, count = struct.unpack_from(">BHHB", image, pos + 2)
            if (precision, width, height, count) != (8, view.width, view.height, 3):
                raise ExtractionError("unexpected perspective jpeg dimensions or format")
        elif marker == 0xDA:  # SOS, after frame, quantisation and Huffman tables
            if size != 12 or image[pos + 2] != 3 or not {0xC0, 0xDB, 0xC4} <= markers:
                break
            scan = image[pos + size:limit]
            # At least a DC and an AC code bit per 8x8 luma block, even
            # before counting chroma. Stuffed bytes and restarts are legal.
            blocks = ((view.width + 7) // 8) * ((view.height + 7) // 8)
            if len(scan) * 4 < blocks or scan.endswith(b"\xff") or re.search(rb"\xff[^\x00\xd0-\xd7]", scan):
                break
            return
        elif marker not in (0xDD, 0xFE) and not 0xE0 <= marker <= 0xEF:
            break
        markers.add(marker)
        pos += size
    raise ExtractionError("invalid perspective jpeg segments")


def read_views(data: bytes, views: tuple[ViewSpec, ...]) -> tuple[bytes, ...]:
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
            _check_image(image, views[index])
            images[index] = image
        elif tag not in (b"LIST", b"JUNK") or size < 4:
            raise ExtractionError("invalid perspective batch header")
        pos = end + size % 2  # RIFF pads odd-sized chunks to a word boundary.
    if expected or pos != len(data):
        raise ExtractionError("incomplete perspective batch")
    return tuple(images[i] for i in range(len(views)))
