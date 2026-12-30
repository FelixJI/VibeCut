"""Check the single interleaved baseline JPEG scan produced by FFmpeg.

Only consume the Huffman symbols and skip their amplitude bits (ITU-T T.81,
Annexes B, C and F). This proves there are enough coded blocks for the
requested picture without another decoder process or reconstructing pixels.
"""

from __future__ import annotations

from collections.abc import Callable
import re
import struct

from vibecut.analysis.errors import ExtractionError
from vibecut.analysis.views import ViewSpec


def _tables(payload, tables):
    """Expand canonical codes into 16-bit lookups, at most two DC and two AC."""
    while payload:
        ident = payload[0]
        if ident not in (0, 1, 0x10, 0x11) or ident in tables or len(payload) < 18:
            raise ExtractionError("invalid perspective jpeg Huffman table")
        if not 1 <= sum(payload[1:17]) <= 256:
            raise ExtractionError("invalid perspective jpeg symbol count")
        table = []
        cursor = 17  # selector and the 16 code counts
        for bits, count in enumerate(payload[1:17], 1):
            span = 1 << (16 - bits)
            # The all-ones prefix is reserved for padding.
            if cursor + count > len(payload) or len(table) + count * span >= 65536:
                raise ExtractionError("invalid perspective jpeg code counts")
            for value in payload[cursor:cursor + count]:
                if ident < 0x10:
                    if value > 11:
                        raise ExtractionError("invalid perspective jpeg DC category")
                    entry = (bits + value, 0)
                elif value == 0:  # end of block
                    entry = (bits, 0)
                elif value == 0xF0:  # 16 zero coefficients
                    entry = (bits, 16)
                elif 1 <= value % 16 <= 10:
                    entry = (bits + value % 16, 1 + value // 16)
                else:
                    raise ExtractionError("invalid perspective jpeg AC symbol")
                table.extend([entry] * span)
            cursor += count
        tables[ident] = table
        payload = payload[cursor:]


def _scan(data, blocks, units, check):
    """Walk a restart interval. Each block has a DC value and 63 AC positions."""
    if not data or re.search(rb"\xff(?!\x00)", data):
        raise ExtractionError("invalid perspective jpeg scan marker")
    data = data.replace(b"\xff\x00", b"\xff")
    length = len(data) * 8
    # Peek at 16 bits from any bit offset, including at the end. The
    # padding cannot satisfy an extra block and never counts as input.
    last = data[-1]
    data += b"\xff" * 4
    word = struct.Struct(">I").unpack_from
    bit = 0
    try:
        for unit in range(units):
            if check is not None and unit % 256 == 0:
                check()
            for dc, ac in blocks:
                prefix = (word(data, bit >> 3)[0] >> (16 - (bit & 7))) & 0xFFFF
                bit += dc[prefix][0]
                position = 1
                while position < 64:
                    prefix = (word(data, bit >> 3)[0] >> (16 - (bit & 7))) & 0xFFFF
                    width, advance = ac[prefix]
                    bit += width
                    if not advance:
                        break
                    position += advance
                if position > 64:
                    raise ExtractionError("perspective jpeg AC run exceeds block")
    except (IndexError, struct.error) as exc:
        raise ExtractionError("incomplete perspective jpeg scan") from exc
    padding = length - bit
    if not 0 <= padding <= 7 or (last + 1) % (1 << padding):
        raise ExtractionError("invalid perspective jpeg scan length or padding")


def _intervals(image, pos, end, blocks, units, restart, check):
    """Each restart interval starts on a byte boundary with a fresh predictor."""
    index = 0
    while restart and units > restart:
        mark = image.find(bytes((0xFF, 0xD0 + index % 8)), pos, end)
        if mark < 0:
            raise ExtractionError("missing perspective jpeg restart marker")
        _scan(image[pos:mark], blocks, restart, check)
        pos = mark + 2
        units -= restart
        index += 1
    _scan(image[pos:end], blocks, units, check)


def check_image(image: bytes, view: ViewSpec, *, check: Callable[[], object] | None = None) -> None:
    if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
        raise ExtractionError("incomplete perspective jpeg")
    tables = {}
    quant = set()
    components = {}
    restart = 0
    pos, end = 2, len(image) - 2
    while pos + 4 <= end:
        prefix, marker, size = struct.unpack_from(">BBH", image, pos)
        if prefix != 0xFF or size < 2 or pos + 2 + size > end:
            break
        payload = image[pos + 4:pos + 2 + size]
        pos += 2 + size
        if marker == 0xDB:  # DQT, 8-bit quantisation tables
            if not payload or len(payload) % 65:
                break
            for i in range(0, len(payload), 65):
                if payload[i] > 3 or 0 in payload[i + 1:i + 65]:
                    raise ExtractionError("invalid perspective jpeg quantisation table")
                quant.add(payload[i])
        elif marker == 0xC4:  # DHT
            if not payload:
                break
            _tables(payload, tables)
        elif marker == 0xDD:  # DRI
            if size != 4:
                break
            restart = int.from_bytes(payload, "big")
        elif marker == 0xC0:  # SOF0
            if size != 17 or components:
                break
            precision, height, width, count = struct.unpack_from(">BHHB", payload)
            if (precision, width, height, count) != (8, view.width, view.height, 3):
                raise ExtractionError("unexpected perspective jpeg dimensions or format")
            for ident, factors, table in struct.iter_unpack("BBB", payload[6:]):
                if ident in components or factors not in (0x11, 0x12, 0x21, 0x22):
                    raise ExtractionError("unexpected perspective jpeg component")
                components[ident] = (factors >> 4, factors & 15, table)
        elif marker == 0xDA:  # SOS, all components in frame order
            if (size != 12 or payload[0] != 3 or payload[-3:] != b"\x00\x3f\x00"
                    or tuple(payload[1:7:2]) != tuple(components)):
                break
            blocks = []
            for (x, y, table), selector in zip(components.values(), payload[2:7:2], strict=True):
                dc, ac = selector >> 4, 0x10 + (selector & 15)
                if table not in quant or dc not in tables or ac not in tables:
                    raise ExtractionError("missing perspective jpeg table")
                blocks.extend([(tables[dc], tables[ac])] * (x * y))
            # Each minimum coded unit includes the subsampled chroma blocks.
            dx = 8 * max(c[0] for c in components.values())
            dy = 8 * max(c[1] for c in components.values())
            units = ((view.width + dx - 1) // dx) * ((view.height + dy - 1) // dy)
            _intervals(image, pos, end, blocks, units, restart, check)
            return
        elif marker != 0xFE and not 0xE0 <= marker <= 0xEF:
            break
    raise ExtractionError("invalid perspective jpeg segments")
