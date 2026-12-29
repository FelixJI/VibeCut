"""Compare media and output locations before creating any directories."""

from pathlib import PurePath, PureWindowsPath


def output_name_error(path: PurePath) -> str | None:
    if isinstance(path, PureWindowsPath):
        # Win32 can trim a component when mkdir creates it, even though
        # resolve() kept the spelling while the directory did not exist.
        for part in path.parts:
            if part in (path.anchor, ".."):
                continue
            if part.endswith((" ", ".")) or ":" in part:
                return f"请更换 Windows 输出路径，名称不能含冒号或以点、空格结尾  {part!r}"
    return None


def location_key(resolved: PurePath) -> PurePath:
    """Compare already resolved paths. Never use this key as a write target."""
    if not isinstance(resolved, PureWindowsPath):
        return resolved
    # A long-path prefix can survive resolve() even on an existing drive.
    anchor = resolved.anchor
    if anchor.upper().startswith("\\\\?\\UNC\\"):
        anchor = "\\\\" + anchor[8:]
    elif anchor.startswith("\\\\?\\") and resolved.drive.endswith(":"):
        anchor = anchor[4:]
    return PureWindowsPath(anchor, *(part.rstrip(" .") for part in resolved.parts[1:]))
