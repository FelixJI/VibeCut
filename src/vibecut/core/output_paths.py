"""Compare media and output locations before creating any directories."""

import ntpath
import os
from pathlib import Path, PurePath, PureWindowsPath


def temporary_label(path: PurePath) -> str:
    """Keep normal titles readable without limiting the final filename."""
    # Leave space in a 255-byte directory entry for the UUID and suffixes
    # even when each character of the title takes four UTF-8 bytes.
    return path.name[:48]


def _windows_reserved(name: str) -> bool:
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(name)
    # Python 3.12 only checks device names in is_reserved().
    return (name.endswith((" ", ".")) or PureWindowsPath(name).is_reserved()
            or any(c in '<>:"|?*' or ord(c) < 32 for c in name))


def output_name_error(path: PurePath) -> str | None:
    if isinstance(path, PureWindowsPath):
        # Extended paths do not collapse "..". A recursive mkdir can
        # reserve a filename before failing on the parent component.
        if ".." in path.parts and path.drive.startswith(("\\\\?\\", "\\\\.\\")):
            return "Windows 扩展路径不能包含 ..，请直接指定完整目录"
        # Python 3.12 can parse a title such as "旅:风景.mp4" as drive-relative.
        drive = path.drive.removeprefix("\\\\?\\")
        if len(drive) == 2 and drive.endswith(":") and not (drive.isascii() and drive[0].isalpha()):
            return f"请使用有效的 Windows 盘符或更换标题中的冒号  {drive!r}"
        # Win32 can trim a component when mkdir creates it, even though
        # resolve() kept the spelling while the directory did not exist.
        for part in path.parts:
            if part in (path.anchor, ".."):
                continue
            if _windows_reserved(part):
                return f"请更换 Windows 路径中的保留名称或非法字符，避免以点、空格结尾  {part!r}"
            if len(part.encode("utf-16-le", "surrogatepass")) > 2 * 255:
                return f"请缩短 Windows 文件或目录名称  {part!r}"
    return None


def blocked_parent(path: Path) -> Path | None:
    """A dangling directory link occupies a name even when exists() is false."""
    for parent in path.parents:
        if parent.is_dir():
            break
        if os.path.lexists(parent):
            return parent
    return None


class StagedFile:
    """Follow our exclusive creation, even if its name is later reused."""

    def __init__(self, fd: int):
        self._written = os.fstat(fd)
        # Keep the inode allocated across unlink/recreate on POSIX. A CRT
        # handle on Windows would prevent renaming the containing folder.
        self._pin = os.dup(fd) if os.name == "posix" else None

    def close(self) -> None:
        if self._pin is not None:
            os.close(self._pin)
            self._pin = None

    def record_write(self, path: Path) -> None:
        """Only the writer may advance size/mtime, never adopt another file."""
        try:
            current = path.lstat()
        except OSError:
            return
        if os.path.samestat(self._written, current):
            self._written = current

    def unchanged(self, path: Path, *, exclusive: bool = False) -> bool:
        try:
            current = path.lstat()
        except OSError:
            return False
        return (os.path.samestat(self._written, current)
                and (not exclusive or current.st_nlink == 1)
                and self._written.st_size == current.st_size
                and self._written.st_mtime_ns == current.st_mtime_ns)


class OutputDirectory:
    """Remember where the requested folder led before long media operations."""

    def __init__(self, requested: Path):
        self.requested = requested
        self.resolved = requested.resolve()
        self._original = self.resolved.stat() if self.resolved.is_dir() else None

    def unchanged(self) -> bool:
        try:
            if self.requested.resolve() != self.resolved:
                return False
            # An initially missing directory is created after source checks.
            # Once present, even a replacement at the same name is a conflict.
            if self._original is None:
                if not self.resolved.is_dir():
                    return not os.path.lexists(self.resolved)
                self._original = self.resolved.stat()
                return True
            return os.path.samestat(self._original, self.resolved.stat())
        except (OSError, RuntimeError):
            return False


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
