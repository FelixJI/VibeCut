"""Compare media and output locations before creating any directories."""

import ntpath
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePath, PureWindowsPath


def _read_only_fd(path, _flags, *, entry=False, share_writes=False):
    # A normal open on Windows permits an in-place writer. Even a copy
    # and restore with ordinary file utilities can restore all timestamps.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    # Pin a directory junction or symlink itself with BACKUP_SEMANTICS
    # and OPEN_REPARSE_POINT. Ordinary media reads follow the link.
    attributes = 0x02000000 | 0x00200000 if entry else 0x80
    # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING. A parent directory
    # must still allow unrelated entries to be created or moved.
    share = 3 if share_writes else 1
    handle = create(os.fsdecode(path), 0x80000000, share, None, 3, attributes, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # Ownership transfers to the descriptor, then to open().
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise


def hold_path_links(path: Path, guards: ExitStack) -> Path:
    """Follow even dangling links and keep Windows links from being swapped."""
    if os.name != "nt":
        return path.resolve()
    current = path.absolute()
    seen = set()
    while True:
        for part in (*reversed(current.parents), current):
            if part.is_junction() or part.is_symlink():
                name = location_key(part)
                if name in seen:
                    raise OSError(f"素材路径有循环链接，请检查  {path}")
                seen.add(name)
                fd = _read_only_fd(part, 0, entry=True)
                guards.callback(os.close, fd)
                target = part.readlink()
                if not target.is_absolute():
                    # Resolve relative links against their own parent before
                    # comparing names or looking for the next Windows link.
                    target = Path(ntpath.normpath(part.parent / target))
                current = target / current.relative_to(part)
                break
        else:
            return current


def watch_directory_names(directory: Path, guards: ExitStack):
    """Return a non-blocking check for entries changed during a save."""
    if os.name != "nt":
        def snapshot():
            info = directory.stat()
            return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns

        before = snapshot()
        return lambda: snapshot() != before

    import ctypes
    from ctypes import wintypes

    # Missing files cannot be opened. Pin the nearest existing directory
    # and listen for new names there, without watching unrelated subtrees.
    real = directory.resolve(strict=True)
    fd = _read_only_fd(real, 0, entry=True, share_writes=True)
    guards.callback(os.close, fd)
    hold_path_links(directory, guards)
    if not os.path.samestat(os.fstat(fd), directory.stat()):
        raise OSError(f"离线素材目录已变化，请核对后重试  {directory}")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    start = kernel.FindFirstChangeNotificationW
    start.argtypes = (wintypes.LPCWSTR, wintypes.BOOL, wintypes.DWORD)
    start.restype = wintypes.HANDLE
    handle = start(str(real), False, 0x01 | 0x02)  # file and directory names
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    event = wintypes.HANDLE(handle)
    guards.callback(kernel.FindCloseChangeNotification, event)
    # Zero timeout. Only WAIT_TIMEOUT means no change was reported.
    return lambda: kernel.WaitForSingleObject(event, 0) != 0x102


def guarded_read(path):
    """Keep a validated file open without allowing Windows writers."""
    opener = _read_only_fd if os.name == "nt" else None
    return open(path, "rb", buffering=0, opener=opener)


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


def _windows_change_ns(fd: int) -> int:
    # A copy can restore LastWriteTime. st_ctime on Windows is creation
    # time, so read the separate metadata change time from FileBasicInfo.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class FileBasicInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_int64) for name in
                    ("CreationTime", "LastAccessTime", "LastWriteTime", "ChangeTime")]
        _fields_.append(("FileAttributes", wintypes.DWORD))

    query = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    query.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    query.restype = wintypes.BOOL
    basic = FileBasicInfo()
    if not query(msvcrt.get_osfhandle(fd), 0, ctypes.byref(basic), ctypes.sizeof(basic)):
        raise ctypes.WinError(ctypes.get_last_error())
    if basic.ChangeTime <= 0:
        raise OSError("output metadata change time unavailable")
    return (basic.ChangeTime - 116_444_736_000_000_000) * 100


@dataclass(frozen=True)
class OutputSnapshot:
    info: os.stat_result
    changed_ns: int

    @classmethod
    def capture(cls, path: os.PathLike[str]) -> "OutputSnapshot":
        if os.name != "nt":
            info = os.lstat(path)
            return cls(info, info.st_ctime_ns)
        # Pin this entry and deny writes while observing both timestamps.
        fd = _read_only_fd(path, 0, entry=True)
        try:
            return cls(os.fstat(fd), _windows_change_ns(fd))
        finally:
            os.close(fd)


class StagedFile:
    """Follow our exclusive creation, even if its name is later reused."""

    def __init__(self, fd: int):
        self._written = os.fstat(fd)
        self._encoder_change: int | None = None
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
            self._encoder_change = None

    def record_encoder_write(self, observed: OutputSnapshot | None, written: int | None) -> bool:
        """Use only the process-exit observation, never a later lookup by name."""
        if (observed is None or written is None or observed.info.st_size != written
                or observed.info.st_nlink != 1 or not os.path.samestat(self._written, observed.info)):
            return False
        self._written = observed.info
        self._encoder_change = observed.changed_ns
        return True

    def copy_private_output(self, source, size: int, check) -> None:
        """Copy into our still-open POSIX reservation without reopening by name."""
        if self._pin is None or self._written.st_size or size <= 0:
            raise OSError("expected an empty pinned output")
        empty = self._written
        try:
            self._copy_blocks(source, size, check)
            # The fstat after a write can already include another writer's
            # in-place edit, including an edit to an earlier block. Keep the
            # last stamp fixed and compare the entire private result to it.
            source.seek(0)
            offset = 0
            while offset < size:
                check()
                expected = source.read(min(4 << 20, size - offset))
                if not expected or os.pread(self._pin, len(expected), offset) != expected:
                    raise FileExistsError("视频临时文件已变动，请检查输出目录后重试")
                offset += len(expected)
            check()
        except BaseException:
            # A cancelled or incomplete copy cannot authorize cleanup of
            # anything written since the empty reservation.
            self._written = empty
            raise

    def _copy_blocks(self, source, size: int, check) -> None:
        source.seek(0)
        copied = 0
        while copied < size:
            check()
            block = source.read(min(4 << 20, size - copied))
            if not block:
                raise OSError("incomplete private encoder output")
            view = memoryview(block)
            while view:
                # Reading a block or a previous short write can take time.
                check()
                n = os.write(self._pin, view)
                if not n:
                    raise OSError("short output write")
                copied += n
                current = os.fstat(self._pin)
                if current.st_size != copied or current.st_nlink != 1:
                    raise OSError("output changed while copying encoder results")
                self._written = current
                view = view[n:]

    def unchanged(self, path: Path, *, exclusive: bool = False) -> bool:
        try:
            if exclusive and self._encoder_change is not None:
                snapshot = OutputSnapshot.capture(path)
                if snapshot.changed_ns != self._encoder_change:
                    return False
                current = snapshot.info
            else:
                current = path.lstat()
        except OSError:
            return False
        return (os.path.samestat(self._written, current)
                and (not exclusive or current.st_nlink == 1)
                # POSIX permits writes through other handles. A writer can
                # restore mtime but cannot set ctime back with utime.
                and (not exclusive or os.name != "posix"
                     or self._written.st_ctime_ns == current.st_ctime_ns)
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
