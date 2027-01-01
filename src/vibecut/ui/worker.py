"""One CLI job per desktop child process. Never import Qt here."""

from __future__ import annotations

import _thread
import os
import sys
import threading
from pathlib import Path

from vibecut import cli
from vibecut.core.project import PROJECT_FILENAME, Project, ProjectError


def _listen(fd: int) -> None:
    # A byte from our parent delivers the same cooperative signal as Ctrl+C.
    # Do not hold a buffered stdin lock across interpreter shutdown.
    try:
        if os.read(fd, 1) == b"!":
            _thread.interrupt_main()
    except OSError:
        return


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        return cli.EXIT_USAGE
    expected, revision, command, target, *options = argv
    reader = None
    try:
        threading.Thread(target=_listen, args=(sys.stdin.fileno(),), daemon=True).start()
        if command == "init":
            if (expected, revision) != ("-", "0"):
                raise ProjectError("请为新工程选择空目录")
        else:
            root = Path(target)
            doc = Project.load(root / PROJECT_FILENAME if root.is_dir() else root)
            if (doc.project_id, str(doc.revision)) != (expected, revision):
                raise ProjectError("此工程已更新，请重新打开后再操作")
        if command == "reframe":
            from functools import partial
            from vibecut.ui.library import read_for_reframe

            if len(options) < 4:
                return cli.EXIT_USAGE
            key, views, *options = options
            reader = partial(read_for_reframe, key, tuple(views.split(",")))
            command = "render-sequence"
        # Bind the actual command read as well as the early window check.
        pair = None if command == "init" else (expected, revision)
        return cli.main([command, target, *options], expected_project=pair, analysis_reader=reader)
    except (OSError, ProjectError) as exc:
        print(str(exc), file=sys.stderr)
        return cli.EXIT_CONFLICT
    except KeyboardInterrupt:
        print("操作已取消，请核对已保存的版本。", file=sys.stderr)
        return cli.EXIT_RENDER


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
