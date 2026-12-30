"""Start with python -m vibecut.ui in an environment that has PySide6."""

import sys


def main():
    try:
        from PySide6.QtWidgets import QApplication
        from vibecut.ui.window import Editor
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("PySide6"):
            print("打开桌面编辑器需预装 PySide6 和 Qt 多媒体模块。命令行仍可使用。", file=sys.stderr)
            return 2
        raise
    app = QApplication(sys.argv[:1])
    app.setApplicationName("VibeCut")
    window = Editor()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
