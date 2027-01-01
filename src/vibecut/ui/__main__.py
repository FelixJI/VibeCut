"""Start with python -m vibecut.ui in an environment that has PySide6."""

import os
import sys


def _software_adapter():
    try:
        from PySide6.QtGui import QRhi, QRhiD3D11InitParams, QRhiDriverInfo

        adapters = QRhi.enumerateAdapters(QRhi.Implementation.D3D11, QRhiD3D11InitParams())
        for index, adapter in enumerate(adapters):
            if adapter.info().deviceType == QRhiDriverInfo.DeviceType.CpuDevice:
                return index
    except (ImportError, AttributeError, TypeError, RuntimeError):
        # Older Qt builds may not expose the D3D11 enumeration API.
        pass
    return None


def _configure_windows_preview(env):
    # QVideoFrame.toImage() can still create a GPU device on the UI thread
    # after software decoding. Keep both stages off a GPU occupied by a VLM.
    overrides = ("QT_D3D_ADAPTER_INDEX", "QT_FFMPEG_DECODING_HW_DEVICE_TYPES", "QT_MEDIA_BACKEND")
    if any(key in env for key in overrides):
        return
    index = _software_adapter()
    if index is not None:
        env["QT_D3D_ADAPTER_INDEX"] = str(index)
        env["QT_FFMPEG_DECODING_HW_DEVICE_TYPES"] = ","  # Qt FFmpeg's empty device list


def create_application():
    from PySide6.QtWidgets import QApplication

    if sys.platform == "win32":
        _configure_windows_preview(os.environ)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("VibeCut")
    return app


def main():
    try:
        from vibecut.ui.window import Editor

        app = create_application()
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("PySide6"):
            print("打开桌面编辑器需预装 PySide6 和 Qt 多媒体模块。命令行仍可使用。", file=sys.stderr)
            return 2
        raise
    window = Editor()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
