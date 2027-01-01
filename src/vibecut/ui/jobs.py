"""Run the same local editor commands without blocking Qt's event loop."""

from __future__ import annotations

import codecs
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal


class Runner(QObject):
    message = Signal(str)
    completed = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._child = None
        self._cancelling = False

    @property
    def busy(self) -> bool:
        return self._child is not None

    @property
    def cancellation_requested(self) -> bool:
        return self._cancelling

    def start(self, project, *args):
        if self.busy:
            raise RuntimeError("已有任务在进行")
        expected = (project.project_id, str(project.revision)) if project else ("-", "0")
        child = QProcess(self)
        child.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        # Use the interpreter and package that own this window, even in a source checkout.
        env.insert("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
        env.insert("PYTHONIOENCODING", "utf-8")
        child.setProcessEnvironment(env)
        self._child = child
        self._cancelling = False
        self._tail = ""
        self._decoder = codecs.getincrementaldecoder("utf8")("replace")
        child.readyReadStandardOutput.connect(lambda: self._read(child))
        child.errorOccurred.connect(lambda err: self._failed(child, err))
        child.finished.connect(lambda code, state: self._finish(child, code, state))
        child.start(sys.executable, ["-P", "-B", "-X", "utf8", "-u", "-m", "vibecut.ui.worker",
                                     *expected, *map(str, args)])

    def cancel(self):
        child = self._child
        if child is None or self._cancelling:
            return
        self._cancelling = True
        self.message.emit("正在取消，等待本次操作退出…")
        child.write(b"!")
        QTimer.singleShot(8000, lambda: self._stop_stalled(child))

    def _stop_stalled(self, child):
        # Only this exact worker is ours. Its media subprocesses are contained
        # in the core's Windows kill-on-close jobs. Never signal a model server.
        if self._child is child and child.state() != QProcess.ProcessState.NotRunning:
            child.kill()

    def _failed(self, child, error):
        if self._child is child and error == QProcess.ProcessError.FailedToStart:
            self._tail = f"无法启动本地命令  {child.errorString()}"
            self._finish(child, 4, QProcess.ExitStatus.NormalExit)

    def _read(self, child, final=False):
        if self._child is not child:
            return
        raw = bytes(child.readAllStandardOutput())
        text = self._decoder.decode(raw, final=final)
        if text:
            self._tail = (self._tail + text)[-16384:]
            self.message.emit(text)

    def _finish(self, child, code, state):
        if self._child is not child:
            return
        self._read(child, final=True)
        if state != QProcess.ExitStatus.NormalExit:
            code = 4
            self._tail += "\n工作进程意外退出，请核对工程和输出目录。"
        self._child = None
        child.deleteLater()
        self.completed.emit(code, self._tail)
