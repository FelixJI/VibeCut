"""A project window for making, reviewing and exporting flat cuts."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

from vibecut.core.project import PROJECT_FILENAME, Project, ProjectError
from vibecut.ui.jobs import Runner
from vibecut.ui.library import selection, versions
from vibecut.ui.playback import Preview
from vibecut.ui.shots import Shots
from vibecut.ui.source import SourcePane, caption, primary
from vibecut.ui.timeline import keep_locked


def _scroll(widget):
    area = QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setMinimumWidth(widget.minimumSizeHint().width() + 20)
    return area


class Editor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VibeCut   /   全景剪辑")
        available = self.screen().availableGeometry()
        self.resize(min(1280, available.width() - 32), min(800, available.height() - 65))
        self.project = self.version = self.analysis = self.pending = None
        self.closing = False
        self.runner = Runner(self)
        self.runner.message.connect(self._message)
        self.runner.completed.connect(self._done)
        self.clock = QTimer(self)
        self.clock.timeout.connect(self._elapsed)
        self._layout()
        self._connect()
        self._enable()

    def _layout(self):
        content = QWidget()
        self.setCentralWidget(content)
        box = QVBoxLayout(content)
        box.setContentsMargins(20, 14, 20, 14)
        box.setSpacing(14)
        header = QHBoxLayout()
        title = QLabel("VibeCut")
        title.setObjectName("brand")
        self.project_name = caption("新建工程，或打开一个已有的全景剪辑工程")
        self.new = QPushButton("新建工程")
        self.open = QPushButton("打开工程")
        self.export = primary("导出成片")
        header.addWidget(title)
        header.addSpacing(12)
        header.addWidget(self.project_name, 1)
        for button in (self.new, self.open, self.export):
            header.addWidget(button)
        box.addLayout(header)

        self.input = SourcePane()
        self.preview = Preview()
        self.shots = Shots()
        self.history = QComboBox()
        self.history.setAccessibleName("已保存的版本")
        self.history.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.summary = caption("选择工程和素材，从一次初剪开始。")
        self.summary.setMaximumHeight(58)
        centre = QWidget()
        review = QVBoxLayout(centre)
        review.setContentsMargins(0, 0, 0, 0)
        review.addWidget(QLabel("已保存的版本"))
        review.addWidget(self.history)
        review.addWidget(self.preview, 1)
        review.addWidget(self.summary)
        self.log = QPlainTextEdit()
        self.log.setAccessibleName("本地任务记录")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(250)
        self.log.setMaximumHeight(112)
        self.log.setPlaceholderText("操作记录和失败原因显示在这里")
        review.addWidget(self.log)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(15)
        for column in (_scroll(self.input), centre, _scroll(self.shots)):
            self.split.addWidget(column)
        self.split.setSizes([278, 600, 330])
        self.split.setStretchFactor(1, 1)
        box.addWidget(self.split, 1)

        footer = QHBoxLayout()
        self.info = caption("准备就绪")
        self.info.setMaximumHeight(58)
        self.timer = QLabel()
        self.reload = QPushButton("重新载入")
        self.reload.hide()
        self.stop = QPushButton("取消任务")
        footer.addWidget(self.info, 1)
        footer.addWidget(self.timer)
        footer.addWidget(self.reload)
        footer.addWidget(self.stop)
        box.addLayout(footer)
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #f4f6f7; color: #182c36; }
            QWidget { font: 10pt "Microsoft YaHei UI"; }
            QLabel#brand { font-weight: bold; font-size: 22px; color: #006b60; }
            QLabel#caption { color: #425863; }
            QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QListWidget, QPlainTextEdit {
                background: white; border: 1px solid #c2cdd1; border-radius: 5px; padding: 5px;
                selection-background-color: #176761; selection-color: white;
            }
            QPushButton { min-height: 21px; padding: 5px 10px; }
            QPushButton:hover { border-color: #006b60; color: #006b60; }
            QPushButton#primary { background: #006b60; border: 1px solid #006b60; color: white; }
            QPushButton#primary:hover { background: #004f48; }
            QPushButton:disabled, QPushButton#primary:disabled { color: #657882; background: #e0e6e8; border-color: #d1dce0; }
            QScrollArea { border: none; }
            QListWidget::item { padding: 4px; }
            QListWidget::item:selected { color: #04463f; background: #ccebe6; }
            QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QPushButton:focus { border-color: #007e70; }
        """)

    def _connect(self):
        self.new.clicked.connect(self._new)
        self.open.clicked.connect(self._open)
        self.export.clicked.connect(self._export)
        self.stop.clicked.connect(self.runner.cancel)
        self.reload.clicked.connect(self._reload)
        self.input.standard.clicked.connect(self._add)
        self.input.x6.clicked.connect(self._x6)
        self.input.autocut.clicked.connect(self._cut)
        self.input.other.clicked.connect(self._other)
        self.input.relink.clicked.connect(self._relink)
        self.input.rebuild.clicked.connect(self._rebuild)
        self.input.source.currentIndexChanged.connect(self._source)
        self.history.currentIndexChanged.connect(self._choose)
        self.preview.failure.connect(self._note)
        self.preview.picked.connect(self.shots.pick)
        self.preview.position.connect(self.shots.display)
        self.shots.seek.connect(self.preview.seek)
        self.shots.apply.connect(self._apply)
        self.shots.changed.connect(self._enable)
        self.shots.note.connect(self._note)

    def _enable(self):
        free = not self.runner.busy and self.pending is None
        opened = free and self.project is not None
        selected = opened and self.source is not None
        self.new.setEnabled(free)
        self.open.setEnabled(free)
        self.reload.setEnabled(opened)
        self.input.setEnabled(opened)
        self.history.setEnabled(opened and bool(self.history.count()))
        self.export.setEnabled(opened and self.version is not None and not self.shots.dirty)
        self.shots.setEnabled(opened and self.version is not None)
        self.input.relink.setEnabled(selected)
        self.input.rebuild.setEnabled(selected)
        self.input.autocut.setEnabled(selected)
        reuse = selected and self.analysis is not None and self.analysis.source_id == self.source.source_id
        self.input.other.setEnabled(bool(reuse))
        self.input.other.setToolTip("使用当前版本的分析，无需重新推理" if reuse else
                                    "请选中有分析记录的初剪版本及其对应原片")
        self.stop.setEnabled(not free and not self.closing)
        self.export.setToolTip("先将当前修改保存为新预览" if self.shots.dirty else "确认所选版本后另存成片")

    @property
    def source(self):
        if self.project:
            return self.project.sources.get(self.input.source.currentData())
        return None

    def _note(self, message):
        self.info.setText(message[:180])
        self.info.setToolTip(message)
        self.log.appendPlainText(message)

    def _message(self, text):
        value = text.replace("\r", "").strip()
        if value:
            self.log.appendPlainText(value[-4096:])
            self.info.setText(value.splitlines()[-1][:150])

    def _ask(self, title, text):
        return QMessageBox.question(self, title, text, QMessageBox.StandardButton.Yes
                                    | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No
                                    ) == QMessageBox.StandardButton.Yes

    def _switch(self):
        return not self.shots.dirty or self._ask("尚未保存", "要放弃本次待应用的修改吗？原版本会保留。")

    def _new(self):
        if not self._switch():
            return
        path = QFileDialog.getExistingDirectory(self, "选择新工程目录")
        if path:
            self._start("新建工程", "init", Path(path), "--fps", "30")

    def _open(self):
        if not self._switch():
            return
        path = QFileDialog.getExistingDirectory(self, "选择已有工程目录")
        if path:
            self._load(Path(path))

    def _reload(self):
        key = self.version.key if self.version else None
        if self._load(self.root, prefer=key, source=self.input.source.currentData(), resume=True):
            self._note("已重新载入工程，保留当前操作。请核对后重试。")

    def _load(self, root, *, prefer=None, source=None, resume=False):
        try:
            project = Project.load(root / PROJECT_FILENAME)
        except (OSError, ProjectError) as exc:
            self._note(f"无法打开工程，请检查文件或备份。  {exc}")
            return False
        records = list(versions(project))
        if resume:
            # Keep unsaved controls only if they apply to the same frames.
            previous = self.project
            if (previous.project_id != project.project_id or previous.fps != project.fps
                    or previous.sources != project.sources
                    or (self.version is not None and self.version not in records)):
                self._note("工程、素材或当前版本已改变。请用“打开工程”重新核对后再编辑。")
                return False
        else:
            self.preview.clear()
        self.reload.hide()
        if self.project is None or self.project.project_id != project.project_id:
            self.input.brief.clear()
            self.input.duration.setValue(30)
            self.log.clear()
        self.project = project
        self.project_name.setText(f"{root.name}    ·    修订 {project.revision}    ·    {project.fps} fps")
        self.project_name.setToolTip(str(root))
        picker = self.input.source
        picker.blockSignals(True)
        picker.clear()
        for sid, media in project.sources.items():
            picker.addItem(f"{Path(media.path).name}   ·   {sid[-6:]}", sid)
        picker.setCurrentIndex(max(0, picker.findData(source)))
        picker.blockSignals(False)
        self._source()
        self.history.blockSignals(True)
        self.history.clear()
        self.records = records
        for record in self.records:
            self.history.addItem(record.label, record.key)
        index = next((i for i, record in enumerate(self.records) if record.key == prefer), 0)
        self.history.setCurrentIndex(index)
        self.history.blockSignals(False)
        # A media operation can select a new source while the user is
        # still reviewing an older cut. Do not copy the old brief back.
        if not resume or self.version is None:
            self._show_record(index if self.records else -1, restore_inputs=source not in project.sources)
        self._enable()
        return True

    def _source(self):
        if src := self.source:
            path = Path(src.path)
            self.input.path.setToolTip(f"{src.source_id}\n{path}")
            hint = f"{src.video.fps} fps   ·   {src.color.bit_depth} 位 SDR"
            self.input.path.setText(hint if path.is_file() else "原片缺失，请选择“重连原片”核对副本。")
            if not self.analysis or src.source_id != self.analysis.source_id:
                self.input.ready.setText("生成初剪使用上方所选原片。重剪和导出使用右侧已存版本。")
        else:
            self.input.path.setText("先导入标准 2:1 全景，或使用本机 SDK 拼接 X6。")
        self._enable()

    def _choose(self, index):
        if self._switch():
            self._show_record(index)
        else:
            self.history.blockSignals(True)
            self.history.setCurrentIndex(self.records.index(self.version))
            self.history.blockSignals(False)

    def _show_record(self, index, *, restore_inputs=True):
        self.preview.clear()
        self.version = record = self.records[index] if index >= 0 else None
        self.analysis = selection(self.project, record) if record else None
        if record is None:
            self.shots.load(None, {}, {})
            self.summary.setText("还没有保存的版本，生成初剪后可在这里播放和调整。")
            return
        plan = record.plan
        if restore_inputs:
            self.input.aspect.setCurrentIndex(self.input.aspect.findData(plan.aspect))
            if len({c.source_id for c in plan.clips}) == 1:
                self.input.source.setCurrentIndex(self.input.source.findData(plan.clips[0].source_id))
            if self.analysis:
                self.input.brief.setPlainText(self.analysis.text)
                self.input.duration.setValue(round(self.analysis.seconds))
        reasons = self.analysis.reasons if self.analysis else {}
        self.shots.load(plan, self.project.sources, reasons)
        self.preview.load(record.path, plan)
        frames = int(plan.duration_rel * plan.project_fps)
        self.summary.setText(f"{len(plan.clips)} 段   ·   {frames} 帧   ·   {plan.project_fps} fps     "
                             "暂停后点选画面，调整一个镜头。")
        self.summary.setToolTip(str(record.path or record.status))

    def _start(self, label, command, root, *args, artifact=None, locked=None, origin=None):
        if self.pending is not None or self.runner.busy:
            return
        doc = None if command == "init" else self.project
        self.preview.pause()
        self.pending = (command, root, artifact, locked, origin, self.version)
        self.started = time.monotonic()
        self.phase = label
        self._note(label)
        self._elapsed()
        self.clock.start(200)
        self._enable()
        self.runner.start(doc, command, root, *args)

    def _elapsed(self):
        self.timer.setText(f"{self.phase}   {time.monotonic() - self.started:.1f} 秒")

    def _done(self, code, output):
        self.clock.stop()
        self.timer.clear()
        command, root, artifact, locked, origin, previous = self.pending
        self.pending = None
        if self.closing:
            self.close()
            return
        self._enable()
        if code:
            detail = next((s for s in reversed(output.splitlines()) if s.strip()), "请检查任务记录")
            low = output.lower()
            if "重新打开" in detail:
                message = detail
            elif code == 4 and (self.runner.cancellation_requested or detail.strip() == "interrupted"):
                message = "已取消。请检查已保存的版本，需要时重新执行本次操作。"
            elif "output already exists" in low or "已存在" in output:
                message = "已有同名文件，请换一个新文件名。"
            elif "space left" in low or "disk full" in low or "空间不足" in output:
                message = "磁盘空间不足，请释放空间或选择有足够空间的输出目录后重试。"
            elif code == 3:
                message = "请检查本机 FFmpeg 和 ffprobe 的位置与运行权限。"
            elif command == "add-x6" and "configure local mediasdktest" in low:
                message = "未找到 MediaSDKTest 或它的模型目录。请重新选择本机 SDK，或直接导入已拼接全景。"
            elif command == "add-x6" and "sdk process did not exit successfully" in low:
                message = "SDK 拼接进程异常退出。请检查设备与任务记录后重试，或导入已拼接全景。"
            elif command == "add-x6":
                message = "请检查 MediaSDKTest、模型目录、双轨 X6 原片及可用空间。仍可直接导入已拼接全景。"
            elif command == "add-source" and "source colour contract" in low:
                reason = "原片标为 HDR" if "smpte2084" in low or "arib-std-b67" in low else "原片色彩未标明或不支持"
                message = f"{reason}。请先将原片转换为 BT.709 限幅 SDR，再导入转换后的文件。"
            elif command == "add-source":
                message = "请检查文件可读性和方向，选择 2:1、恒定帧率、BT.709 限幅 SDR 的全景 MP4 或 MOV。"
            elif command == "autocut" and ("'code': 'timeout'" in low or "model request deadline exceeded" in low):
                message = "本地模型请求超时。请检查服务负载与模型状态，再点“生成初剪”。已有分析记录会保留。"
            elif command == "autocut":
                message = "请检查原片和本地视觉模型的服务地址、模型名称与加载状态，再按下方记录重试。"
            else:
                message = "未能确认完成，请查看任务记录后重试。"
            if command != "init":
                try:
                    latest = Project.load(root / PROJECT_FILENAME)
                except (OSError, ProjectError):
                    message += " 请重新打开工程，检查保存位置。"
                else:
                    if (latest.project_id, latest.revision) != (self.project.project_id, self.project.revision):
                        self.reload.show()
                        message += " 工程记录已更新，可重新载入后再试。"
            self._note(message)
            return
        try:
            current = Project.load(root / PROJECT_FILENAME)
            if command != "init" and current.project_id != self.project.project_id:
                raise ProjectError("工程已切换，请重新打开核对")
            preferred = previous.key if previous and command != "init" else None
            source = None if artifact or command == "init" else self.input.source.currentData()
            if artifact:
                result = next((v for v in versions(current) if v.path == artifact), None)
                if not artifact.is_file() or not result:
                    raise ProjectError("找不到与本次输出匹配的成功版本，请重开工程核对")
                preferred = result.key
            if origin:
                source = next((sid for sid, media in current.sources.items()
                               if Path(media.path).resolve() == origin.resolve()), source)
            if not self._load(root, prefer=preferred, source=source):
                return
            if locked:
                try:
                    take = keep_locked(locked.plan, locked.key, result.plan, result.key)
                except ValueError as exc:
                    self._show_saved(locked.key)
                    self._note(str(exc))
                    return
                dest = self._draft()
                self._start("保留手工机位", "assemble", root, dest, "--preview", *take,
                            *self._cpu(), artifact=dest)
                return
            if artifact:
                if command == "autocut":
                    self.input.ready.setText("本次分析已完成。关掉模型后仍可重剪和导出。")
                self._note(f"已保存  {artifact}")
            elif command == "init":
                self._note("工程已创建，可导入全景。")
            else:
                self._note(f"{self.phase}完成，工程修订 {current.revision}")
        except (OSError, ProjectError) as exc:
            self._note(f"请核对工程和输出，无法确认操作结果。  {exc}")

    def _show_saved(self, key):
        index = self.history.findData(key)
        if index >= 0:
            self.history.setCurrentIndex(index)

    @property
    def root(self):
        return self.project.path.parent

    def _draft(self):
        from uuid import uuid4

        return self.root / f"草稿-{uuid4().hex[:10]}.mp4"

    def _cpu(self):
        return ["--cpu"] if self.input.cpu.isChecked() else []

    def _add(self):
        if not self._switch():
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择单目等距柱状 2:1 全景", "", "全景视频 (*.mp4 *.mov)")
        if path:
            self._start("检查原片并生成代理", "add-source", self.root, path, "--projection", "equirect",
                        "--make-proxy", origin=Path(path))

    def _x6(self):
        if not self._switch():
            return
        sdk, _ = QFileDialog.getOpenFileName(self, "选择已安装的影石 MediaSDKTest", "", "MediaSDKTest (*.exe)")
        if not sdk:
            self._note("未选择本地 SDK。仍可导入已拼接好的标准 2:1 全景。")
            return
        src, _ = QFileDialog.getOpenFileName(self, "选择单个双轨 X6 素材", "", "X6 素材 (*.insv)")
        if not src:
            return
        output, _ = QFileDialog.getSaveFileName(self, "指定新的全景母版文件", str(self.root / "全景母版.mp4"),
                                                "全景母版 (*.mp4)")
        if output:
            self._start("检查并拼接 X6", "add-x6", self.root, src, output, "--sdk-demo", sdk, origin=Path(output))

    def _relink(self):
        if not self._switch():
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择同一原片的完整副本", "", "全景视频 (*.mp4 *.mov)")
        if path:
            self._start("核对并重连原片", "relink", self.root, self.source.source_id, path, origin=Path(path))

    def _rebuild(self):
        if self._switch() and self._ask("重建代理", "保留旧文件和人工剪辑。下次分析会重新观察此原片，继续吗？"):
            self._start("重建代理", "rebuild-proxy", self.root, self.source.source_id)

    def _cut(self):
        if not self._switch():
            return
        try:
            options = self.input.options()
        except ValueError as exc:
            self._note(str(exc))
            return
        locked = None
        if self.version:
            clips = self.version.plan.clips
            protected = sum(c.path.camera.provenance == "user" for c in clips)
            if 0 < protected < len(clips) and self._ask(
                    "已有手工机位", f"要保留 {protected} 个手工镜头，只替换未锁定的部分吗？"
                    "选择否将另存一条独立初剪，原版本保持不变。"):
                locked = self.version
        path = self._draft()
        self._start("分析与初剪", "autocut", self.root, self.source.path, path, *options, *self._cpu(),
                    artifact=path, locked=locked)

    def _other(self):
        if not self._switch():
            return
        other = "16:9" if self.version.plan.aspect == "9:16" else "9:16"
        path = self._draft()
        rate = ["--source-fps"] if self.version.plan.project_fps != self.project.fps else []
        self._start("复用分析换画幅", "reframe", self.root, self.version.key, ",".join(self.analysis.view_ids),
                    self.analysis.path, path, "--from-analysis", "--preview", "--aspect", other,
                    *rate, *self._cpu(), artifact=path)

    def _apply(self):
        try:
            options = self.shots.options()
        except ValueError as exc:
            self._note(str(exc))
            return
        path = self._draft()
        self._start("保存重剪预览", "recut", self.root, self.version.key, path,
                    "--preview", *options, *self._cpu(), artifact=path)

    def _export(self):
        if not self.version or self.shots.dirty:
            return
        plan = self.version.plan
        size = "1080 × 1920" if plan.aspect == "9:16" else "1920 × 1080"
        if not self._ask("确认导出", f"请确认已看过当前版本的镜头和机位。\n"
                         f"{size}   ·   {float(plan.duration_rel):.2f} 秒   ·   {plan.project_fps} fps\n"
                         "使用当前保存的机位生成平面视频吗？"):
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存成片到新文件", str(self.root / "成片.mp4"), "视频 (*.mp4)")
        if path:
            dest = Path(path)
            if dest.suffix.lower() != ".mp4":
                self._note("请选择后缀为 .mp4 的新文件。")
                return
            self._start("确认并导出", "recut", self.root, self.version.key, dest, "--accept-derived",
                        *self._cpu(), artifact=dest)

    def closeEvent(self, event):
        if self.closing and not self.runner.busy:
            self.preview.clear()
            event.accept()
            return
        if not self._switch():
            event.ignore()
            return
        if self.runner.busy:
            active = self.pending
            if not self._ask("任务进行中", "取消当前操作并等待进程退出后关闭窗口吗？"):
                event.ignore()
                return
            # The confirmation runs a nested event loop. A job can finish
            # (and even start the next stage) while the question is open.
            if self.runner.busy:
                event.ignore()
                if self.pending is active:
                    self.closing = True
                    self.runner.cancel()
                else:
                    self._note("上一项任务已结束，正在处理下一步。请重新确认关闭。")
                return
        self.preview.clear()
        event.accept()
