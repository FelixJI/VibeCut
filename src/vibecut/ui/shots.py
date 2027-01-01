"""Pending changes refer to a saved version. Applying creates another preview."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from vibecut.core.contracts import CameraView
from vibecut.core.geometry import wrap_yaw
from vibecut.ui.timeline import Changes, locate, point_at, ranges


def _row(*controls):
    layout = QHBoxLayout()
    for control in controls:
        layout.addWidget(control)
    return layout


def _degrees(low, high):
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setDecimals(2)
    spin.setSuffix("°")
    return spin


class Shots(QWidget):
    apply = Signal()
    seek = Signal(int)
    note = Signal(str)
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(306)
        self.plan = None
        self.items = QListWidget()
        self.items.setAccessibleName("已保存的片段，勾选保留")
        self.items.currentItemChanged.connect(self._select)
        self.items.itemChanged.connect(self._mark)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setMaximumHeight(72)
        self.head, self.tail = QSpinBox(), QSpinBox()
        for spin in (self.head, self.tail):
            spin.setSuffix(" 帧")
            spin.valueChanged.connect(self._trim)
        self.head.setPrefix("头 ")
        self.tail.setPrefix("尾 ")
        self.yaw, self.pitch, self.fov = _degrees(-180, 180), _degrees(-90, 90), _degrees(1, 179)
        self.fov.setValue(90)
        form = QFormLayout()
        form.addRow("裁去", _row(self.head, self.tail))
        form.addRow("水平角", self.yaw)
        form.addRow("俯仰角", self.pitch)
        form.addRow("水平视野", self.fov)
        self.frame = QSpinBox()
        self.frame.setMinimum(1)
        self.frame.setSuffix(" 帧")
        form.addRow("段内位置", self.frame)
        self.frame.valueChanged.connect(self._go)
        self.keys = QListWidget()
        self.keys.setMaximumHeight(62)
        self.keys.setAccessibleName("已保存和待应用的手工机位")
        self.keys.itemClicked.connect(self._select_key)
        up, down, restore = QPushButton("上移"), QPushButton("下移"), QPushButton("撤销本次修改")
        up.clicked.connect(lambda: self._move(-1))
        down.clicked.connect(lambda: self._move(1))
        restore.clicked.connect(self.restore)
        fixed, key = QPushButton("固定本段"), QPushButton("设关键帧")
        move, remove = QPushButton("移至当前帧"), QPushButton("撤销选中")
        fixed.setToolTip("用固定机位替换这一段的所有关键帧和跳切")
        move.setToolTip("选中一个关键帧后，调整段内位置，再点击移动")
        move.clicked.connect(self._move_key)
        fixed.clicked.connect(lambda: self._set_camera(True))
        key.clicked.connect(lambda: self._set_camera(False))
        remove.clicked.connect(self._remove)
        remove.setToolTip("选中待应用的机位，移除这一次设置")
        save = QPushButton("保存为新预览")
        save.setObjectName("primary")
        save.clicked.connect(self.apply)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(QLabel("片段顺序   ·   勾选保留"))
        box.addWidget(self.items, 1)
        box.addLayout(_row(up, down, restore))
        box.addWidget(self.detail)
        box.addLayout(form)
        box.addLayout(_row(fixed, key))
        box.addWidget(self.keys)
        box.addLayout(_row(move, remove))
        box.addWidget(save)
        self.load(None, {}, {})

    def load(self, plan, sources, reasons):
        self.plan, self.sources, self.reasons = plan, sources, reasons
        self.restore()

    def restore(self):
        self.changes = Changes()
        self.items.blockSignals(True)
        self.items.clear()
        self.keys.clear()
        self.detail.clear()
        self.bounds = {}
        if self.plan:
            for number, begin, end in ranges(self.plan):
                self.bounds[number] = (begin, end)
                clip = self.plan.clips[number - 1]
                flag = "已锁定" if clip.path.camera.provenance == "user" else "请复核"
                label = f"{number:02d}   {float(clip.duration_rel):.2f} 秒   {flag}"
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, number)
                item.setCheckState(Qt.CheckState.Checked)
                self.items.addItem(item)
        self.items.blockSignals(False)
        self.setEnabled(bool(self.plan))
        self.dirty = False
        if self.plan:
            self.items.setCurrentRow(0)
        self.changed.emit()

    def _mark(self):
        self.dirty = True
        self.changed.emit()

    def _number(self):
        item = self.items.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _move(self, shift):
        index = self.items.currentRow()
        if 0 <= index + shift < self.items.count():
            self.items.blockSignals(True)
            self.items.insertItem(index + shift, self.items.takeItem(index))
            self.items.setCurrentRow(index + shift)
            self.items.blockSignals(False)
            self._mark()

    def _select(self, item):
        if not item:
            return
        n = self._number()
        self._show_shot(n)
        self.seek.emit(self.bounds[n][0])

    def _show_shot(self, n):
        clip = self.plan.clips[n - 1]
        start, stop = self.bounds[n]
        source = Path(self.sources[clip.source_id].path).name
        reason = self.reasons.get(n, "请在原画面核对片段与取景")
        self.detail.setText(f"{source}    {float(clip.cut_in_rel):.2f} – {float(clip.cut_out_rel):.2f} 秒\n{reason}")
        self.detail.setToolTip(self.detail.text())
        head, tail = self.changes.trims.get(n, (0, 0))
        for spin, value in ((self.frame, 1), (self.head, head), (self.tail, tail)):
            spin.blockSignals(True)
            spin.setMaximum(stop - start - (spin is not self.frame))
            spin.setValue(value)
            spin.blockSignals(False)
        self._angles(locate(self.plan, start)[2])
        self._show_keys()

    def _trim(self):
        if n := self._number():
            self.changes.trims[n] = (self.head.value(), self.tail.value())
            self._mark()

    def _go(self, value):
        if n := self._number():
            self.seek.emit(self.bounds[n][0] + value - 1)

    def _angles(self, view):
        self.yaw.setValue(wrap_yaw(view.yaw_deg))
        self.pitch.setValue(view.pitch_deg)
        self.fov.setValue(view.h_fov_deg)

    def display(self, tick):
        if not self.plan:
            return
        n, offset, view = locate(self.plan, tick)
        if n != self._number():
            # Follow the decoded picture across cuts without sending a new
            # seek to the first frame of the selected shot.
            with QSignalBlocker(self.items):
                self.items.setCurrentRow(next(i for i in range(self.items.count())
                                         if self.items.item(i).data(Qt.ItemDataRole.UserRole) == n))
            self._show_shot(n)
        with QSignalBlocker(self.frame):
            self.frame.setValue(offset + 1)
        self._angles(self.changes.views.get(n, self.changes.keys.get(n, {}).get(offset, view)))

    def pick(self, tick, x, y):
        if not self.plan:
            return
        self.display(tick)
        _, _, view = point_at(self.plan, tick, x, y)
        self._angles(view)
        self.note.emit("已取画面方向。选择“固定本段”或“设关键帧”后保存预览。")

    def _set_camera(self, fixed):
        n = self._number()
        view = CameraView(self.yaw.value(), self.pitch.value(), 0, self.fov.value())
        if fixed:
            self.changes.keys.pop(n, None)
            self.changes.moves.pop(n, None)
            self.changes.views[n] = view
        else:
            frame = self.frame.value() - 1
            moves = self.changes.moves.get(n, {})
            if frame in moves or frame in moves.values():
                self.note.emit("请先保存或撤销移动，再修改该帧的角度。")
                return
            self.changes.views.pop(n, None)
            self.changes.keys.setdefault(n, {})[frame] = view
        self._show_keys()
        self._mark()

    def _show_keys(self):
        n = self._number()
        self.keys.clear()
        for offset, view, kind in self.changes.list_keys(self.plan, n):
            label = "整段" if offset is None else f"帧 {offset + 1}"
            item = QListWidgetItem(f"{kind} · {label}   {wrap_yaw(view.yaw_deg):g}°  "
                                   f"{view.pitch_deg:g}°   视野 {view.h_fov_deg:g}°")
            item.setData(Qt.ItemDataRole.UserRole, (offset, view))
            self.keys.addItem(item)

    def _select_key(self, item):
        frame, view = item.data(Qt.ItemDataRole.UserRole)
        if frame is not None:
            if frame.denominator != 1:
                self.note.emit("原版本的帧间关键帧会保留。移动时请选择整帧关键帧。")
                return
            self.frame.setValue(int(frame) + 1)
        self._angles(view)

    def _move_key(self):
        item = self.keys.currentItem()
        if not item:
            self.note.emit("选中一个关键帧，再改动段内位置或拖动播放条，最后点击移至当前帧。")
            return
        frame, _ = item.data(Qt.ItemDataRole.UserRole)
        try:
            self.changes.move_key(self.plan, self._number(), frame, self.frame.value() - 1)
        except ValueError as exc:
            self.note.emit(str(exc))
            return
        self._show_keys()
        self._mark()

    def _remove(self):
        item = self.keys.currentItem()
        if not item:
            return
        n = self._number()
        frame, _ = item.data(Qt.ItemDataRole.UserRole)
        if frame is None:
            self.changes.views.pop(n)
        elif frame in self.changes.keys.get(n, {}):
            del self.changes.keys[n][frame]
        elif frame in self.changes.moves.get(n, {}).values():
            shifts = self.changes.moves[n]
            del shifts[next(old for old, new in shifts.items() if new == frame)]
        else:
            self.note.emit("只能撤销本次尚未保存的设置。已存关键帧可修改角度或移动。")
            return
        self._show_keys()
        self._mark()

    def options(self):
        order = [item.data(Qt.ItemDataRole.UserRole) for item in
                 (self.items.item(i) for i in range(self.items.count()))
                 if item.checkState() == Qt.CheckState.Checked]
        return self.changes.options(self.plan, order)
