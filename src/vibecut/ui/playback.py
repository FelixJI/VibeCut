"""Local video preview. Pick points only on a decoded frame, never on letterbox bars."""

from __future__ import annotations

from fractions import Fraction

from PySide6.QtCore import QRect, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget


class Picture(QWidget):
    picked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(240, 170)
        self.setToolTip("暂停后点画面中的主体，调整镜头方向")
        self.image = QImage()

    def image_rect(self):
        rect = QRect(self.image.rect())
        rect.setSize(rect.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio))
        rect.moveCenter(self.rect().center())
        return rect

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#10161c"))
        if self.image.isNull():
            painter.setPen(QColor("#b8c6cb"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "草稿预览")
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self.image_rect(), self.image)
        painter.end()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.image.isNull():
            return
        target = self.image_rect()
        x = (event.position().x() - target.x()) / target.width()
        y = (event.position().y() - target.y()) / target.height()
        if 0 <= x < 1 and 0 <= y < 1:
            self.picked.emit(x, y)


class Preview(QWidget):
    failure = Signal(str)
    position = Signal(int)
    picked = Signal(int, float, float)

    def __init__(self):
        super().__init__()
        self.player = None
        self.picture = Picture()
        self.picture.picked.connect(self._pick)
        self.frame = None
        self.play = QPushButton("播放")
        self.play.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("定位到成片帧")
        self.slider.sliderPressed.connect(self.pause)
        self.slider.sliderReleased.connect(lambda: self.seek(self.slider.value()))
        self.slider.actionTriggered.connect(self._step)
        self.counter = QLabel("尚无预览")
        controls = QHBoxLayout()
        controls.addWidget(self.play)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.counter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.picture, 1)
        layout.addLayout(controls)
        self.clear()

    def clear(self):
        old, self.player = self.player, None
        if old is not None:
            old.stop()
            old.setSource(QUrl())
            old.deleteLater()
        self.frame = None
        self.picture.image = QImage()
        self.picture.update()
        self.play.setText("播放")
        self.slider.setRange(0, 0)
        self.counter.setText("尚无预览")
        self.setEnabled(False)

    def load(self, path, plan):
        self.clear()
        if path is None or not path.is_file():
            self.failure.emit("预览文件已移动，可从已保存的版本重新生成。")
            return
        self.fps = plan.project_fps
        self.count = int(plan.duration_rel * self.fps)
        self.slider.setRange(0, self.count - 1)
        self.player = player = QMediaPlayer(self)
        audio = QAudioOutput(player)
        player.setAudioOutput(audio)
        sink = QVideoSink(player)
        player.setVideoSink(sink)
        sink.videoFrameChanged.connect(lambda frame: self._display(player, frame))
        player.playbackStateChanged.connect(lambda state: self._state(player, state))
        player.errorOccurred.connect(lambda _, error: self._error(player, error))
        self.setEnabled(True)
        player.setSource(QUrl.fromLocalFile(str(path.absolute())))
        player.pause()

    def _display(self, player, frame):
        if player is not self.player or not frame.isValid():
            return
        image = frame.toImage()
        if image.isNull():
            return
        self.picture.image = image
        self.picture.update()
        if frame.startTime() < 0:
            self.frame = None
            self.counter.setText("帧时间未知")
            return
        tick = round(Fraction(frame.startTime(), 1_000_000) * self.fps)
        self.frame = min(self.count - 1, max(0, tick))
        if not self.slider.isSliderDown():
            self.slider.setValue(self.frame)
        self.counter.setText(f"{float(self.frame / self.fps):.2f} 秒   {self.frame + 1} / {self.count}")
        self.position.emit(self.frame)

    def _state(self, player, state):
        if player is self.player:
            self.play.setText("暂停" if state == QMediaPlayer.PlaybackState.PlayingState else "播放")

    def _error(self, player, error):
        if player is self.player:
            self.failure.emit(f"无法播放已保存的视频，请重新生成预览。  {error}")

    def _pick(self, x, y):
        if self.player and self.frame is not None:
            self.player.pause()
            self.picked.emit(self.frame, x, y)

    def _step(self, action):
        if not self.slider.isSliderDown():
            self.seek(self.slider.sliderPosition())

    def pause(self):
        if self.player:
            self.player.pause()

    def toggle(self):
        if self.player:
            if self.player.isPlaying():
                self.pause()
            else:
                self.player.play()

    def seek(self, tick):
        if self.player:
            self.pause()
            # QMediaPlayer seeks in milliseconds. At a presentation
            # boundary it can return the preceding frame, including the
            # previous shot. Aim inside the requested frame instead.
            self.player.setPosition(round(1000 * (tick + Fraction(1, 2)) / self.fps))
