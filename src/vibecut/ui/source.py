"""Controls for a registered panorama and its local model settings."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)


def caption(text):
    result = QLabel(text)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setWordWrap(True)
    result.setObjectName("caption")
    return result


def primary(title):
    button = QPushButton(title)
    button.setObjectName("primary")
    return button


class SourcePane(QWidget):
    def __init__(self):
        super().__init__()
        self.source = QComboBox()
        self.source.setAccessibleName("工程内全景")
        self.source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.path = caption("选择已导出的 2:1 全景，或通过本地 SDK 拼接 X6。")
        self.standard = QPushButton("导入 2:1 全景")
        self.x6 = QPushButton("导入 X6")
        self.relink = QPushButton("重连原片")
        self.rebuild = QPushButton("重建代理")
        self.brief = QPlainTextEdit()
        self.brief.setAccessibleName("剪辑重点")
        self.brief.setPlaceholderText("例如，保留湖边的热气球，风景优先")
        self.brief.setMaximumHeight(88)
        self.duration = QSpinBox()
        self.duration.setRange(1, 600)
        self.duration.setValue(30)
        self.duration.setSuffix(" 秒")
        self.aspect = QComboBox()
        self.aspect.addItem("横版   16∶9", "16:9")
        self.aspect.addItem("竖版   9∶16", "9:16")
        self.samples = QSpinBox()
        self.samples.setRange(1, 64)
        self.samples.setValue(12)
        self.samples.setSuffix(" 个采样点")
        self.endpoint = QLineEdit("http://127.0.0.1:1234")
        self.model = QLineEdit()
        self.model.setPlaceholderText("可选，填写本机视觉模型标识")
        self.cpu = QCheckBox("使用 CPU 编码")
        self.autocut = primary("生成初剪")
        self.other = QPushButton("用当前分析生成另一画幅")
        self.ready = caption("本机模型会在试剪时检查，重剪和导出无需推理。")
        self.ready.setMaximumHeight(74)

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(QLabel("工程素材"))
        box.addWidget(self.source)
        box.addWidget(self.path)
        for buttons in ((self.standard, self.x6), (self.relink, self.rebuild)):
            row = QHBoxLayout()
            for button in buttons:
                row.addWidget(button)
            box.addLayout(row)
        box.addSpacing(10)
        box.addWidget(QLabel("剪辑重点"))
        box.addWidget(self.brief)
        form = QFormLayout()
        form.addRow("目标", self.duration)
        form.addRow("画幅", self.aspect)
        form.addRow("采样", self.samples)
        form.addRow("本地服务", self.endpoint)
        form.addRow("视觉模型", self.model)
        box.addLayout(form)
        box.addWidget(self.ready)
        box.addStretch()
        box.addWidget(self.cpu)
        box.addWidget(self.autocut)
        box.addWidget(self.other)

    def options(self):
        focus = self.brief.toPlainText().strip()
        if not focus:
            raise ValueError("请写下这次希望保留的画面")
        args = ["--projection", "equirect", "--focus", focus, "--aspect", self.aspect.currentData(),
                "--target-duration", self.duration.value(), "--samples", self.samples.value(),
                "--endpoint", self.endpoint.text().strip()]
        if model := self.model.text().strip():
            args.extend(("--model", model))
        return args
