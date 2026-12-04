"""Shared Qt widgets and background process plumbing."""
import json
import logging
import re
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton,
                               QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from .core import StudioError, atomic_write
from .jobs import job_result

PROJECT = Path(__file__).resolve().parent.parent
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class Background(QThread):
    answered = Signal(object, object)

    def __init__(self, fn, parent):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            result = self.fn()
        except Exception as exc:
            logging.exception("백그라운드 작업 실패")
            self.answered.emit(None, exc)
        else:
            self.answered.emit(result, None)


class JobProcess(QObject):
    output = Signal(str)
    event = Signal(dict)
    completed = Signal(object, dict)
    status = Signal(bool)

    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root = root
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(PROJECT))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.drain)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.error)
        self.folder = None
        self.log = None
        self.buffer = b""
        self.pending_stop = False
        self.stop_timer = QTimer(self)
        self.stop_timer.setSingleShot(True)
        self.stop_timer.timeout.connect(self.force_stop)

    def start(self, folder, resume=False):
        if self.folder is not None:
            raise StudioError("다른 작업이 실행 중입니다.")
        folder = Path(folder)
        config = self.root / "울트라리틱스"
        (config / "Ultralytics").mkdir(parents=True, exist_ok=True)
        (folder / "stop").unlink(missing_ok=True)
        (folder / "result.json").unlink(missing_ok=True)
        self.log = (folder / "worker.log").open("ab")
        self.folder = folder
        self.pending_stop = False
        self.buffer = b""
        env = QProcessEnvironment.systemEnvironment()
        for key, value in {"PYTHONIOENCODING": "utf-8", "YOLO_CONFIG_DIR": str(config),
                           "YOLO_AUTOINSTALL": "false", "MPLBACKEND": "Agg",
                           "QS1_WEIGHTS_DIR": str(self.root / "가중치")}.items():
            env.insert(key, value)
        self.process.setProcessEnvironment(env)
        self.process.start(sys.executable, ["-u", "-m", "qs1_studio.worker", str(folder)] +
                           (["--resume"] if resume else []))
        self.status.emit(True)

    def drain(self, final=False):
        chunk = bytes(self.process.readAllStandardOutput())
        if self.log:
            self.log.write(chunk)
            self.log.flush()
        self.buffer += chunk.replace(b"\r", b"\n")
        lines = self.buffer.split(b"\n")
        self.buffer = b"" if final else lines.pop()
        visible = []
        for line in lines:
            line = ANSI.sub("", line.decode("utf-8", errors="replace")).strip()
            if not line:
                continue
            if "@QS1@" in line:
                try:
                    self.event.emit(json.loads(line.split("@QS1@", 1)[1]))
                except (ValueError, TypeError):
                    logging.warning("워커 이벤트 해석 실패 · %s", line)
            else:
                visible.append(line)
        if visible:
            self.output.emit("\n".join(visible))

    def stop(self):
        if self.folder is not None and not self.pending_stop:
            atomic_write(self.folder / "stop", b"stop")
            self.pending_stop = True
            self.output.emit("중지를 요청했습니다. 현재 연산이 끝나길 기다립니다.")
            self.stop_timer.start(30000)

    def force_stop(self):
        if self.folder is not None and self.pending_stop:
            self.process.kill()

    def error(self, code):
        if code == QProcess.FailedToStart:
            self.finish({"state": "failed", "message": f"작업 프로세스를 실행할 수 없습니다. · {self.process.errorString()}"})

    def finished(self, code, status):
        self.drain(final=True)
        try:
            info = job_result(self.folder)
        except (OSError, ValueError) as exc:
            info = {"state": "failed", "message": f"작업 결과 파일을 읽을 수 없습니다. · {exc}"}
        if not info:
            info = {"state": "stopped" if self.pending_stop else "failed",
                    "message": f"작업 프로세스가 종료되었습니다. · 코드 {code}"}
        elif info["state"] == "completed" and (code != 0 or status != QProcess.NormalExit):
            info = {"state": "failed", "message": f"작업이 비정상 종료되었습니다. · 코드 {code}"}
        self.finish(info)

    def finish(self, info):
        self.stop_timer.stop()
        folder, self.folder = self.folder, None
        if self.log:
            self.log.close()
            self.log = None
        if folder is not None:
            self.status.emit(False)
            self.completed.emit(folder, info)


class Gallery(QListWidget):
    dropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        self.dropped.emit([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])
        event.acceptProposedAction()


def buttons(*entries):
    layout = QHBoxLayout()
    for title, callback in entries:
        control = QPushButton(title)
        control.clicked.connect(callback)
        layout.addWidget(control)
    layout.addStretch()
    return layout


def confirm(parent, title, question):
    return QMessageBox.question(parent, title, question, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) == QMessageBox.Yes


def show_image(parent, path, title):
    reader = QImageReader(str(path))
    image = reader.read()
    if image.isNull():
        raise StudioError(f"이미지를 열 수 없습니다. · {reader.errorString()}")
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.resize(min(1100, image.width() + 60), min(780, image.height() + 110))
    layout = QVBoxLayout(dlg)
    layout.addWidget(QLabel(f"{image.width():,} × {image.height():,} 픽셀 · 원본 크기"))
    scroll = QScrollArea()
    label = QLabel()
    label.setPixmap(QPixmap.fromImage(image))
    scroll.setWidget(label)
    layout.addWidget(scroll)
    dlg.exec()


class LossChart(QWidget):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.setMinimumHeight(234)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def load(self, rows):
        self.rows = rows
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#192536"))
        painter.setPen(QColor("#b8c8db"))
        painter.drawText(16, 25, "에폭별 손실 합계")
        if not self.rows:
            painter.drawText(self.rect(), Qt.AlignCenter, "학습 기록을 선택해 주세요.")
            return
        series = []
        for kind, color, name in (("train/", "#52e2cc", "학습"), ("val/", "#ffbb66", "검증")):
            points = []
            for row in self.rows:
                losses = [v for k, v in row.items() if k.startswith(kind) and "loss" in k]
                if losses:
                    points.append((row.get("epoch", len(points) + 1), sum(losses)))
            series.append((color, name, points))
        bounds = [xy for _, _, points in series for xy in points]
        if not bounds:
            painter.drawText(self.rect(), Qt.AlignCenter, "저장된 손실 수치가 없습니다.")
            return
        rect = QRectF(48, 45, max(1, self.width() - 78), max(1, self.height() - 82))
        xmax = max(max(x for x, _ in bounds), 2)
        ymax = max(max(y for _, y in bounds), 0.001)
        for i in range(5):
            y = rect.bottom() - rect.height() * i / 4
            painter.setPen(QColor("#354759"))
            painter.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
            painter.setPen(QColor("#a0afc0"))
            painter.drawText(6, int(y) + 3, f"{ymax * i / 4:.2f}")
        painter.drawText(int(rect.left()), self.height() - 12, "1")
        painter.drawText(int(rect.right()) - 50, self.height() - 12, f"{xmax:g} 에폭")
        for index, (color, name, points) in enumerate(series):
            painter.setPen(QPen(QColor(color), 2))
            painter.drawText(self.width() - 125 + index * 52, 25, name)
            pixels = [(int(rect.left() + rect.width() * (x - 1) / (xmax - 1)),
                       int(rect.bottom() - rect.height() * y / ymax)) for x, y in points]
            for x, y in pixels:
                painter.drawEllipse(x - 2, y - 2, 4, 4)
            for a, b in zip(pixels, pixels[1:]):
                painter.drawLine(*a, *b)
