"""Read image bytes off the GUI thread and deliver the latest requested images."""
import hashlib
import logging
from threading import Event

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtGui import QImage

from .core import StudioError, atomic_write, image_decode, image_load, thumbnail_jpeg, thumbnail_size


def load_thumbnail(catalog, row):
    cache = catalog.thumbnail(row)
    damaged = False
    expected = thumbnail_size(row["width"], row["height"])
    try:
        data = cache.read_bytes()
        picture = QImage.fromData(data, "JPEG") if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9") else QImage()
        if (picture.width(), picture.height()) == expected:
            return picture, ""
        damaged = True
    except FileNotFoundError:
        pass
    except OSError:
        damaged = True
    try:
        data = catalog.original(row).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha"]:
            raise StudioError("등록된 원본과 내용이 다릅니다.")
        frame = image_decode(data)
    except (OSError, StudioError):
        try:
            frame = image_load(catalog.counterpart(row))
            if frame.shape[:2] != (row["height"], row["width"]):
                raise StudioError("등록된 이미지 크기와 다릅니다.")
        except (OSError, StudioError):
            status = "캐시 손상 · 이미지 로드 실패" if damaged else "이미지 로드 실패"
            return QImage(), status
    try:
        data = thumbnail_jpeg(frame)
        picture = QImage.fromData(data, "JPEG")
        if picture.isNull():
            raise StudioError("썸네일 생성 실패")
    except (OSError, ValueError):
        return QImage(), "캐시 손상 · 썸네일 생성 실패" if damaged else "썸네일 생성 실패"
    try:
        atomic_write(cache, data)
    except OSError:
        return picture, "썸네일 캐시 저장 실패"
    return picture, "캐시 손상 복구" if damaged else ""


def load_preview(catalog, row):
    import cv2

    try:
        frame = image_load(catalog.original(row))
    except (OSError, StudioError):
        return QImage(), "이미지 로드 실패"
    height, width = frame.shape[:2]
    scale = min(900 / width, 900 / height, 1)
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888).copy(), ""


class LoadSignals(QObject):
    loaded = Signal(int, int, QImage, str)
    finished = Signal()


class ImageWork(QRunnable):
    def __init__(self, load, catalog, generation, rows):
        super().__init__()
        self.load, self.catalog, self.generation, self.rows = load, catalog, generation, rows
        self.cancel = Event()
        self.signals = LoadSignals()

    def run(self):
        try:
            for row in self.rows:
                if self.cancel.is_set():
                    break
                try:
                    image, message = self.load(self.catalog, row)
                except Exception:
                    logging.exception("이미지 불러오기 실패 · 이미지 ID %s", row["id"])
                    image, message = QImage(), "이미지 로드 실패"
                if not self.cancel.is_set():
                    self.signals.loaded.emit(self.generation, row["id"], image, message)
        finally:
            self.signals.finished.emit()


class ImageLoads(QObject):
    loaded = Signal(int, QImage, str)

    def __init__(self, parent, catalog, load):
        super().__init__(parent)
        self.catalog, self.load = catalog, load
        self.generation = 0
        self.active = None
        self.pending = ()

    def request(self, rows):
        self.generation += 1
        self.pending = tuple(rows)
        if self.active is not None:
            self.active.cancel.set()
        else:
            self.dispatch()

    def dispatch(self):
        if self.pending:
            self.active = work = ImageWork(self.load, self.catalog, self.generation, self.pending)
            self.pending = ()
            work.signals.loaded.connect(self.receive)
            work.signals.finished.connect(self.finish)
            QThreadPool.globalInstance().start(work)

    @Slot(int, int, QImage, str)
    def receive(self, generation, image_id, image, message):
        if generation == self.generation:
            self.loaded.emit(image_id, image, message)

    @Slot()
    def finish(self):
        self.active = None
        self.dispatch()
