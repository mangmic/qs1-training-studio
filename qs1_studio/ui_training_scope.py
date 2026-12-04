"""Paged training image selection using catalog identities and cached thumbnails."""
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QVBoxLayout, QWidget)

from .review_status import ReviewPolicy, appearance_review, marking_review
from .classes import key
from .core import CATEGORIES
from .datasets import parse_yolo
from .marking import MARK_STATUSES
from .training_scope import SCOPES
from .ui_images import ImageLoads, load_thumbnail
from .ui_support import buttons


class TrainingImages(QDialog):
    page_size = 36

    def __init__(self, parent, catalog, selected=(), *, filtered=False, task="appearance"):
        super().__init__(parent)
        self.setWindowTitle("학습 이미지 선택")
        self.resize(1000, 710)
        self.rows = catalog.images()
        policy = ReviewPolicy(catalog)
        if task == "marking":
            self.reviews = {row["id"]: "마킹 " + marking_review(row, applicable=policy.marking_applicable(row)).caption
                            for row in self.rows}
        else:
            self.reviews = {row["id"]: "외관 " + appearance_review(row, policy.records).caption for row in self.rows}
        self.selected = set(selected) & {row["id"] for row in self.rows}
        names = catalog.classes()
        self.classes = {}
        for row in self.rows:
            try:
                self.classes[row["id"]] = sorted({names[box[0]] for box in parse_yolo(row["label"] or "", len(names))})
            except ValueError:
                self.classes[row["id"]] = []
        self.index = 0
        self.items = {}
        self.loads = ImageLoads(self, catalog, load_thumbnail)
        self.loads.loaded.connect(self.thumbnail)
        layout = QVBoxLayout(self)
        self.search = QLineEdit(placeholderText="파일명, 방향, 촬영 ID, 제품 모델, 제품 ID, 촬영 그룹, 라벨 상태")
        layout.addWidget(self.search)
        line = QHBoxLayout()
        self.quality, self.mark, self.defect = QComboBox(), QComboBox(), QComboBox()
        for widget, label, values in ((self.quality, "외관 품질 전체", CATEGORIES),
                                      (self.mark, "마킹 상태 전체", MARK_STATUSES),
                                      (self.defect, "결함 클래스 전체", {name: name for name in names})):
            widget.addItem(label, None)
            for code, text in values.items():
                widget.addItem(text, code)
            widget.currentIndexChanged.connect(self.filter)
            line.addWidget(widget)
        layout.addLayout(line)
        self.only_selected = False
        self.listing = QListWidget()
        self.listing.setIconSize(QSize(110, 75))
        self.listing.itemChanged.connect(self.toggle)
        layout.addWidget(self.listing, 1)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        layout.addLayout(buttons(("이전 페이지", lambda: self.page(-1)), ("다음 페이지", lambda: self.page(1)),
                                 ("검색 결과 전체 선택", self.select_filtered), ("선택 해제", self.clear),
                                 ("선택 목록 전환", self.show_selected)))
        actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        actions.button(QDialogButtonBox.Ok).setText("선택 적용")
        actions.button(QDialogButtonBox.Cancel).setText("취소")
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        if filtered:
            layout.addLayout(buttons(("현재 조건의 이미지 전체 적용", self.accept_filtered)))
        layout.addWidget(actions)
        self.search_timer = QTimer(self, singleShot=True, interval=180)
        self.search_timer.timeout.connect(self.filter)
        self.search.textChanged.connect(lambda: self.search_timer.start())
        self.filter()

    def filter(self):
        query = key(self.search.text()).split()
        quality, mark, defect = (widget.currentData() for widget in (self.quality, self.mark, self.defect))
        self.filtered = []
        for row in self.rows:
            names = self.classes[row["id"]]
            text = key(" ".join([self.description(row), *names]))
            if ((quality is None or row["category"] == quality) and (mark is None or row["mark_status"] == mark)
                    and (defect is None or defect in names) and all(term in text for term in query)):
                self.filtered.append(row)
        self.index = 0
        self.render()

    def description(self, row):
        return (f"{row['name']} · {self.reviews[row['id']]} · {CATEGORIES[row['category']]} · "
                f"{MARK_STATUSES[row['mark_status']]}\n"
                + " · ".join(row[field] or "미지정" for field in ("position", "capture_id", "product", "product_id", "capture_group")))

    def render(self):
        visible = ([row for row in self.rows if row["id"] in self.selected] if self.only_selected else self.filtered)
        self.index = min(self.index, max(0, (len(visible)-1)//self.page_size))
        page = visible[self.index*self.page_size:(self.index+1)*self.page_size]
        self.listing.blockSignals(True)
        self.listing.clear()
        self.items.clear()
        for row in page:
            image_id = row["id"]
            item = QListWidgetItem(self.description(row) + "\n결함 · " + (", ".join(self.classes[image_id]) or "—"))
            item.setSizeHint(QSize(20, 77))
            item.setData(Qt.UserRole, image_id)
            item.setCheckState(Qt.Checked if image_id in self.selected else Qt.Unchecked)
            self.listing.addItem(item)
            self.items[image_id] = item
        self.listing.blockSignals(False)
        self.loads.request(page)
        self.update_count()

    def thumbnail(self, image_id, image, message):
        if image_id in self.items and not image.isNull():
            from PySide6.QtGui import QIcon
            self.items[image_id].setIcon(QIcon(QPixmap.fromImage(image)))

    def update_count(self):
        self.summary.setText(f"선택 {len(self.selected)}장 · 검색 {len(self.filtered)}장 · "
                             f"{self.index+1}페이지" + (" · 선택 목록" if self.only_selected else ""))

    def toggle(self, item):
        value = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked:
            self.selected.add(value)
        else:
            self.selected.discard(value)
        self.update_count()

    def page(self, offset):
        self.index = max(0, self.index+offset)
        self.render()

    def select_filtered(self):
        if self.search_timer.isActive():
            self.search_timer.stop()
            self.filter()
        self.selected.update(row["id"] for row in self.filtered)
        self.render()

    def clear(self):
        self.selected.clear()
        self.render()

    def show_selected(self):
        self.only_selected = not self.only_selected
        self.index = 0
        self.render()

    def accept_filtered(self):
        self.filter()
        self.selected = {row["id"] for row in self.filtered}
        self.accept()

    def done(self, result):
        self.loads.request([])
        super().done(result)


class ScopeControl(QWidget):
    changed = Signal()

    def __init__(self, parent, catalog, *, task="appearance"):
        super().__init__(parent)
        self.catalog = catalog
        self.task = task
        self.ids = {"manual": set(), "filtered": set()}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.mode = QComboBox()
        for name, code in SCOPES:
            self.mode.addItem(name, code)
        self.mode.setCurrentIndex(1)
        layout.addWidget(self.mode, 1)
        self.count = QLabel()
        layout.addWidget(self.count)
        layout.addLayout(buttons(("이미지 선택", lambda: self.pick())))
        self.mode.currentIndexChanged.connect(self.selection_changed)
        self.refresh()

    def selection_changed(self):
        self.refresh()
        self.changed.emit()

    def refresh(self):
        code = self.mode.currentData()
        self.count.setText(f"{len(self.ids[code])}장" if code in self.ids else "")

    def pick(self, incoming=None):
        code = self.mode.currentData()
        if code not in self.ids or incoming is not None:
            code = "manual"
        initial = set(self.ids[code])
        if incoming is not None:
            initial.update(incoming)
        dialog = TrainingImages(self, self.catalog, initial, filtered=code == "filtered", task=self.task)
        if dialog.exec():
            self.ids[code] = dialog.selected
            index = self.mode.findData(code)
            if index == self.mode.currentIndex():
                self.selection_changed()
            else:
                self.mode.setCurrentIndex(index)

    def options(self):
        code = self.mode.currentData()
        return {"scope": code, "image_ids": frozenset(self.ids[code]) if code in self.ids else None}


def preview_dataset(parent, header, details, *, apply=False, action="이 범위로 데이터셋 생성"):
    dialog = QDialog(parent)
    dialog.setWindowTitle("학습 데이터 미리보기")
    dialog.resize(850, 640)
    layout = QVBoxLayout(dialog)
    summary = QPlainTextEdit(header + "\n\n" + "\n".join(details))
    summary.setReadOnly(True)
    layout.addWidget(summary)
    actions = QDialogButtonBox(QDialogButtonBox.Cancel | (QDialogButtonBox.Ok if apply else QDialogButtonBox.NoButton))
    actions.button(QDialogButtonBox.Cancel).setText("닫기")
    if apply:
        actions.button(QDialogButtonBox.Ok).setText(action)
    actions.accepted.connect(dialog.accept)
    actions.rejected.connect(dialog.reject)
    layout.addWidget(actions)
    return bool(dialog.exec())
