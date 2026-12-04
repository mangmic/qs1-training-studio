"""Image catalog, bulk editing and filtered selection."""
from pathlib import Path

from PySide6.QtCore import QItemSelection, QItemSelectionModel, QRectF, QSignalBlocker, QSize, QSizeF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMenu, QPushButton, QScrollArea, QSlider, QSplitter, QStyle, QStyledItemDelegate,
                               QToolButton, QVBoxLayout, QWidget)

from .annotations import label_classes
from .marking import CHALLENGES, MARK_STATUSES, product_quality
from .review_status import COMPLETE, CONFLICT, ERROR, INCOMPLETE, NOT_APPLICABLE, ReviewPolicy, overall_status
from .core import CATEGORIES, MARK_EXPECTATIONS, PRESENCE_STATUSES, StudioError, image_paths
from .capture_metadata import VIEWS, capture_options, identity
from .ui_images import ImageLoads, load_preview, load_thumbnail
from .ui_preview import ImagePreview, SelectedPreview
from .ui_support import Gallery, buttons, confirm

IMAGE_FILTER = "이미지 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)"
ROW, THUMBNAIL, ANNOTATION_STATE, THUMBNAIL_STATE = range(Qt.UserRole, Qt.UserRole + 4)


def status_color(status):
    if status in {"라벨 오류", "분류 충돌"}:
        return "#fb9494"
    if status == "라벨링 완료":
        return "#69f3cf"
    if "필요" in status and status != "검수 필요":
        return "#efbb70"
    return "#bfcde0"


def reveal(path):
    if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
        raise StudioError("폴더 또는 파일을 열 수 없습니다.")


def combo(values):
    widget = QComboBox()
    for title, value in values:
        widget.addItem(title, value)
    return widget


def note(text):
    widget = QLabel(text)
    widget.setWordWrap(True)
    widget.setProperty("muted", True)
    return widget


class ImageGallery(Gallery):
    all_requested = Signal()
    plain_pressed = Signal(object)
    context_requested = Signal(object, object)
    resized = Signal()

    def __init__(self):
        super().__init__()
        self.range_anchor_id = None
        self.range_press = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            event.accept()
            return
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        item = self.itemAt(event.position().toPoint())
        modifiers = event.modifiers()
        if item is not None and modifiers & Qt.ShiftModifier:
            # An icon grid's native range may follow a screen rectangle.
            # Select the contiguous span in the currently displayed order.
            anchor = next((self.item(i) for i in range(self.count())
                           if self.item(i).data(ROW)["id"] == self.range_anchor_id), None)
            anchor = anchor or self.currentItem() or item
            self.range_anchor_id = anchor.data(ROW)["id"]
            first, last = sorted((self.row(anchor), self.row(item)))
            model = self.model()
            selection = QItemSelection(model.index(first, 0), model.index(last, 0))
            flags = QItemSelectionModel.Select if modifiers & Qt.ControlModifier else QItemSelectionModel.ClearAndSelect
            self.selectionModel().setCurrentIndex(self.indexFromItem(item), QItemSelectionModel.NoUpdate)
            self.selectionModel().select(selection, flags)
            self.range_press = True
            event.accept()
            return
        self.range_anchor_id = item.data(ROW)["id"] if item is not None else None
        if not modifiers & (Qt.ControlModifier | Qt.ShiftModifier):
            self.plain_pressed.emit(item)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.RightButton:
            event.accept()
            return
        if self.range_press and event.button() == Qt.LeftButton:
            self.range_press = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        item = self.currentItem() if event.reason() == event.Reason.Keyboard else self.itemAt(event.pos())
        if item is not None:
            self.context_requested.emit(item, event.globalPos())
            event.accept()

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.SelectAll):
            self.all_requested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class ThumbnailDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return self.parent().gridSize()

    def paint(self, painter, option, index):
        painter.save()
        rect = option.rect.adjusted(4, 4, -4, -4)
        selected = bool(option.state & QStyle.State_Selected)
        border = "#69f3cf" if selected else "#33465c"
        painter.setPen(QPen(QColor(border), 2 if selected else 1))
        painter.setBrush(QColor("#182436"))
        painter.drawRoundedRect(rect, 6, 6)
        picture = index.data(THUMBNAIL)
        message = index.data(THUMBNAIL_STATE) or ""
        area = rect.adjusted(8, 8, -8, -45)
        if picture and not picture.isNull():
            fitted = QRectF()
            fitted.setSize(QSizeF(picture.size()).scaled(QSizeF(area.size()), Qt.KeepAspectRatio))
            fitted.moveCenter(QRectF(area).center())
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(fitted, picture)
        else:
            painter.setPen(QColor("#fb9494") if message != "썸네일 불러오는 중" else QColor("#bfcde0"))
            painter.drawText(area, Qt.AlignCenter | Qt.TextWordWrap, message or "이미지 로드 실패")
        painter.setPen(QColor("#edf4fd"))
        title = painter.fontMetrics().elidedText(index.data(Qt.DisplayRole), Qt.ElideMiddle, rect.width()-16)
        painter.drawText(rect.adjusted(8, rect.height()-44, -8, -24), Qt.AlignVCenter, title)
        status = index.data(ANNOTATION_STATE)
        if picture and not picture.isNull() and message:
            status = message
        painter.setPen(QColor(status_color(status or "")))
        status = painter.fontMetrics().elidedText(status or "", Qt.ElideRight, rect.width()-16)
        painter.drawText(rect.adjusted(8, rect.height()-24, -8, -4), Qt.AlignVCenter, status)
        painter.restore()


class DataPages:
    page_size = 36
    gallery_commands = {
        "import_images": ("pick_images",), "import_folder": ("pick_folder",), "import_labels": ("manual_annotation_sync",),
        "label": ("label_selected",), "verify_good": ("confirm_background",), "edit": ("edit_meta",),
        "training": ("send_training_selection",), "good": ("quick_quality", "good"),
        "bad": ("quick_quality", "bad"), "unknown": ("quick_quality", "unknown"),
        "reset": ("reset_selected_annotations",), "recheck": ("recheck_annotation_errors",),
        "restore": ("restore_annotation_backup",), "tags": ("manage_image_tags",), "original": ("preview_selected_original",),
        "delete": ("delete_selection",), "select_all": ("select_filtered",),
        "select_pending": ("select_filtered", True), "clear": ("deselect_gallery",),
    }

    def perform_gallery_command(self, key):
        method, *args = self.gallery_commands[key]
        getattr(self, method)(*args)

    def data_page(self):
        self.on_page("이미지 관리", "", scrollable=False)
        self.page.setContentsMargins(20, 14, 20, 12)
        self.page.setSpacing(8)
        self.bulk_image_ids = None
        self.active_search = ""
        self.build_gallery_toolbar()
        self.build_gallery_filters()
        summary = QHBoxLayout()
        self.annotation_summary = QLabel()
        self.annotation_summary.setTextFormat(Qt.RichText)
        self.annotation_summary.setWordWrap(True)
        summary.addWidget(self.annotation_summary, 1)
        statistics = QPushButton("검수 통계", checkable=True)
        self.annotation_detail = note("")
        self.annotation_detail.hide()
        statistics.toggled.connect(self.annotation_detail.setVisible)
        summary.addWidget(statistics)
        self.page.addLayout(summary)
        self.page.addWidget(self.annotation_detail)
        panel = QSplitter()
        self.gallery = ImageGallery()
        self.gallery.setViewMode(QListWidget.IconMode)
        self.gallery.setResizeMode(QListWidget.Adjust)
        self.gallery.setMovement(QListWidget.Static)
        self.gallery.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.gallery.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.gallery.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.gallery.setItemDelegate(ThumbnailDelegate(self.gallery))
        self.gallery.dropped.connect(lambda paths: self.safe(self.do_import, paths))
        self.gallery.itemDoubleClicked.connect(lambda item: self.safe(self.preview_image, item.data(Qt.UserRole)["id"]))
        self.gallery.itemSelectionChanged.connect(self.selection_changed)
        self.gallery.plain_pressed.connect(self.leave_bulk_selection)
        self.gallery.all_requested.connect(lambda: self.safe(self.select_filtered))
        self.gallery.context_requested.connect(self.show_gallery_context)
        self.resize_thumbnails(190)
        self.thumbnail_items = {}
        self.thumbnail_loads = ImageLoads(self, self.catalog, load_thumbnail)
        self.thumbnail_loads.loaded.connect(self.thumbnail_ready)
        self.preview_loads = ImageLoads(self, self.catalog, load_preview)
        self.preview_loads.loaded.connect(self.preview_ready)
        self.preview_row = None
        panel.addWidget(self.gallery)
        panel.addWidget(self.build_gallery_sidebar())
        panel.setChildrenCollapsible(False)
        panel.setStretchFactor(0, 2)
        panel.setStretchFactor(1, 1)
        panel.setSizes([690, 330])
        self.page.addWidget(panel, 1)
        self.selection_counts = note("")
        self.page.addWidget(self.selection_counts)
        pagination = QHBoxLayout()
        self.back, self.forward = QPushButton("이전 페이지"), QPushButton("다음 페이지")
        self.page_count = QLabel()
        self.gallery_sort = combo([("등록순", "registered"), ("최근 등록순", "recent"),
                                   ("파일 이름 오름차순", "name"), ("파일 이름 내림차순", "name_desc")])
        self.gallery_page_size = combo([(f"{count}장씩", count) for count in (24, 36, 48, 72)])
        self.gallery_page_size.setCurrentIndex(self.gallery_page_size.findData(self.page_size))
        self.gallery_sort.setToolTip("이미지 정렬 순서")
        self.gallery_page_size.setToolTip("페이지당 이미지 수")
        self.thumb_size = QSlider(Qt.Horizontal)
        self.thumb_size.setRange(135, 300)
        self.thumb_size.setValue(190)
        self.thumb_size.setFixedWidth(108)
        self.thumb_size.setAccessibleName("썸네일 크기")
        self.thumb_size.valueChanged.connect(self.resize_thumbnails)
        self.gallery.resized.connect(lambda: self.resize_thumbnails(self.thumb_size.value()))
        self.back.clicked.connect(lambda: self.advance_images(-1))
        self.forward.clicked.connect(lambda: self.advance_images(1))
        for control in (self.back, self.page_count, self.forward, self.gallery_sort, self.gallery_page_size):
            pagination.addWidget(control)
        pagination.addStretch()
        pagination.addWidget(QLabel("썸네일 크기"))
        pagination.addWidget(self.thumb_size)
        self.page.addLayout(pagination)
        self.image_page = 0
        self.gallery_sort.currentIndexChanged.connect(lambda: self.safe(self.refresh_gallery, reset=True))
        self.gallery_page_size.currentIndexChanged.connect(self.change_gallery_page_size)
        self.search.textChanged.connect(self.gallery_search_changed)

    def build_gallery_toolbar(self):
        self.gallery_controls = {}
        self.gallery_toolbar = QHBoxLayout()
        self.import_button = self.gallery_menu("가져오기", (
            ("이미지 가져오기", "import_images"), ("폴더 가져오기", "import_folder"), ("라벨링 결과 가져오기", "import_labels")))
        self.gallery_toolbar.addWidget(self.import_button)
        for title, key in (("라벨링", "label"), ("양품 확인", "verify_good"), ("정보 수정", "edit"), ("학습 목록 추가", "training")):
            control = QPushButton(title)
            control.setObjectName("primary" if key == "label" else key)
            control.clicked.connect(lambda checked=False, key=key: self.safe(self.perform_gallery_command, key))
            self.gallery_controls[key] = control
            self.gallery_toolbar.addWidget(control)
        self.more_button = self.gallery_menu("더보기", (
            ("라벨링 초기화", "reset"), ("라벨 오류 재검사", "recheck"), ("초기화 복원", "restore"),
            ("사용자 분류 관리", "tags"), ("원본 이미지 보기", "original"), ("선택 삭제", "delete"), None,
            ("양품으로 분류", "good"), ("불량으로 분류", "bad"), ("미분류", "unknown"), None,
            ("검색 결과 전체 선택", "select_all"), ("라벨링이 필요한 불량 선택", "select_pending"), ("선택 해제", "clear")))
        self.gallery_toolbar.addWidget(self.more_button)
        self.gallery_toolbar.addStretch()
        self.page.addLayout(self.gallery_toolbar)

    def gallery_menu(self, title, actions):
        button = QPushButton(title)
        menu = QMenu(button, objectName="imageMenu")
        for entry in actions:
            if entry is None:
                menu.addSeparator()
                continue
            caption, key = entry
            action = menu.addAction(caption)
            action.setObjectName(key)
            action.triggered.connect(lambda checked=False, key=key: self.safe(self.perform_gallery_command, key))
            self.gallery_controls[key] = action
        button.setMenu(menu)
        return button

    def build_gallery_filters(self):
        self.search = QLineEdit(placeholderText="파일명, 제품 모델, 검사 방향, 촬영 ID, 제품 ID, 촬영 그룹, 분류 검색")
        self.search.setClearButtonEnabled(True)
        self.search_timer = QTimer(self, interval=200, singleShot=True)
        self.search_timer.timeout.connect(lambda: self.safe(self.refresh_gallery, reset=True))
        self.search.returnPressed.connect(lambda: self.safe(self.refresh_gallery, reset=True))
        self.filter_button = QPushButton("필터", checkable=True, objectName="galleryFilter")
        self.filter_panel = QWidget(objectName="galleryFilterPanel")
        form = QGridLayout(self.filter_panel)
        form.setContentsMargins(10, 6, 10, 6)
        form.setVerticalSpacing(5)
        self.category_filter = combo([("전체", None), *((title, code) for code, title in CATEGORIES.items())])
        self.mark_filter = combo([("전체", None), *((title, code) for code, title in MARK_STATUSES.items()),
                                 ("마킹 라벨링 필요", "pending"), ("마킹 라벨링 완료", "ready")])
        self.direction_filter = combo([("전체", None), *((name, name) for name in VIEWS), ("미지정", "")])
        self.work_filter = combo([("전체", None), ("라벨링 완료", "라벨링 완료"), ("외관 라벨링 필요", "외관"),
                                  ("마킹 라벨링 필요", "마킹"), ("제품 유무 확인 필요", "제품 유무"),
                                  ("검수 필요", "검수 필요"), ("분류 충돌", "분류 충돌"), ("라벨 오류", "라벨 오류")])
        self.product_filter = QComboBox()
        self.gallery_product_names = None
        self.presence_filter = combo([("전체", None), *((title, code) for code, title in PRESENCE_STATUSES.items())])
        self.gallery_filters = {"외관 품질": self.category_filter, "마킹 상태": self.mark_filter,
                                "검사 방향": self.direction_filter, "작업 상태": self.work_filter,
                                "제품 모델": self.product_filter, "제품 유무": self.presence_filter}
        for index, (title, control) in enumerate(self.gallery_filters.items()):
            row, column = divmod(index, 3)
            form.addWidget(QLabel(title), row, column * 2)
            form.addWidget(control, row, column * 2 + 1)
            form.setColumnStretch(column * 2 + 1, 1)
            control.currentIndexChanged.connect(lambda: self.safe(self.refresh_gallery, reset=True))
        reset = QPushButton("필터 초기화")
        reset.clicked.connect(self.reset_gallery_filters)
        form.addWidget(reset, 0, 6, 2, 1, Qt.AlignVCenter)
        self.filter_panel.hide()
        self.filter_button.toggled.connect(self.filter_panel.setVisible)
        row = QHBoxLayout()
        row.addWidget(self.search, 1)
        row.addWidget(self.filter_button)
        self.page.addLayout(row)
        self.page.addWidget(self.filter_panel)
        self.applied_filters = note("")
        self.applied_filters.setTextFormat(Qt.PlainText)
        self.applied_filters.hide()
        self.page.addWidget(self.applied_filters)

    def build_gallery_sidebar(self):
        side = QWidget()
        side.setMinimumWidth(274)
        sidebar = QVBoxLayout(side)
        sidebar.setContentsMargins(10, 0, 0, 0)
        sidebar.setSpacing(6)
        sidebar.addWidget(QLabel("선택 이미지 미리보기"))
        self.selected_preview = SelectedPreview()
        sidebar.addWidget(self.selected_preview, 1)
        self.selection_note = note("")
        self.selection_note.setTextFormat(Qt.PlainText)
        self.selection_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        sidebar.addWidget(self.selection_note)
        form = QFormLayout()
        form.setVerticalSpacing(4)
        self.selection_fields = {}
        self.add_selection_fields(form, ("외관 품질", "검사 방향", "마킹 유무", "제품 유무", "전체 작업 상태"))
        sidebar.addLayout(form)
        self.details_button = QPushButton("상세 이미지 정보", checkable=True)
        sidebar.addWidget(self.details_button)
        details = QScrollArea()
        details.setWidgetResizable(True)
        details.setFixedHeight(150)
        info = QWidget()
        box = QVBoxLayout(info)
        form = QFormLayout()
        self.add_selection_fields(form, ("외관 라벨 수", "외관 검수 상태", "마킹 라벨 수", "마킹 검수 상태",
                                         "제품 유무 검수 상태", "학습 가능 여부", "제품 모델"))
        box.addLayout(form)
        self.selection_details = note("")
        self.selection_details.setTextFormat(Qt.PlainText)
        self.selection_details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.selection_details)
        details.setWidget(info)
        sidebar.addWidget(details)
        details.hide()
        self.details_button.toggled.connect(details.setVisible)
        return side

    def add_selection_fields(self, form, titles):
        for title in titles:
            value = QLabel(wordWrap=True)
            value.setTextFormat(Qt.PlainText)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            form.addRow("레이저 마킹" if title == "마킹 유무" else title, value)
            self.selection_fields[title] = value

    def show_gallery_context(self, item, position):
        # A bulk selection does not carry into a thumbnail's context menu.
        keep_selection = self.bulk_image_ids is None and item.isSelected()
        self.bulk_image_ids = None
        self.gallery.range_anchor_id = item.data(ROW)["id"]
        flags = QItemSelectionModel.NoUpdate if keep_selection else QItemSelectionModel.ClearAndSelect
        with QSignalBlocker(self.gallery):
            self.gallery.setCurrentItem(item, flags)
        self.selection_changed()
        ids = frozenset(self.selected_ids)
        menu = QMenu(self.gallery, objectName="imageMenu")
        menu.addAction(f"현재 페이지 대상 {len(ids):,}장").setEnabled(False)
        menu.addSeparator()
        for title, key in (("라벨링", "label"), ("이미지 정보 수정", "edit"), ("양품으로 분류", "good"),
                           ("불량으로 분류", "bad"), ("미분류", "unknown"), ("학습 목록 추가", "training"),
                           ("원본 이미지 보기", "original"), ("라벨링 초기화", "reset"),
                           ("라벨 오류 재검사", "recheck"), ("이미지 삭제", "delete")):
            action = menu.addAction(title)
            action.setObjectName(key)
            action.setEnabled(key != "original" or len(ids) == 1)
            action.triggered.connect(lambda checked=False, key=key: self.safe(self.run_gallery_context, key, ids))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(position)

    def run_gallery_context(self, key, ids):
        if not ids or self.bulk_image_ids is not None or ids != self.selected_ids:
            raise StudioError("현재 페이지의 이미지 선택이 변경됐습니다. 작업할 이미지를 다시 선택해 주세요.")
        self.perform_gallery_command(key)

    def gallery_search_changed(self):
        self.deselect_gallery()
        self.search_timer.start()

    def reset_gallery_filters(self):
        for control in self.gallery_filters.values():
            with QSignalBlocker(control):
                control.setCurrentIndex(0)
        self.safe(self.refresh_gallery, reset=True)

    def update_gallery_filter_labels(self, rows):
        names = sorted({row["product"] for row in rows if row["product"]}, key=lambda name: (name.casefold(), name))
        if names != self.gallery_product_names:
            product = self.product_filter.currentData()
            self.gallery_product_names = names
            with QSignalBlocker(self.product_filter):
                self.product_filter.clear()
                self.product_filter.addItem("전체", None)
                self.product_filter.addItem("미지정", "")
                for name in names:
                    self.product_filter.addItem(name, name)
                self.product_filter.setCurrentIndex(max(0, self.product_filter.findData(product)))
        active = [f"{title} · {control.currentText()}" for title, control in self.gallery_filters.items()
                  if control.currentData() is not None]
        self.filter_button.setText(f"필터 ({len(active)})" if active else "필터")
        self.applied_filters.setText("   |   ".join(active))
        self.applied_filters.setVisible(bool(active))

    @property
    def selected_ids(self):
        visible = {item.data(ROW)["id"] for item in self.gallery.selectedItems()}
        if self.bulk_image_ids is not None:
            visible.update(self.bulk_image_ids - self.thumbnail_items.keys())
        return visible

    def active_gallery_id(self, selected_ids):
        current = self.gallery.currentItem()
        if current is not None and current.isSelected() and current.data(ROW)["id"] in selected_ids:
            return current.data(ROW)["id"]
        return next((item.data(ROW)["id"] for item in self.gallery.selectedItems()
                     if item.data(ROW)["id"] in selected_ids), min(selected_ids, default=None))

    def change_gallery_page_size(self):
        self.page_size = self.gallery_page_size.currentData()
        self.safe(self.refresh_gallery, reset=True)

    def resize_thumbnails(self, size):
        width = max(1, self.gallery.viewport().width() - 2)
        columns = max(1, round(width / size))
        cell = min(width // columns, size + 30)
        grid = QSize(cell, round(cell * .64) + 40)
        if grid == self.gallery.gridSize():
            return
        self.gallery.setGridSize(grid)
        self.gallery.scheduleDelayedItemsLayout()
        self.gallery.viewport().update()

    def filter_args(self):
        return self.category_filter.currentData(), self.active_search

    def filtered_images(self, offset=0, limit=-1):
        state = self.work_filter.currentData()
        marking = self.mark_filter.currentData()
        sorting = self.gallery_sort.currentData()
        metadata = {"position": self.direction_filter.currentData(), "product": self.product_filter.currentData(),
                    "presence_status": self.presence_filter.currentData()}
        metadata = {field: value for field, value in metadata.items() if value is not None}
        if state or metadata or marking in {"ready", "pending"} or sorting != "registered":
            rows = self.catalog.images(*self.filter_args(),
                                       marking=None if marking in {"ready", "pending"} else marking)
            result = []
            for row in rows:
                if any(row[field] != value for field, value in metadata.items()):
                    continue
                appearance, mark, presence = self.image_reviews[row["id"]]
                if marking == "ready" and mark.state != COMPLETE:
                    continue
                if marking == "pending" and mark.state not in {"incomplete", "conflict", "error"}:
                    continue
                task_review = {"외관": appearance, "마킹": mark, "제품 유무": presence}.get(state)
                if task_review is not None and task_review.state != INCOMPLETE:
                    continue
                if task_review is None and state and overall_status(appearance, mark, presence) != state:
                    continue
                result.append(row)
            if sorting in {"name", "name_desc"}:
                result.sort(key=lambda row: (row["name"].casefold(), row["id"]), reverse=sorting == "name_desc")
            elif sorting == "recent":
                result.reverse()
            return result[offset:] if limit < 0 else result[offset:offset+limit]
        return self.catalog.images(*self.filter_args(), offset, limit, marking=marking)

    def advance_images(self, direction):
        if not (self.forward if direction > 0 else self.back).isEnabled():
            return
        if self.bulk_image_ids is None:
            self.deselect_gallery()
        self.image_page += direction
        self.refresh_gallery()

    def refresh_gallery(self, reset=False, *, prune_selection=False):
        policy = ReviewPolicy(self.catalog)
        all_rows = self.catalog.images()
        self.update_gallery_filter_labels(all_rows)
        self.image_reviews = {row["id"]: policy.assess(row) for row in all_rows}
        selected = self.selected_ids
        current_id = self.active_gallery_id(selected)
        if reset:
            self.search_timer.stop()
            self.active_search = self.search.text().strip()
            self.image_page = 0
            self.bulk_image_ids = None
            selected = set()
        if prune_selection:
            selected.intersection_update(row["id"] for row in self.filtered_images())
        rows = self.filtered_images(self.image_page * self.page_size, self.page_size + 1)
        if not rows and self.image_page:
            self.image_page -= 1
            self.refresh_gallery()
            return
        if self.bulk_image_ids is not None:
            self.bulk_image_ids = selected.intersection(self.image_reviews) or None
        self.gallery.blockSignals(True)
        try:
            self.gallery.clear()
            self.thumbnail_items = {}
            for row in rows[:self.page_size]:
                item = QListWidgetItem(row["name"])
                item.setData(ROW, row)
                item.setData(ANNOTATION_STATE, overall_status(*self.image_reviews[row["id"]]))
                item.setData(THUMBNAIL_STATE, "썸네일 불러오는 중")
                self.gallery.addItem(item)
                self.thumbnail_items[row["id"]] = item
                item.setSelected(row["id"] in selected)
            current = self.thumbnail_items.get(current_id) if current_id in selected else None
            if current is not None:
                self.gallery.setCurrentItem(current, QItemSelectionModel.NoUpdate)
            self.gallery.range_anchor_id = current_id if current is not None else None
        finally:
            self.gallery.blockSignals(False)
        self.back.setEnabled(self.image_page > 0)
        self.forward.setEnabled(len(rows) > self.page_size)
        self.page_count.setText(f"{self.image_page + 1}페이지 · {min(len(rows), self.page_size)}장")
        self.thumbnail_loads.request(rows[:self.page_size])
        self.selection_changed()
        self.refresh_annotation_counts(policy.counts((row, self.image_reviews[row["id"]]) for row in all_rows))

    def refresh_annotation_counts(self, counts=None):
        counts = self.catalog.annotation_totals() if counts is None else counts
        total, complete, errors = (counts[key] for key in ("total", "overall_ready", "overall_invalid"))
        self.annotation_summary.setText(" &nbsp;·&nbsp; ".join(
            f'<span style="color:{color}">{title} {number:,}장</span>' for title, number, color in (
                ("전체 이미지", total, "#edf4fd"), ("작업 완료", complete, "#69f3cf"),
                ("작업 필요", total - complete - errors, "#efbb70"), ("라벨 오류", errors, "#fb9494"))))
        self.annotation_detail.setText(count_text(counts))

    def thumbnail_ready(self, image_id, image, message):
        item = self.thumbnail_items.get(image_id)
        if item is not None:
            item.setData(THUMBNAIL, image)
            item.setData(THUMBNAIL_STATE, message)
            item.setToolTip("\n".join(filter(None, (item.text(), item.data(ANNOTATION_STATE), message))))

    def preview_ready(self, image_id, image, message):
        if self.preview_row and self.preview_row["id"] == image_id:
            self.selected_preview.show_result(image, message, self.preview_row, self.catalog.classes())

    def selection_changed(self):
        selected = self.gallery.selectedItems()
        ids = self.selected_ids
        total = len(ids)
        if self.bulk_image_ids is not None:
            self.bulk_image_ids = ids or None
        count = len(selected)
        mode = "일괄 선택 · " if self.bulk_image_ids is not None else ""
        self.selection_counts.setText(f"{mode}현재 페이지 선택 {count:,}장 · 전체 선택 {total:,}장 · 다른 페이지 선택 {total-count:,}장")
        for key in ("label", "verify_good", "edit", "training", "reset", "delete", "good", "bad", "unknown", "clear"):
            self.gallery_controls[key].setEnabled(total > 0)
        self.gallery_controls["original"].setEnabled(total == 1)
        row = selected[0].data(ROW) if total == 1 and selected else None
        self.preview_row = row
        self.preview_loads.request([row] if row else [])
        self.selected_preview.show_result(QImage(), "이미지 불러오는 중" if row else "이미지를 한 장 선택해 주세요.")
        self.details_button.setEnabled(row is not None)
        if not row:
            self.details_button.setChecked(False)
        for value in self.selection_fields.values():
            value.clear()
        self.selection_details.clear()
        if row:
            labels = ", ".join(label_classes(row, self.catalog.classes()))
            appearance, mark, presence = self.image_reviews[row["id"]]
            self.selection_note.setText(row["name"])
            def readiness(review):
                return "가능" if review.state == COMPLETE else ("대상 아님" if review.state == NOT_APPLICABLE else "보류")
            status = overall_status(appearance, mark, presence)
            values = {"외관 품질": CATEGORIES[row["category"]], "검사 방향": row["position"] or "미지정",
                      "마킹 유무": MARK_STATUSES[row["mark_status"]], "제품 유무": PRESENCE_STATUSES[row["presence_status"]],
                      "전체 작업 상태": status, "외관 라벨 수": str(appearance.count), "마킹 라벨 수": str(mark.count),
                      "외관 검수 상태": appearance.reason or appearance.caption, "마킹 검수 상태": mark.reason or mark.caption,
                      "제품 유무 검수 상태": presence.reason or presence.caption, "제품 모델": row["product"] or "미지정",
                      "학습 가능 여부": f"외관 {readiness(appearance)} · 마킹 {readiness(mark)}"}
            for field, value in values.items():
                self.selection_fields[field].setText(value)
            self.selection_fields["전체 작업 상태"].setStyleSheet(f"color: {status_color(status)};")
            mark_applies = mark.state != NOT_APPLICABLE
            mark_spec = MARK_EXPECTATIONS[row["mark_expectation"]]
            if row["mark_status"] == "absent" and mark.state not in {CONFLICT, ERROR}:
                mark_spec += " · 마킹 누락 불량" if mark_applies else " · 마킹 없음 허용"
            registered_quality = ("검토 필요" if {appearance.state, mark.state} & {CONFLICT, ERROR}
                                  else product_quality(row, marking_applicable=mark_applies))
            self.selection_details.setText(
                f"이미지 ID {row['id']} · {row['width']} × {row['height']} 픽셀\n"
                f"마킹 사양 {mark_spec}\n마킹 문자 {row['mark_text'] or '미등록'}\n"
                f"등록 기준 최종 품질 {registered_quality}\n"
                f"촬영 ID {row['capture_id'] or '미지정'} · 그리퍼 슬롯 {row['gripper_slot'] or '미지정'}\n"
                f"제품 ID {row['product_id'] or '미확인'}\n촬영 그룹 {row['capture_group'] or '미지정'}\n"
                f"라벨에서 확인한 클래스 {labels or '없음'}\n"
                f"등록 결함 분류 {row['defect_category'] or '미지정'}"
                + "\n배치 학습 가능 여부는 학습 방식과 ROI에 따라 달라질 수 있습니다.")
        elif total:
            self.selection_note.setText("선택한 이미지가 현재 페이지에 없습니다." if not count else "한 장을 선택하면 상세 정보를 볼 수 있습니다.")
        else:
            self.selection_note.setText("이미지나 폴더를 끌어다 놓을 수 있습니다.\n두 번 클릭하면 라벨과 원본을 볼 수 있습니다.")

    def select_filtered(self, pending=False):
        if self.active_search != self.search.text().strip():
            self.refresh_gallery(reset=True)
        ids = {row["id"] for row in self.filtered_images()
               if not pending or (row["category"] == "bad" and (not row["label"] or row.get("label_error")))}
        self.set_bulk_gallery_selection(ids)
        if not ids:
            self.statusBar().showMessage("현재 검색 조건과 일치하는 이미지가 없습니다.", 5000)

    def set_bulk_gallery_selection(self, ids):
        ids = set(ids)
        self.bulk_image_ids = ids or None
        self.gallery.blockSignals(True)
        try:
            for image_id, item in self.thumbnail_items.items():
                item.setSelected(image_id in ids)
        finally:
            self.gallery.blockSignals(False)
        self.selection_changed()

    def leave_bulk_selection(self, item):
        if self.bulk_image_ids is None:
            return
        self.bulk_image_ids = None
        if item is None:
            self.deselect_gallery()
            return
        self.gallery.blockSignals(True)
        try:
            self.gallery.setCurrentItem(item, QItemSelectionModel.ClearAndSelect)
        finally:
            self.gallery.blockSignals(False)
        self.selection_changed()

    def deselect_gallery(self):
        self.bulk_image_ids = None
        self.gallery.range_anchor_id = None
        self.gallery.blockSignals(True)
        try:
            self.gallery.selectionModel().clear()
        finally:
            self.gallery.blockSignals(False)
        self.selection_changed()

    def selected_images(self):
        ids = self.selected_ids
        if not ids:
            raise StudioError("이미지를 선택해 주세요.")
        rows = self.catalog.images_by_id(ids)
        if len(rows) != len(ids):
            self.refresh_gallery(prune_selection=True)
            raise StudioError("선택한 이미지가 변경됐습니다. 작업 대상을 다시 선택해 주세요.")
        return rows

    def preview_image(self, image_id):
        rows = self.filtered_images()
        index = next(i for i, row in enumerate(rows) if row["id"] == image_id)
        ImagePreview(self, self.catalog, rows, index).exec()

    def preview_selected_original(self):
        rows = self.selected_images()
        if len(rows) != 1:
            raise StudioError("원본을 볼 이미지 한 장을 선택해 주세요.")
        ImagePreview(self, self.catalog, rows, 0).exec()

    def metadata(self, title, row=None, *, bulk=False):
        original = row or {}
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(650, 390)
        layout = QVBoxLayout(dlg)
        form = QFormLayout()
        layout.addLayout(form)
        controls = {}
        category = combo([(name, code) for code, name in CATEGORIES.items()])
        category.setCurrentIndex(category.findData(original.get("category", "unknown")))
        product = QComboBox()
        product.setEditable(True)
        product.addItems(["", *self.catalog.product_models()])
        product.setCurrentText(original.get("product", "" if bulk else self.catalog.setting("last_product", "")))
        position = combo([*((name, name) for name in VIEWS), ("미지정", "")])
        position.setCurrentIndex(position.findData(original.get("position", "")))

        def add(target, title, key, widget, value):
            widget.setObjectName(key)
            checkbox = None
            if bulk:
                checkbox = QCheckBox("변경")
                checkbox.toggled.connect(widget.setEnabled)
                widget.setEnabled(False)
                line = QHBoxLayout()
                line.addWidget(widget, 1)
                line.addWidget(checkbox)
                target.addRow(title, line)
            else:
                target.addRow(title, widget)
            controls[key] = value, checkbox

        if bulk:
            layout.insertWidget(0, note("변경을 선택한 항목만 적용합니다. 선택한 항목을 비우면 기존 값을 지웁니다."))
        add(form, "외관 품질", "category", category, category.currentData)
        marking = combo([(name, code) for code, name in MARK_STATUSES.items()])
        marking.setCurrentIndex(marking.findData(original.get("mark_status", "unknown")))
        add(form, "레이저 마킹 상태", "mark_status", marking, marking.currentData)
        expectation = combo([(name, code) for code, name in MARK_EXPECTATIONS.items()])
        expectation.setCurrentIndex(expectation.findData(original.get("mark_expectation", "auto")))
        add(form, "마킹 사양", "mark_expectation", expectation, expectation.currentData)
        presence = combo([(name, code) for code, name in PRESENCE_STATUSES.items()])
        presence.setCurrentIndex(presence.findData(original.get("presence_status", "unknown")))
        add(form, "제품 유무", "presence_status", presence, presence.currentData)
        mark_text = QLineEdit(original.get("mark_text", ""))
        add(form, "마킹 문자 (선택)", "mark_text", mark_text, lambda: mark_text.text().strip())
        add(form, "제품 모델", "product", product, lambda: product.currentText().strip())
        add(form, "검사 방향", "position", position, position.currentData)
        layout.addWidget(note("제품 모델을 목록에서 고르거나 새 이름을 입력해 등록할 수 있습니다."))
        advanced_button = QToolButton()
        advanced_button.setText("고급 이미지 정보")
        advanced_button.setCheckable(True)
        advanced_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        advanced_button.setArrowType(Qt.RightArrow)
        layout.addWidget(advanced_button)
        advanced = QWidget()
        fields = QFormLayout(advanced)
        capture = QLineEdit(original.get("capture_id", ""))
        slot = combo([("미지정", None), ("슬롯 1", 1), ("슬롯 2", 2)])
        slot.setCurrentIndex(slot.findData(original.get("gripper_slot")))
        add(fields, "촬영 ID", "capture_id", capture, lambda: capture.text().strip())
        add(fields, "그리퍼 슬롯", "gripper_slot", slot, slot.currentData)
        fields.addRow(buttons(("ROI 레시피에서 매핑", lambda: self.safe(pick_mapping))))

        def pick_mapping():
            model = identity(product.currentText())
            with self.catalog.db() as db:
                options = [item for item in capture_options(db)
                           if not model or identity(item["product"]) == model]
            if not options:
                raise StudioError("해당 제품에 등록된 ROI 레시피의 촬영 ID와 슬롯이 없습니다.")
            choices = {f"{item['product']} · {item['view'] or '방향 미지정'} · {item['capture']} · 슬롯 {item['slot']} · "
                       f"{item['name']} {item['version'] or ''} [{item['recipe']}]": item for item in options}
            label, accepted = QInputDialog.getItem(dlg, "ROI 레시피 촬영 매핑", "촬영 ID와 그리퍼 슬롯", list(choices), 0, False)
            if not accepted:
                return
            item = choices[label]
            if row and (row["width"], row["height"]) != item["size"]:
                raise StudioError("선택한 촬영의 해상도와 이미지 해상도가 다릅니다.")
            if not model:
                product.setCurrentText(item["product"])
                if bulk:
                    controls["product"][1].setChecked(True)
            if item["view"]:
                position.setCurrentIndex(position.findData(item["view"]))
                if bulk:
                    controls["position"][1].setChecked(True)
            capture.setText(item["capture"])
            slot.setCurrentIndex(slot.findData(item["slot"]))
            if bulk:
                for key in ("capture_id", "gripper_slot"):
                    controls[key][1].setChecked(True)

        case_fields = []
        for key, title in CHALLENGES.items():
            check = QCheckBox(title)
            check.setChecked(key in original.get("mark_cases", "").split(","))
            case_fields.append((key, check))
        case_panel = QWidget()
        case_layout = QVBoxLayout(case_panel)
        case_layout.setContentsMargins(0, 0, 0, 0)
        for _, check in case_fields:
            case_layout.addWidget(check)
        add(fields, "마킹 검증 사례", "mark_cases", case_panel,
            lambda: ",".join(key for key, check in case_fields if check.isChecked()))
        for name, key in (("제품 ID", "product_id"), ("촬영 그룹", "capture_group"),
                          ("사용자 분류", "image_tag"), ("수동 결함 분류", "defect_category")):
            field = QLineEdit(original.get(key, ""))
            add(fields, name, key, field, lambda entry=field: entry.text().strip())
        fields.addRow(note("확인된 제품 ID나 촬영 그룹만 입력하세요. 결함 분류는 라벨 클래스에서 확인할 수 있습니다."))
        advanced.hide()
        advanced_button.toggled.connect(advanced.setVisible)
        advanced_button.toggled.connect(lambda opened: advanced_button.setArrowType(Qt.DownArrow if opened else Qt.RightArrow))
        layout.addWidget(advanced)
        layout.addStretch()
        actions = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        actions.accepted.connect(dlg.accept)
        actions.rejected.connect(dlg.reject)
        layout.addWidget(actions)
        if dlg.exec() != QDialog.Accepted:
            return None
        values = {key: get() for key, (get, checkbox) in controls.items() if checkbox is None or checkbox.isChecked()}
        return values if row is None else {key: value for key, value in values.items() if value != row.get(key)}

    def remember_product(self, product):
        if product:
            self.catalog.set("last_product", product)
            self.catalog.set("product_models", sorted({*self.catalog.product_models(), product}))

    def pick_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "이미지 선택", "", IMAGE_FILTER)
        if files:
            self.do_import(files)

    def pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "이미지 폴더 선택")
        if folder:
            self.do_import([folder])

    def do_import(self, paths):
        self.ensure_catalog_idle()
        meta = self.metadata("가져올 이미지의 공통 정보")
        if meta is None:
            return

        def action():
            imported = skipped = 0
            errors = []
            for file in image_paths(paths):
                try:
                    if self.catalog.import_image(file, **meta):
                        imported += 1
                    else:
                        skipped += 1
                except (OSError, ValueError) as exc:
                    errors.append(f"{file.name} · {exc}")
            return imported, skipped, errors

        def done(result):
            imported, skipped, errors = result
            self.remember_product(meta.get("product"))
            self.refresh_gallery(reset=True)
            self.refresh_dashboard()
            self.refresh_training_summary()
            self.show_report("이미지 가져오기 결과",
                             f"등록 {imported}장 · 중복 {skipped}장 · 오류 {len(errors)}건", errors)

        self.start_background("이미지를 가져오는 중", action, done)

    def edit_meta(self):
        self.ensure_catalog_idle()
        rows = self.selected_images()
        meta = self.metadata(f"{len(rows)}장의 이미지 정보", rows[0] if len(rows) == 1 else None, bulk=len(rows)>1)
        if meta is not None:
            self.catalog.patch_images([row["id"] for row in rows], meta)
            self.remember_product(meta.get("product"))
            self.statusBar().showMessage("이미지 정보를 저장했습니다.", 7000)
            self.images_changed()

    def quick_quality(self, category):
        self.ensure_catalog_idle()
        rows = self.selected_images()
        if category == "good" and not confirm(self, "양품 확인", f"선택한 {len(rows)}장에 외관 결함이 없음을 확인할까요?"):
            return
        self.catalog.patch_images([row["id"] for row in rows], {"category": category}, verify_normal=category == "good")
        self.images_changed()

    def images_changed(self):
        self.refresh_gallery(prune_selection=True)
        self.refresh_dashboard()
        self.refresh_training_summary()

    def confirm_background(self):
        self.ensure_catalog_idle()
        rows = self.selected_images()
        if confirm(self, "양품 확인", f"선택한 {len(rows)}장이 양품이며 결함 상자가 없음을 확인할까요?"):
            self.catalog.verify_background([row["id"] for row in rows])
            self.images_changed()

    def annotation_maintenance(self, message, fn, done):
        from .annotator import launch_slot

        self.ensure_catalog_idle()
        if self.annotator_launching or self.annotation_process is not None or self.pending_annotation_session:
            raise StudioError("X-AnyLabeling에서 편집 내용을 저장하고 창을 닫은 뒤, 가져오기가 끝나면 다시 시도해 주세요.")

        def action():
            with launch_slot(self.catalog):
                return fn()

        self.start_background(message, action, done)

    def reset_selected_annotations(self):
        from .annotation_reset import MODES, reset_annotations

        self.ensure_catalog_idle()
        rows = self.selected_images()
        label, ok = QInputDialog.getItem(self, "라벨링 초기화", f"선택한 {len(rows)}장의 초기화 범위",
                                         list(MODES), 0, False)
        if not ok:
            return
        if not confirm(self, "초기화 확인", f"{len(rows)}장 · {label}\n작업 JSON과 라벨 기록을 백업한 뒤 진행할까요?"):
            return
        ids = frozenset(row["id"] for row in rows)
        self.annotation_maintenance("라벨을 백업한 뒤 초기화하는 중",
                                    lambda: reset_annotations(self.catalog, ids, MODES[label]),
                                    lambda report: self.finish_annotation_maintenance(report, "초기화"))

    def restore_annotation_backup(self):
        from datetime import datetime, timedelta, timezone

        from .annotation_reset import available_restores, restore_annotations

        self.ensure_catalog_idle()
        backups = available_restores(self.catalog)
        if not backups:
            raise StudioError("복원할 초기화 백업이 없습니다.")
        korea = timezone(timedelta(hours=9))
        labels = [f"{datetime.fromisoformat(item['created']).astimezone(korea):%Y-%m-%d %H:%M:%S}"
                  f" · {len(item['images'])}장 · {path.name[-10:]}"
                  for path, item in backups]
        label, ok = QInputDialog.getItem(self, "초기화 복원", "복원할 백업", labels, 0, False)
        if not ok:
            return
        path, item = backups[labels.index(label)]
        if not confirm(self, "복원 확인", f"{len(item['images'])}장의 라벨을 백업 시점으로 복원할까요?"):
            return
        self.annotation_maintenance("백업과 현재 라벨을 확인하는 중",
                                    lambda: restore_annotations(self.catalog, path),
                                    lambda report: self.finish_annotation_maintenance(report, "복원"))

    def finish_annotation_maintenance(self, report, action):
        self.annotation_reviews = []
        self.retry_annotation_import = None
        self.images_changed()
        self.show_report(f"라벨링 {action}", f"{report['count']}장 {action} 완료",
                         [f"백업 · {report['backup']}", *report["notes"]])

    def recheck_annotation_errors(self):
        from .annotation_recheck import recheck_annotations

        self.ensure_catalog_idle()
        choices = ["선택 이미지", "오류 및 충돌 이미지 전체"]
        picked, ok = QInputDialog.getItem(self, "라벨 오류 재검사", "재검사 범위", choices,
                                          0 if self.selected_ids else 1, False)
        if not ok:
            return
        ids = frozenset(row["id"] for row in self.selected_images()) if picked == choices[0] else None

        def done(report):
            self.images_changed()
            self.show_report("라벨 오류 재검사", f"{report['count']}장 검사 · 오류 해제 {len(report['resolved'])}건 · "
                             f"해결 필요 {len(report['errors'])}건", report["resolved"] + report["errors"])

        self.annotation_maintenance("저장한 라벨과 원본 연결을 재검사하는 중",
                                    lambda: recheck_annotations(self.catalog, ids), done)

    def delete_selection(self):
        self.ensure_catalog_idle()
        rows = self.selected_images()
        if confirm(self, "이미지 삭제", f"선택한 {len(rows)}장을 현재 자료 목록에서 삭제할까요? 원본과 데이터셋은 보존됩니다."):
            self.catalog.delete_images([row["id"] for row in rows])
            self.images_changed()

    def manage_image_tags(self):
        self.ensure_catalog_idle()
        names = self.catalog.image_tags()
        if not names:
            raise StudioError("이미지 정보의 고급 설정에서 사용자 분류를 입력해 주세요.")
        previous, accepted = QInputDialog.getItem(self, "사용자 분류 관리", "수정할 분류", names, 0, False)
        if accepted:
            current, accepted = QInputDialog.getText(self, "사용자 분류 수정", "새 이름 · 비우면 분류를 해제합니다.", text=previous)
            if accepted:
                self.catalog.rename_image_tag(previous, current)
                self.images_changed()

    def ensure_catalog_idle(self):
        if self.background is not None:
            raise StudioError("진행 중인 자료 작업이 끝난 후 다시 시도해 주세요.")


def count_text(counts):
    if "overall_ready" in counts:
        return (f"전체 {counts['total']:,}장 · 작업 완료 {counts['overall_ready']:,}장 · "
                f"외관 검수 완료 {counts['normal'] + counts['complete']:,}장 · 마킹 검수 완료 {counts['mark_ready']:,}장 · "
                f"마킹 대상 아님 {counts['mark_not_applicable']:,}장 · "
                f"제품 유무 확인 완료 {counts['presence_ready']:,}장 · 확인 필요 {counts['presence_pending']:,}장 · "
                f"분류 충돌 {counts['conflicts']:,}장 · 라벨 오류 {counts['overall_invalid']:,}장")
    return (f"전체 {counts['total']:,}장 · 외관 라벨링 완료 {counts['complete']:,}장 · 양품 확인 {counts['normal']:,}장"
            f" · 외관 라벨링 필요 {counts['pending']:,}장 · 외관 오류 {counts['invalid']:,}장"
            f" · 마킹 확인 완료 {counts['mark_ready']:,}장")
