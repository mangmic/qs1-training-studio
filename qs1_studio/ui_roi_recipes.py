"""Korean recipe editor and batch preview for metadata based inspection regions."""
from copy import deepcopy
from pathlib import Path
import sys
from uuid import uuid4

import psutil
from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
                               QInputDialog, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton,
                               QSpinBox, QVBoxLayout)

from .core import StudioError
from .capture_metadata import physical_view
from .dobot_commands import BACK, COMMANDS, HOST, PORT, SEQUENCE, TOP
from .fixed_roi import (HOOK_TASKS, SCHEMA, TASKS, class_enabled, export_fixed, hook_class_id, import_fixed, locations,
                        matching_images, new_recipe, reference_path, register_reference)
from .ui_data import IMAGE_FILTER, combo, note
from .ui_support import PROJECT, buttons, confirm
from .ui_views import PixelRegions, form_buttons
from .view_recipes import delete_unused_fixed, get_view_recipe, save_view_recipe, view_recipes


def fixed_versions(catalog):
    return [(f"{row['product']} · {row['name']} · 버전 {row['version']} · "
             f"{'Dobot' if row.get('sequence') == SEQUENCE else '기존 ROI'} · "
             f"{'승인' if row['approved'] else '저장'} · {row['id'][-6:]}", row["id"])
            for row in view_recipes(catalog) if row["schema"] == SCHEMA]


class FixedRecipeEditor(QDialog):
    def __init__(self, parent, config):
        super().__init__(parent)
        self.catalog, self.config = parent.catalog, deepcopy(config)
        self.dobot = config.get("sequence") == SEQUENCE
        self.identifier = None
        self.setWindowTitle("ROI 레시피 버전 편집")
        self.resize(780, 650)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.product, self.name = QLineEdit(config["product"]), QLineEdit(config["name"])
        self.direction = combo([(view["name"], view["id"]) for view in config["views"]])
        self.position = QComboBox()
        self.slot = combo([("슬롯 1", 1), ("슬롯 2", 2)])
        self.view_name, self.capture = QLineEdit(), QLineEdit()
        self.physical_direction = QLineEdit(readOnly=True)
        self.enabled = QCheckBox("이 촬영 방향 사용")
        self.require_slot = QCheckBox("이미지 정보에 슬롯 번호 필수")
        for label, control in (("제품 모델", self.product), ("레시피 이름", self.name),
                               ("촬영 설정 선택" if self.dobot else "검사 방향", self.direction),
                               ("표시 이름", self.view_name), ("촬영 ID", self.capture), ("그리퍼 슬롯", self.slot)):
            form.addRow(label, control)
        if self.dobot:
            form.insertRow(3, "검사 방향", self.physical_direction)
            self.capture.setReadOnly(True)
            self.slot.setEnabled(False)
            form.addRow(buttons(("명령별 검사 클래스", self.edit_classes)))
        else:
            form.insertRow(4, "촬영 위치", self.position)
            form.addRow(self.enabled)
            form.addRow(self.require_slot)
            form.addRow(buttons(("촬영 위치 추가", self.add_position), ("추가 위치 제거", self.remove_position),
                                ("방향별 검사 클래스", self.edit_classes)))
        layout.addLayout(form)
        self.reference = note("")
        layout.addWidget(self.reference)
        reference_actions = buttons(("기준 이미지 등록", lambda: parent.safe(self.pick_reference)),
                                    ("기준 이미지 미리보기", lambda: parent.safe(self.preview_reference)))
        self.empty_reference = QPushButton("빈 그리퍼 기준 이미지 등록")
        self.empty_reference.clicked.connect(lambda: parent.safe(self.pick_empty_reference))
        reference_actions.insertWidget(2, self.empty_reference)
        layout.addLayout(reference_actions)
        self.regions = QListWidget()
        layout.addWidget(self.regions, 1)
        self.regions.itemDoubleClicked.connect(lambda _: parent.safe(self.edit_region))
        layout.addLayout(buttons(("영역 추가", lambda: parent.safe(self.add_region)),
                                 ("선택 영역 편집", lambda: parent.safe(self.edit_region)),
                                 ("선택 영역 제거", self.remove_region)))
        self.approve = QCheckBox("이 새 버전을 승인")
        layout.addWidget(self.approve)
        actions = form_buttons(self)
        actions.button(actions.StandardButton.Save).setText("새 버전 저장")
        actions.accepted.connect(lambda: parent.safe(self.save))
        layout.addWidget(actions)
        self.direction.currentIndexChanged.connect(self.refresh_view)
        self.position.currentIndexChanged.connect(self.refresh_position)
        self.slot.currentIndexChanged.connect(self.refresh_regions)
        self.view_name.textEdited.connect(self.rename_view)
        self.capture.textEdited.connect(self.rename_capture)
        self.require_slot.clicked.connect(lambda value: self.current_location().__setitem__("require_slot", value))
        self.enabled.clicked.connect(lambda value: self.current_view().__setitem__("enabled", value))
        self.refresh_view()

    def current_view(self):
        return self.config["views"][self.direction.currentIndex()]

    def current_location(self):
        return locations(self.current_view())[max(0, self.position.currentIndex())]

    def rename_capture(self, text):
        self.current_location()["capture"] = text.strip()
        self.position.setItemText(self.position.currentIndex(), text)

    def add_position(self):
        name, ok = QInputDialog.getText(self, "촬영 위치 추가", "새 촬영 ID")
        if ok and name.strip():
            self.current_view().setdefault("positions", []).append(
                {"position_id": uuid4().hex, "capture": name.strip(), "size": [2048, 2048]})
            self.refresh_view()
            self.position.setCurrentIndex(self.position.count()-1)

    def remove_position(self):
        view, location = self.current_view(), self.current_location()
        position = location.get("position_id")
        if position is None:
            return
        if confirm(self, "촬영 위치 제거", f"새 버전에서 {location['capture']} 위치와 슬롯 영역을 제거할까요?"):
            view["positions"].remove(location)
            self.config["captures"] = [entry for entry in self.config["captures"]
                                       if not (entry["view"] == view["id"] and entry.get("position") == position)]
            self.refresh_view()

    def edit_classes(self):
        view = self.current_view()
        records = self.catalog.class_records()
        hook = hook_class_id(records)
        dialog = QDialog(self)
        dialog.setWindowTitle(f"방향별 검사 클래스 · {view['name']}")
        layout = QVBoxLayout(dialog)
        layout.addWidget(note("클래스 사용 여부는 이 방향의 모든 촬영 위치와 슬롯에 적용됩니다."))
        listing = QListWidget()
        for record in records:
            item = QListWidgetItem(record["name"] + ("" if record["active"] else " · 카탈로그 비활성"))
            item.setCheckState(Qt.Checked if class_enabled(view, record, hook) else Qt.Unchecked)
            listing.addItem(item)
        layout.addWidget(listing)
        actions = form_buttons(dialog)
        actions.accepted.connect(dialog.accept)
        layout.addWidget(actions)
        if dialog.exec():
            view["class_enabled"] = {record["id"]: listing.item(i).checkState() == Qt.Checked
                                     for i, record in enumerate(records)} | {
                key: value for key, value in view.get("class_enabled", {}).items()
                if key not in {record["id"] for record in records}}

    def rename_view(self, text):
        self.current_view()["name"] = text.strip()
        self.direction.setItemText(self.direction.currentIndex(), text)

    def current_regions(self, create=False):
        view, slot = self.direction.currentData(), self.slot.currentData()
        position = self.current_location().get("position_id")
        for entry in self.config["captures"]:
            if entry["view"] == view and entry.get("position") == position and entry["slot"] == slot:
                return entry["regions"]
        if create:
            regions = []
            self.config["captures"].append({"view": view, "position": position, "slot": slot, "regions": regions})
            return regions
        return []

    def refresh_view(self):
        view = self.current_view()
        self.view_name.setText(view["name"])
        self.physical_direction.setText(physical_view(view))
        self.enabled.setChecked(view["enabled"])
        self.position.blockSignals(True)
        self.position.clear()
        for location in locations(view):
            self.position.addItem(location["capture"])
        self.position.blockSignals(False)
        if self.dobot:
            self.slot.setCurrentIndex(self.slot.findData(COMMANDS[view["id"]][0]))
        self.empty_reference.setVisible(self.dobot and view["id"] in BACK)
        self.refresh_position()

    def refresh_position(self):
        location = self.current_location()
        self.capture.setText(location["capture"])
        self.require_slot.setChecked(location.get("require_slot", False))
        self.refresh_regions()

    def refresh_regions(self):
        view = self.current_location()
        w, h = view["size"]
        empty = (" · 빈 그리퍼 기준 " + ("등록됨" if view.get("empty_reference") else "미등록")
                 if self.dobot and self.current_view()["id"] in BACK else "")
        self.reference.setText(f"기준 이미지 {'등록됨' if view.get('reference') else '미등록'} · 원본 {w} × {h}{empty}")
        self.regions.clear()
        for region in self.current_regions():
            self.regions.addItem(f"{TASKS[region['task']]} · {region['name']} · {region['roi']}")

    def pick_reference(self):
        path, _ = QFileDialog.getOpenFileName(self, "촬영 위치 기준 이미지", "", "BMP 이미지 (*.bmp);;" + IMAGE_FILTER)
        if path:
            sha, size = register_reference(self.catalog, Path(path).read_bytes())
            view = self.current_location()
            affected = [entry for entry in self.config["captures"] if entry["view"] == self.current_view()["id"]
                        and entry.get("position") == view.get("position_id") and entry["regions"]]
            if affected and view["size"] != size:
                if not confirm(self, "기준 해상도 변경", "새 버전에서 이 촬영 위치의 슬롯 영역을 비우고 다시 지정할까요?"):
                    return
                for entry in affected:
                    entry["regions"].clear()
            if view["size"] != size:
                view.pop("empty_reference", None)
            view.update(reference=sha, size=size)
            self.refresh_regions()

    def pick_empty_reference(self):
        self.reference_file()
        path, _ = QFileDialog.getOpenFileName(self, "빈 그리퍼 기준 이미지", "", IMAGE_FILTER)
        if path:
            location = self.current_location()
            sha, size = register_reference(self.catalog, Path(path).read_bytes())
            if size != location["size"] or sha == location["reference"]:
                raise StudioError("같은 해상도로 촬영한 별도의 빈 그리퍼 영상을 선택해 주세요.")
            location["empty_reference"] = sha
            self.refresh_regions()

    def reference_file(self):
        sha = self.current_location().get("reference")
        if not sha:
            raise StudioError("이 촬영 방향의 기준 이미지를 먼저 등록해 주세요.")
        return reference_path(self.catalog, sha)

    def preview_reference(self):
        path = self.reference_file()
        view = self.current_view()
        location = self.current_location()
        regions = [{**region, "name": f"슬롯 {entry['slot']} · {region['name']}"}
                   for entry in self.config["captures"] if entry["view"] == view["id"]
                   and entry.get("position") == location.get("position_id") for region in entry["regions"]]
        PixelRegions(self, path, location, readonly=True, regions=regions,
                     image_name=location["capture"] + " 기준 이미지").exec()

    def region_details(self, region=None):
        command = self.current_view()["id"]
        allowed = set(TASKS) - {"presence"}
        if self.dobot:
            if command in BACK:
                allowed.add("presence")
            if command in TOP:
                allowed.discard("marking")
            if COMMANDS[command][1] != "하면":
                allowed -= HOOK_TASKS
        if region:
            allowed.add(region["task"])
        names = [name for key, name in TASKS.items() if key in allowed]
        kind, ok = QInputDialog.getItem(self, "검사 종류", "검사 종류", names,
                                        names.index(TASKS[region["task"]]) if region else 0, False)
        if not ok:
            return None
        name, ok = QInputDialog.getText(self, "영역 이름", "영역 이름", text=region["name"] if region else kind)
        if not ok or not name.strip():
            return None
        task = next(key for key, value in TASKS.items() if value == kind)
        return {**(region or {"id": uuid4().hex, "roi": None}), "task": task, "name": name.strip()}

    def add_region(self):
        self.change_region()

    def edit_region(self):
        if self.regions.currentRow() >= 0:
            self.change_region(self.regions.currentRow())

    def change_region(self, index=None):
        path = self.reference_file()
        regions = self.current_regions()
        region = self.region_details(regions[index] if index is not None else None)
        if region is None:
            return
        editor = PixelRegions(self, path, self.current_location(), regions=[region])
        if editor.exec():
            if index is None:
                self.current_regions(create=True).append(editor.regions[0])
            else:
                regions[index] = editor.regions[0]
            self.refresh_regions()
            self.regions.setCurrentRow(len(self.current_regions())-1 if index is None else index)

    def remove_region(self):
        index = self.regions.currentRow()
        if index >= 0:
            self.current_regions().pop(index)
            self.refresh_regions()

    def save(self):
        self.config.update(product=self.product.text().strip(), name=self.name.text().strip(),
                           approved=self.approve.isChecked())
        self.identifier = save_view_recipe(self.catalog, self.config)
        self.accept()


class RecipeBatchPreview(QDialog):
    def __init__(self, parent, config):
        super().__init__(parent)
        self.catalog = parent.catalog
        self.entries = list(matching_images(self.catalog, config))
        self.setWindowTitle("등록 이미지 ROI 일괄 미리보기")
        self.resize(780, 560)
        layout = QVBoxLayout(self)
        self.rows = QListWidget()
        matched = sum(not reason for _, _, reason in self.entries)
        layout.addWidget(note(f"적용 가능 {matched}장 · 확인 필요 {len(self.entries)-matched}장 · 다른 제품 모델은 제외됩니다."))
        for row, regions, reason in self.entries:
            self.rows.addItem(f"{row['name']} · {reason or ', '.join(sorted({r['view_name'] for r in regions})) + ' · 영역 ' + str(len(regions)) + '개'}")
        self.rows.itemDoubleClicked.connect(lambda _: parent.safe(self.preview))
        layout.addWidget(self.rows)
        layout.addLayout(buttons(("선택 이미지의 영역 보기", lambda: parent.safe(self.preview)), ("닫기", self.reject)))

    def preview(self):
        index = self.rows.currentRow()
        if index < 0:
            return
        row, regions, reason = self.entries[index]
        if reason:
            raise StudioError(reason)
        display = [{**region, "name": f"슬롯 {region['slot']} · {TASKS[region['task']]} · {region['name']}"}
                   for region in regions]
        PixelRegions(self, self.catalog.original(row), {"size": [row["width"], row["height"]]},
                     readonly=True, regions=display, image_name=row["name"]).exec()


class DobotServerDialog(QDialog):
    def __init__(self, parent, recipe_id):
        super().__init__(parent)
        self.recipe_id, self.catalog = recipe_id, parent.catalog
        self.setWindowTitle("Dobot TCP 검사 서버")
        self.resize(680, 460)
        layout = QVBoxLayout(self)
        config = get_view_recipe(self.catalog, recipe_id)
        layout.addWidget(note(f"{config['name']} · 버전 {config['version']} · {HOST}:{PORT}"))
        models = [model for model in self.catalog.models() if model["approved"]]
        self.appearance = combo([(model["name"] + " · " + model["id"], model["id"])
                                 for model in models if model["kind"] == "appearance"])
        self.marking = combo([("사용 안 함", None), *((model["name"] + " · " + model["id"], model["id"])
                                   for model in models if model["kind"] == "marking")])
        self.camera = QSpinBox(minimum=0, maximum=32)
        self.line_replies = QCheckBox("응답 끝에 줄바꿈 추가")
        fields = QFormLayout()
        fields.addRow("승인 외관 모델", self.appearance)
        fields.addRow("승인 마킹 모델", self.marking)
        fields.addRow("카메라 번호", self.camera)
        fields.addRow(self.line_replies)
        layout.addLayout(fields)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        layout.addWidget(self.log, 1)
        self.start_button = QPushButton("서버 시작")
        self.stop_button = QPushButton("서버 중지")
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        fields.addRow(self.start_button, self.stop_button)
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(PROJECT))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUTF8", "1")
        self.process.setProcessEnvironment(environment)
        self.process.readyReadStandardOutput.connect(self.read_log)
        self.process.stateChanged.connect(self.update_controls)
        self.process.errorOccurred.connect(self.process_error)
        self.stop_timeout = QTimer(self, singleShot=True, interval=6000)
        self.stop_timeout.timeout.connect(self.force_stop)
        self.process.finished.connect(self.stop_timeout.stop)
        self.update_controls()

    def update_controls(self):
        idle = self.process.state() == QProcess.NotRunning
        self.start_button.setEnabled(idle and self.appearance.count() > 0)
        self.stop_button.setEnabled(not idle)
        for field in (self.appearance, self.marking, self.camera, self.line_replies):
            field.setEnabled(idle)

    def start(self):
        self.log.clear()
        args = ["-m", "qs1_studio.dobot_server", "--catalog", str(self.catalog.root), "--recipe", self.recipe_id,
                "--appearance-model", self.appearance.currentData(), "--camera", str(self.camera.value()), "--stdio-control"]
        if self.marking.currentData():
            args.extend(("--marking-model", self.marking.currentData()))
        if self.line_replies.isChecked():
            args.append("--line-replies")
        self.process.start(sys.executable, args)

    def read_log(self):
        self.log.insertPlainText(bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace"))
        self.log.ensureCursorVisible()

    def process_error(self, error):
        if error != QProcess.Crashed:
            self.log.appendPlainText("서버 실행 오류 · " + self.process.errorString())

    def stop(self):
        if self.process.state() != QProcess.NotRunning:
            self.process.write(b"STOP\n")
            self.process.closeWriteChannel()
            self.stop_button.setEnabled(False)
            self.stop_timeout.start()

    def force_stop(self):
        pid = self.process.processId()
        if not pid:
            return
        try:
            children = psutil.Process(pid).children(recursive=True)
        except psutil.Error:
            children = []
        for child in reversed(children):
            try:
                child.kill()
            except psutil.Error:
                continue
        self.process.kill()

    def done(self, result):
        self.stop()
        if self.process.state() != QProcess.NotRunning and not self.process.waitForFinished(6000):
            self.force_stop()
            self.process.waitForFinished(1000)
        super().done(result)


class FixedRecipePages:
    def roi_recipe_page(self):
        self.on_page("ROI 레시피 관리", "Dobot 검사 명령별 기준 이미지에서 한 제품의 검사 영역을 설정합니다.")
        self.roi_versions = QComboBox()
        self.page.addWidget(self.roi_versions)
        self.page.addLayout(buttons(("새 Dobot 레시피", lambda: self.safe(self.edit_fixed, "new")),
                                    ("편집 · 새 버전", lambda: self.safe(self.edit_fixed, "edit")),
                                    ("복제", lambda: self.safe(self.edit_fixed, "copy")),
                                    ("JSON 가져오기", lambda: self.safe(self.import_fixed_recipe)),
                                    ("JSON 내보내기", lambda: self.safe(self.export_fixed_recipe)),
                                    ("일괄 미리보기", lambda: self.safe(self.preview_fixed_batch))))
        self.page.addLayout(buttons(("Dobot TCP 검사 서버", lambda: self.safe(self.open_dobot_server)),
                                    ("미사용 버전 삭제", lambda: self.safe(self.delete_fixed_recipe))))
        self.page.addWidget(note("이미지의 검사 방향은 일반 정보에서 선택합니다. 촬영 ID와 슬롯은 고급 이미지 정보에서 "
                                 "레시피를 선택해 적용할 수 있습니다. 후면 명령에는 제품 있음·빈 그리퍼 기준 이미지가 필요합니다."))
        self.page.addWidget(note("이전 검사 영역과 슬롯별 라벨 작업"))
        self.page.addLayout(buttons(("이전 형식 레시피 만들기", lambda: self.safe(self.edit_fixed, "legacy")),
                                    ("이전 설정 편집", lambda: self.safe(self.edit_view_layout)),
                                    ("선택 이미지에 이전 설정 적용", lambda: self.safe(self.apply_view_layout)),
                                    ("이전 영역 미리보기", lambda: self.safe(self.preview_view_layout)),
                                    ("이전 영역 라벨링", lambda: self.safe(self.annotation_view_layout)),
                                    ("이전 슬롯 상태 확인", lambda: self.safe(self.edit_slot_truth))))
        self.page.addStretch()

    def refresh_fixed_versions(self, selected=None):
        values = fixed_versions(self.catalog)
        for widget in (self.roi_versions, self.train_roi_recipe, self.mark_roi_recipe):
            previous = selected if widget is self.roi_versions and selected else widget.currentData()
            widget.clear()
            if widget is self.train_roi_recipe:
                widget.addItem("레시피 미선택 · 자르기 시 이전 적용 ROI 사용", None)
            elif widget is not self.roi_versions:
                widget.addItem("이전에 이미지에 적용한 ROI", None)
            for label, identifier in values:
                widget.addItem(label, identifier)
            if widget.findData(previous) >= 0:
                widget.setCurrentIndex(widget.findData(previous))
        if hasattr(self, "image_reviews"):
            self.images_changed()

    def selected_fixed_id(self):
        identifier = self.roi_versions.currentData()
        if not identifier:
            raise StudioError("저장된 ROI 레시피 버전을 선택해 주세요.")
        return identifier

    def delete_fixed_recipe(self):
        self.ensure_catalog_idle()
        identifier = self.selected_fixed_id()
        if confirm(self, "미사용 버전 삭제", f"선택한 버전을 목록에서 삭제할까요?\n{self.roi_versions.currentText()}"):
            delete_unused_fixed(self.catalog, identifier)
            self.refresh_fixed_versions()

    def edit_fixed(self, mode):
        config = (new_recipe("QS1", dobot=mode == "new") if mode in {"new", "legacy"}
                  else get_view_recipe(self.catalog, self.selected_fixed_id()))
        if mode == "copy":
            config.update(family=uuid4().hex, version=1, name=config["name"] + " 복제")
        dialog = FixedRecipeEditor(self, config)
        if dialog.exec():
            self.refresh_fixed_versions(dialog.identifier)

    def open_dobot_server(self):
        recipe = self.selected_fixed_id()
        config = get_view_recipe(self.catalog, recipe)
        if config.get("sequence") != SEQUENCE or not config.get("approved"):
            raise StudioError("승인된 Dobot 레시피를 선택해 주세요.")
        DobotServerDialog(self, recipe).exec()

    def preview_fixed_batch(self):
        RecipeBatchPreview(self, get_view_recipe(self.catalog, self.selected_fixed_id())).exec()

    def import_fixed_recipe(self):
        path, _ = QFileDialog.getOpenFileName(self, "ROI 레시피 가져오기", "", "JSON (*.json)")
        if path:
            self.refresh_fixed_versions(import_fixed(self.catalog, path))

    def export_fixed_recipe(self):
        identifier = self.selected_fixed_id()
        path, _ = QFileDialog.getSaveFileName(self, "ROI 레시피 내보내기", identifier + ".json", "JSON (*.json)")
        if path:
            export_fixed(self.catalog, identifier, path)
