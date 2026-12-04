"""Korean controls for ROI presets, captures and product slot assignments."""
import copy
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QListWidget, QMessageBox, QVBoxLayout)

from .core import CATEGORIES, StudioError, image_load, read_json
from .geometry import crop_image, validate_roi
from .marking import MarkPolicy
from .ui_data import IMAGE_FILTER, combo, note, reveal
from .ui_marking import RegionView
from .ui_support import buttons, confirm
from .ui_training import decimal, spin
from .view_recipes import (VIEW_NAMES, assignments, assign_capture, get_view_recipe, save_roi_label,
                           save_view_recipe, validate_view_recipe, view_recipes, assigned_samples)


def new_layout(product):
    return {"product": product, "views": [{"id": str(index), "name": name, "enabled": True}
                                         for index, name in enumerate(VIEW_NAMES)], "captures": []}


def form_buttons(dialog):
    actions = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
    actions.button(QDialogButtonBox.Save).setText("저장")
    actions.button(QDialogButtonBox.Cancel).setText("취소")
    actions.rejected.connect(dialog.reject)
    return actions


class PixelRegions(QDialog):
    def __init__(self, parent, path, entry, *, readonly=False, regions=None, image_name=None):
        super().__init__(parent)
        self.path, self.entry = Path(path), copy.deepcopy(entry)
        self.frame = image_load(path)
        self.camera_size = self.frame.shape[1], self.frame.shape[0]
        if tuple(entry["size"]) != self.camera_size:
            raise StudioError(f"카메라 해상도가 설정과 다릅니다. · {self.camera_size[0]} × {self.camera_size[1]}")
        self.setWindowTitle("검사 ROI 미리보기" if readonly else "검사 영역 설정")
        self.resize(1040, 780)
        layout = QVBoxLayout(self)
        layout.addWidget(note(f"{image_name or self.path.name} · 원본 {self.camera_size[0]} × {self.camera_size[1]} 픽셀"))
        self.regions = copy.deepcopy(regions)
        choices = [("제품 검사 ROI · 파랑", 0), ("레이저 마킹 ROI · 노랑", 1)] if regions is None else [
            (region["name"], index) for index, region in enumerate(regions)]
        self.kind = combo(choices)
        layout.addWidget(self.kind)
        self.view = RegionView(self, MarkPolicy(
            roi=self.normalized(entry.get("product_roi")), valid_region=self.normalized(entry.get("mark_roi"))))
        if regions is not None:
            self.view.boxes = [self.normalized(region["roi"]) for region in regions]
        self.view.open_image(path)
        self.view.region_changed.connect(self.update_fields)
        layout.addWidget(self.view, 1)
        self.values = [spin(0, self.camera_size[axis % 2], 0) for axis in range(4)]
        controls = QHBoxLayout()
        for title, control in zip(("왼쪽 X", "위쪽 Y", "오른쪽 X", "아래쪽 Y"), self.values):
            controls.addWidget(QLabel(title))
            controls.addWidget(control)
            control.setEnabled(not readonly)
            control.editingFinished.connect(self.apply_fields)
        layout.addLayout(controls)
        self.kind.currentIndexChanged.connect(self.update_fields)
        self.view.readonly = readonly
        layout.addLayout(buttons(("화면에 맞춤", self.view.fit_image), ("원본 배율", self.view.original),
                                 *([("자른 이미지 보기", self.preview_crop)] if choices else [])))
        layout.addWidget(note("휠로 확대하고 가운데 버튼으로 화면을 이동합니다." if readonly else
                              "Shift를 누르고 그립니다. 영역 안쪽을 끌어 이동하며 모서리에서 크기를 조절합니다. "
                              "휠로 확대하고 가운데 버튼으로 화면을 이동합니다."))
        self.update_fields()
        actions = form_buttons(self)
        if readonly:
            actions.button(QDialogButtonBox.Save).hide()
            actions.button(QDialogButtonBox.Cancel).setText("닫기")
        actions.accepted.connect(self.save)
        layout.addWidget(actions)

    def normalized(self, region):
        return [part / self.camera_size[i % 2] for i, part in enumerate(region)] if region is not None else None

    def pixels(self, region):
        return [round(part * self.camera_size[i % 2]) for i, part in enumerate(region)] if region else None

    def update_fields(self):
        index = self.kind.currentData()
        if index is None:
            return
        self.view.active_region = index
        values = self.pixels(self.view.boxes[index]) or [0, 0, 0, 0]
        for control, value in zip(self.values, values):
            control.setValue(value)

    def apply_fields(self):
        if self.kind.currentData() is None:
            return
        self.view.boxes[self.kind.currentData()] = self.normalized([control.value() for control in self.values])
        self.view.redraw()

    def preview_crop(self):
        try:
            region = self.pixels(self.view.boxes[self.kind.currentData()])
            frame = crop_image(self.frame, region, self.camera_size)
        except StudioError as exc:
            QMessageBox.warning(self, "검사 ROI 확인", str(exc))
            return
        frame = frame.copy()
        height, width = frame.shape[:2]
        qimage = QImage(frame.data, width, height, frame.strides[0], QImage.Format_BGR888)
        dlg = QDialog(self)
        dlg.setWindowTitle(f"자른 검사 이미지 · {width} × {height}")
        layout = QVBoxLayout(dlg)
        preview = QLabel()
        preview.setPixmap(QPixmap.fromImage(qimage.scaled(850, 630, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
        layout.addWidget(preview)
        dlg.exec()

    def save(self):
        try:
            if self.regions is not None:
                for region, box in zip(self.regions, self.view.boxes):
                    region["roi"] = self.pixels(box)
                    validate_roi(region["roi"], self.camera_size)
                self.accept()
                return
            for index, field in enumerate(("product_roi", "mark_roi")):
                region = self.pixels(self.view.boxes[index])
                if region or field == "product_roi" or self.entry["marking"]:
                    validate_roi(region, self.camera_size)
                self.entry[field] = region
        except StudioError as exc:
            QMessageBox.warning(self, "검사 ROI 확인", str(exc))
            return
        self.accept()


class CaptureDialog(QDialog):
    def __init__(self, parent, entry):
        super().__init__(parent)
        self.editor, self.entry = parent, copy.deepcopy(entry)
        self.reference = parent.image
        self.setWindowTitle("촬영 설정 편집")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.controls = {
            "capture": QLineEdit(entry["capture"]),
            "slot": combo([("제품 1", 1), ("제품 2", 2)]),
            "view": combo([(view["name"] + ("" if view["enabled"] else " · 끔"), view["id"])
                           for view in parent.config["views"]]),
            "mode": combo([("A · 불량 전용", "A"), ("B · 혼합 검출", "B"), ("C · 검출과 분류", "C")]),
            "appearance_model": parent.model_combo("appearance"),
            "marking_model": parent.model_combo("marking"),
            "appearance_conf": decimal(.001, .999, entry["appearance_conf"], 3),
            "mark_conf": decimal(.001, .999, entry["mark_conf"], 3),
        }
        for key in ("required", "appearance", "marking"):
            self.controls[key] = QCheckBox()
            self.controls[key].setChecked(entry[key])
        for title, key in (("촬영 이름", "capture"), ("제품 번호", "slot"), ("촬영 방향", "view"),
                           ("필수 촬영", "required"), ("외관 검사", "appearance"), ("레이저 마킹 검사", "marking"),
                           ("외관 검사 방식", "mode"), ("승인 외관 모델", "appearance_model"),
                           ("승인 마킹 모델", "marking_model"), ("외관 신뢰도", "appearance_conf"), ("마킹 신뢰도", "mark_conf")):
            widget = self.controls[key]
            if hasattr(widget, "findData"):
                widget.setCurrentIndex(max(0, widget.findData(entry.get(key))))
            form.addRow(title, widget)
        self.bounds = note("")
        self.show_bounds()
        layout.addWidget(self.bounds)
        layout.addLayout(buttons(("원본과 검사 영역 편집", self.edit_bounds),
                                 ("기준 이미지 변경", self.change_reference)))
        actions = form_buttons(self)
        actions.accepted.connect(self.save)
        layout.addWidget(actions)

    def show_bounds(self):
        self.bounds.setText(f"원본 {' × '.join(map(str, self.entry['size']))} · 제품 영역 {self.entry['product_roi']}\n"
                            f"마킹 영역 {self.entry.get('mark_roi') or '미설정'}")

    def change_reference(self):
        path, _ = QFileDialog.getOpenFileName(self, "검사 영역 기준 이미지", "", IMAGE_FILTER)
        if not path:
            return
        try:
            h, w = image_load(path).shape[:2]
        except (StudioError, OSError) as exc:
            QMessageBox.warning(self, "기준 이미지 확인", str(exc))
            return
        if [w, h] != self.entry["size"]:
            if not confirm(self, "카메라 해상도 변경", "새 해상도를 사용하고 현재 ROI를 다시 지정할까요?"):
                return
            self.entry.update(size=[w, h], product_roi=[0, 0, w, h], mark_roi=None)
        self.reference = path
        self.show_bounds()

    def edit_bounds(self):
        path = self.reference
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "검사 영역 기준 이미지", "", IMAGE_FILTER)
        if path:
            self.entry["marking"] = self.controls["marking"].isChecked()
            try:
                dialog = PixelRegions(self, path, self.entry)
            except (OSError, StudioError) as exc:
                QMessageBox.warning(self, "검사 ROI 편집", str(exc))
                return
            if dialog.exec():
                self.entry = dialog.entry
                self.show_bounds()

    def save(self):
        for key, widget in self.controls.items():
            if hasattr(widget, "currentData"):
                self.entry[key] = widget.currentData()
            elif hasattr(widget, "isChecked"):
                self.entry[key] = widget.isChecked()
            elif hasattr(widget, "value"):
                self.entry[key] = widget.value()
            else:
                self.entry[key] = widget.text().strip()
        self.accept()


class ViewLayoutDialog(QDialog):
    def __init__(self, parent, catalog, config, image):
        super().__init__(parent)
        self.catalog, self.config, self.image = catalog, copy.deepcopy(config), image
        self.setWindowTitle("검사 영역 설정")
        self.resize(800, 580)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.product = QLineEdit(self.config["product"])
        form.addRow("제품 모델", self.product)
        layout.addLayout(form)
        layout.addWidget(note("촬영 목록의 순서가 레시피의 촬영 순서입니다. 같은 촬영 이름을 두 제품에 지정하면 한 프레임을 함께 사용합니다."))
        self.rows = QListWidget()
        self.rows.itemDoubleClicked.connect(lambda _: self.edit())
        layout.addWidget(self.rows, 1)
        layout.addLayout(buttons(("촬영 추가", self.add_capture), ("촬영 수정", self.edit),
                                 ("슬롯·방향에 복사", lambda: self.edit(copy_row=True)),
                                 ("촬영 제거", self.remove), ("위로", lambda: self.move(-1)), ("아래로", lambda: self.move(1))))
        layout.addLayout(buttons(("촬영 방향 관리", self.edit_views), ("모드 C 비교 시험 연결", self.choose_hybrid)))
        actions = form_buttons(self)
        actions.button(QDialogButtonBox.Save).setText("새 프리셋 버전 저장")
        actions.accepted.connect(self.save)
        layout.addWidget(actions)
        self.identifier = None
        self.refresh()

    def refresh(self, index=0):
        names = {view["id"]: view["name"] for view in self.config["views"]}
        self.rows.clear()
        for entry in self.config["captures"]:
            self.rows.addItem(f"{entry['capture']} · 제품 {entry['slot']} · {names.get(entry['view'], '미지정')} · "
                              f"{'필수' if entry['required'] else '선택'} · 마킹 {'사용' if entry['marking'] else '끔'}")
        self.rows.setCurrentRow(index)

    def model_combo(self, kind):
        return combo([("미지정", None), *((model["name"] + " · " + model["id"], model["id"])
                       for model in self.catalog.models() if model["approved"] and model["kind"] == kind)])

    def add_capture(self):
        path = self.image
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "카메라 해상도 기준 이미지", "", IMAGE_FILTER)
        if not path or not self.config["views"]:
            return
        try:
            h, w = image_load(path).shape[:2]
        except (OSError, StudioError) as exc:
            QMessageBox.warning(self, "기준 이미지 확인", str(exc))
            return
        self.image = path
        full = [0, 0, w, h]
        row = {"capture": f"촬영 {len(self.config['captures'])+1}", "slot": 1, "view": self.config["views"][0]["id"],
               "size": [w, h], "product_roi": full, "mark_roi": None, "required": True, "appearance": True,
               "marking": True, "mode": "B", "appearance_conf": .25, "mark_conf": .25}
        dialog = CaptureDialog(self, row)
        if dialog.exec():
            self.config["captures"].append(dialog.entry)
            self.refresh(len(self.config["captures"])-1)

    def edit(self, *, copy_row=False):
        index = self.rows.currentRow()
        if index < 0:
            return
        dialog = CaptureDialog(self, self.config["captures"][index])
        if dialog.exec():
            if copy_row:
                self.config["captures"].append(dialog.entry)
                index = len(self.config["captures"])-1
            else:
                self.config["captures"][index] = dialog.entry
            self.refresh(index)

    def remove(self):
        index = self.rows.currentRow()
        if index >= 0:
            self.config["captures"].pop(index)
            self.refresh(max(0, index-1))

    def move(self, offset):
        index = self.rows.currentRow()
        rows = self.config["captures"]
        if 0 <= index < len(rows) and 0 <= index + offset < len(rows):
            rows.insert(index+offset, rows.pop(index))
            self.refresh(index+offset)

    def edit_views(self):
        options = ["사용자 정의 방향 추가", *[item["name"] for item in self.config["views"]]]
        picked, ok = QInputDialog.getItem(self, "촬영 방향 관리", "촬영 방향", options, 0, False)
        if not ok:
            return
        if picked == options[0]:
            name, ok = QInputDialog.getText(self, "사용자 정의 촬영 방향", "새 방향 이름")
            if ok and name.strip():
                self.config["views"].append({"id": uuid4().hex, "name": name.strip(), "enabled": True})
            return
        entry = self.config["views"][options.index(picked)-1]
        change, ok = QInputDialog.getItem(self, "촬영 방향 수정", "변경 내용",
                                         ["이름 변경", "사용 끄기" if entry["enabled"] else "사용 켜기", "방향 제거"],
                                         0, False)
        if not ok:
            return
        if change == "이름 변경":
            name, ok = QInputDialog.getText(self, "촬영 방향 이름", "새 이름", text=entry["name"])
            if ok and name.strip():
                entry["name"] = name.strip()
        elif change == "방향 제거":
            if any(row["view"] == entry["id"] for row in self.config["captures"]):
                QMessageBox.warning(self, "촬영 방향 수정", "목록에서 이 방향의 촬영을 제거한 뒤 삭제해 주세요.")
                return
            self.config["views"].remove(entry)
        else:
            entry["enabled"] = not entry["enabled"]
        self.refresh()

    def choose_hybrid(self):
        saved = sorted((self.catalog.root / "비교 시험").glob("*/비교-독립시험.json"))
        if not saved:
            QMessageBox.warning(self, "모드 C 비교 시험", "비교 시험에서 고정 독립 시험을 먼저 완료해 주세요.")
            return
        names = [path.parent.name for path in saved]
        picked, ok = QInputDialog.getItem(self, "모드 C 비교 시험", "비교 실험", names, 0, False)
        if ok:
            path = saved[names.index(picked)]
            report = read_json(path)
            modes = [key for key in report["results"] if key.startswith("C-")]
            mode, ok = QInputDialog.getItem(self, "모드 C 판정 방식", "고정 시험 전략", modes, 0, False)
            if ok:
                self.config["hybrid"] = {"experiment": str(path.parent), "strategy": mode}

    def save(self):
        self.config["product"] = self.product.text().strip()
        try:
            self.identifier = save_view_recipe(self.catalog, self.config)
        except (StudioError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "검사 영역 설정 확인", str(exc))
            return
        self.accept()


class ViewPages:
    def choose_view_recipe(self, *, allow_new=False):
        recipes = [row for row in view_recipes(self.catalog) if not row["schema"]]
        values = [(f"{row['product']} · {row['created'][:19]} · {row['id'][-6:]}", row["id"]) for row in recipes]
        if allow_new:
            values.insert(0, ("새 검사 영역 설정", ""))
        if not values:
            raise StudioError("검사 영역 설정에서 먼저 새 프리셋을 저장해 주세요.")
        options = [label for label, _ in values]
        selected, ok = QInputDialog.getItem(self, "검사 영역 프리셋", "버전 선택", options, 0, False)
        return values[options.index(selected)][1] if ok else None

    def edit_view_layout(self):
        chosen = self.choose_view_recipe(allow_new=True)
        if chosen is None:
            return
        rows = self.catalog.images_by_id(self.selected_ids)
        image = self.catalog.original(rows[0]) if rows else None
        config = get_view_recipe(self.catalog, chosen) if chosen else new_layout(rows[0]["product"] or "QS1" if rows else "QS1")
        dialog = ViewLayoutDialog(self, self.catalog, config, image)
        if dialog.exec():
            self.statusBar().showMessage(f"검사 영역 버전을 저장했습니다. · {dialog.identifier}", 6000)

    def apply_view_layout(self):
        self.ensure_catalog_idle()
        rows = self.selected_images()
        identifier = self.choose_view_recipe()
        if identifier is None:
            return
        config = get_view_recipe(self.catalog, identifier)
        names = {entry["id"]: entry["name"] for entry in config["views"]}
        grouped = {}
        for entry in validate_view_recipe(config):
            grouped.setdefault(entry["capture"], []).append(entry)
        options = [capture + " · " + ", ".join(f"제품 {entry['slot']} {names[entry['view']]}" for entry in entries)
                   for capture, entries in grouped.items()]
        picked, ok = QInputDialog.getItem(self, "ROI 일괄 적용", "촬영 방향과 제품 번호", options, 0, False)
        if not ok:
            return
        capture = list(grouped)[options.index(picked)]
        physical = {}
        if len(rows) == 1 and len(grouped[capture]) > 1:
            for entry in grouped[capture]:
                slot = entry["slot"]
                identity, ok = QInputDialog.getText(self, "실제 제품 ID", f"제품 {slot} 고유 ID · 선택 사항")
                if not ok:
                    return
                if identity.strip():
                    physical[slot] = identity.strip()
        assign_capture(self.catalog, rows, identifier, capture, physical)
        self.images_changed()
        self.statusBar().showMessage(f"{len(rows)}장에 검사 영역 버전을 적용했습니다.", 6000)
        ids = {row["id"] for row in rows}
        problems = [f"{row['name']} · {row[error]}" for domain, error in
                    (("appearance", "label_error"), ("marking", "mark_error"))
                    for row in assigned_samples(self.catalog, domain, image_ids=ids) if row[error]]
        if problems:
            self.show_report("검사 ROI 라벨 검토", f"검토가 필요한 영역 {len(problems)}개", problems)

    def selected_view_binding(self):
        rows = self.selected_images()
        if len(rows) != 1:
            raise StudioError("이미지 한 장을 선택해 주세요.")
        bindings = list(assignments(self.catalog, {rows[0]["id"]}))
        if not bindings:
            raise StudioError("선택한 이미지에 검사 영역 프리셋을 적용해 주세요.")
        if len(bindings) == 1:
            return rows[0], bindings[0]
        values = [f"제품 {binding['slot']} · {binding['view_name']}" for binding in bindings]
        chosen, ok = QInputDialog.getItem(self, "제품 번호 선택", "검토할 제품", values, 0, False)
        return (rows[0], bindings[values.index(chosen)]) if ok else (None, None)

    def preview_view_layout(self):
        row, binding = self.selected_view_binding()
        if row:
            PixelRegions(self, self.catalog.original(row), binding, readonly=True).exec()

    def edit_slot_truth(self):
        self.ensure_catalog_idle()
        row, binding = self.selected_view_binding()
        if not row:
            return
        choices = [*CATEGORIES.values(), "외관 결함 없음 확인", "마킹 없음 확인", "마킹 미확인으로 되돌리기"]
        value, ok = QInputDialog.getItem(self, "제품 슬롯 라벨 상태", "확인한 상태", choices, 0, False)
        if not ok:
            return
        if value == "마킹 없음 확인":
            if not binding["marking"] or not confirm(self, "마킹 없음 확인", "이 슬롯의 마킹 ROI에 마킹이 없음을 확인했습니까?"):
                return
            save_roi_label(self.catalog, binding["id"], "marking", "")
        elif value == "마킹 미확인으로 되돌리기":
            if not binding["marking"] or not confirm(self, "마킹 상태 변경", "이 슬롯의 마킹 판정을 미확인으로 되돌릴까요?"):
                return
            save_roi_label(self.catalog, binding["id"], "marking", None)
        elif value == "외관 결함 없음 확인":
            if binding["appearance"] and confirm(self, "외관 결함 없음 확인", "이 슬롯이 양품이며 외관 결함 상자가 없음을 확인했습니까?"):
                save_roi_label(self.catalog, binding["id"], "appearance", "")
                save_roi_label(self.catalog, binding["id"], "quality", "good")
        else:
            quality = next(key for key in CATEGORIES if CATEGORIES[key] == value)
            save_roi_label(self.catalog, binding["id"], "quality", quality)
        self.statusBar().showMessage("제품 슬롯의 확인 상태를 저장했습니다.", 6000)

    def annotation_view_layout(self):
        ids = frozenset(row["id"] for row in self.selected_images())
        active_id = self.active_gallery_id(ids)
        values = ["제품 검사 ROI", "레이저 마킹 ROI"]
        selected, ok = QInputDialog.getItem(self, "ROI 라벨링", "작업 영역", values, 0, False)
        if ok:
            self.begin_annotation(ids, active_image_id=active_id,
                                  roi_kind=("appearance", "marking")[values.index(selected)])

    def export_view_layout(self):
        identifier = self.choose_view_recipe()
        if identifier:
            target = QFileDialog.getExistingDirectory(self, "검사 레시피 배포 폴더")
            if target and confirm(self, "검사 레시피 내보내기", "이 버전의 검사 조건과 승인 모델을 배포 파일에 복사할까요?"):
                self.start_job("view_export", recipe=identifier, catalog=str(self.catalog.root), target=target)

    def show_view_export(self, info):
        reveal(info["bundle"])

    def register_view_detector(self):
        from .comparison_train import experiment_data, verified_model

        available = sorted((self.catalog.root / "비교 시험").glob("*/비교-독립시험.json"))
        if not available:
            raise StudioError("먼저 비교 실험의 독립 시험을 완료해 주세요.")
        options = [path.parent.name for path in available]
        picked, ok = QInputDialog.getItem(self, "비교 검출기 등록", "비교 실험", options, 0, False)
        if not ok:
            return
        report_path = available[options.index(picked)]
        report = read_json(report_path)
        experiment, _, config, manifest = experiment_data(report_path.parent)
        stages = sorted(key for key in report["spec"]["weights"] if key != "C")
        stage, ok = QInputDialog.getItem(self, "비교 검출기 등록", "검출 모델", stages, 0, False)
        if not ok:
            return
        model = verified_model(experiment, stage, config)
        if model["best_sha"] != report["spec"]["weights"][stage]:
            raise StudioError("고정 시험의 가중치와 일치하지 않습니다.")
        parameters = {**model["parameters"], "dataset": config["master"], "manifest_sha": config["master_sha"]}
        if manifest.get("view_rois"):
            parameters["view_rois"] = True
        model_id = self.catalog.register_model(model["best"], f"비교 검출기 · {stage}", model["arch"],
                                               config["version"], experiment, parameters, model["metrics"])
        self.refresh_models(model_id)
        self.statusBar().showMessage("검출기를 등록했습니다. 모델 관리에서 검증하고 승인해 주세요.", 9000)
