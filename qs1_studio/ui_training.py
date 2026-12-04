"""Dataset preparation, training controls and training results."""
import json
import sys
from pathlib import Path
from PySide6.QtCore import QProcess, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog,
                               QLabel, QLineEdit, QPlainTextEdit, QProgressBar, QScrollArea, QSpinBox,
                               QTabWidget, QTableWidget, QVBoxLayout, QWidget)

from .core import MODELS, StudioError, digest, read_json
from .comparison_data import MODES
from .datasets import appearance_plan, build_dataset, read_results
from .jobs import job_result, recoverable, result_model
from .ui_data import combo, note, reveal
from .ui_support import LossChart, buttons, confirm, show_image
from .ui_training_scope import ScopeControl, preview_dataset
from .training_preferences import PRESETS, preset_settings, recommended_batch


def spin(minimum, maximum, default, step=1):
    widget = QSpinBox()
    widget.setRange(minimum, maximum)
    widget.setSingleStep(step)
    widget.setValue(default)
    return widget


def decimal(minimum, maximum, default, digits):
    widget = QDoubleSpinBox()
    widget.setDecimals(digits)
    widget.setRange(minimum, maximum)
    widget.setValue(default)
    return widget


def metrics_text(metrics):
    if not metrics:
        return "검증 지표 없음"
    values = []
    for key, label in (("precision", "정밀도"), ("recall", "재현율"), ("map50", "mAP50"), ("map", "mAP50–95")):
        value = metrics.get(key)
        values.append(f"{label} {value:.2%}" if value is not None else f"{label} —")
    speed = (metrics.get("speed") or {}).get("inference")
    if speed is not None:
        values.append(f"추론 {speed:.2f} ms/장")
    return "   ·   ".join(values)


class TrainingPages:
    def train_page(self):
        self.on_page("AI 모델 학습", "데이터셋을 검사하고 실제 YOLO26 학습을 별도 프로세스에서 실행합니다.")
        self.train_ui_mode = combo([("간편 학습", "simple"), ("전문가 설정", "expert")])
        self.page.addWidget(self.train_ui_mode)
        tabs = QTabWidget()
        self.page.addWidget(tabs, 1)
        setup = QWidget()
        self.train_settings = settings = QFormLayout(setup)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(setup)
        tabs.addTab(scroll, "학습 설정")
        advanced = QWidget()
        advanced_form = QFormLayout(advanced)
        tabs.addTab(advanced, "고급 설정")
        self.train_tabs = tabs
        self.train_purpose = combo([("외관 불량 검사", "appearance"), ("후크불량 검사", "hook"), ("레이저 마킹 검사", "marking")])
        self.train_preset = combo([(value[0], key) for key, value in PRESETS.items()])
        self.train_preset.setCurrentIndex(self.train_preset.findData("standard"))
        self.train_mode = combo([*((name, key) for key, name in MODES.items()), ("기존 개체 감지 학습", "standard")])
        self.train_mode.setCurrentIndex(self.train_mode.findData("standard"))
        self.train_data = QComboBox()
        self.train_scope = ScopeControl(self, self.catalog)
        self.train_scope.changed.connect(lambda: self.train_data.setCurrentIndex(0))
        self.train_view_rois = QCheckBox("새 데이터셋에서 ROI 자르기")
        self.train_roi_recipe = QComboBox()
        self.train_roi_view = QComboBox()
        self.train_roi_region = QComboBox()
        self.train_roi_recipe.currentIndexChanged.connect(self.refresh_dataset_views)
        self.train_roi_view.currentIndexChanged.connect(self.refresh_dataset_regions)
        self.train_dataset_task = combo([("개체 검출", "detect"), ("영역 분할", "segment")])
        self.train_coarse = QCheckBox("영역 분할에 직사각형 근사 마스크 포함")
        self.train_roi_loss = QCheckBox("준비 상태에서 확인한 ROI 외부 라벨의 제외 허용")
        self.train_data.currentIndexChanged.connect(lambda: self.safe(self.refresh_training_summary))
        self.ratios = [spin(0, 100, n) for n in (70, 20, 10)]
        ratio_line = QHBoxLayout()
        for label, ratio in zip(("학습", "검증", "시험"), self.ratios):
            ratio_line.addWidget(QLabel(label))
            ratio_line.addWidget(ratio)
        advanced_form.addRow("분할 비율 (%)", ratio_line)
        self.train_arch = combo([(arch.replace("yolo", "YOLO", 1), arch) for arch in MODELS])
        self.train_name = QLineEdit()
        self.train_name.setPlaceholderText("비우면 모델 종류를 이름으로 사용")
        self.epochs, self.batch = spin(1, 10000, 100), spin(-1, 512, -1)
        self.batch.setSpecialValueText("자동")
        self.size = spin(128, 2048, 640, 32)
        self.lr = decimal(0.000001, 1, 0.001, 6)
        self.lr.setSingleStep(0.0001)
        self.device = combo([("자동 (CUDA 우선)", "auto"), ("NVIDIA GPU 0", "0"), ("CPU", "cpu")])
        self.patience, self.seed = spin(0, 10000, 30), spin(0, 2147483647, 42)
        self.optimizer = combo([("AdamW", "AdamW"), ("SGD", "SGD"), ("자동", "auto")])
        self.no_augmentation = QCheckBox("공간 증강 끄기")
        self.weights = QLineEdit()
        self.weights.setPlaceholderText("비우면 공식 YOLO26 가중치를 사용")
        path_line = QHBoxLayout()
        path_line.addWidget(self.weights, 1)
        path_line.addLayout(buttons(("가중치 파일 선택", lambda: self.safe(self.pick_weights))))
        for name, field in (("모델 이름", self.train_name), ("초기 학습률", self.lr),
                            ("조기 종료 대기 에폭 (0이면 끔)", self.patience),
                            ("무작위 시드", self.seed), ("초기 체크포인트 (.pt)", path_line),
                            ("옵티마이저", self.optimizer), ("데이터 증강", self.no_augmentation)):
            advanced_form.addRow(name, field)
        advanced_form.addRow(note("출력 폴더는 환경 설정에서 지정합니다. .pt 파일은 신뢰하는 출처만 사용하세요."))
        settings.addRow(QLabel("01  학습 목적 선택"))
        settings.addRow("학습 목적", self.train_purpose)
        settings.addRow("학습 방식", self.train_mode)
        settings.addRow(QLabel("02  학습 데이터 선택"))
        settings.addRow("데이터셋", self.train_data)
        settings.addRow("학습 이미지 범위", self.train_scope)
        settings.addRow(self.train_view_rois)
        settings.addRow("ROI 레시피 버전", self.train_roi_recipe)
        settings.addRow("검사 방향", self.train_roi_view)
        settings.addRow("학습 검사 영역", self.train_roi_region)
        settings.addRow("새 데이터셋 형식", self.train_dataset_task)
        settings.addRow(self.train_coarse)
        settings.addRow(self.train_roi_loss)
        self.mark_training_controls = self.marking_training_tab()
        settings.addRow(self.mark_training_controls)
        settings.addRow(QLabel("03  학습 설정"))
        settings.addRow("추천 프리셋", self.train_preset)
        settings.addRow(buttons(("프리셋 다시 적용", self.apply_training_preset)))
        for name, field, tip in (
            ("모델", self.train_arch, "n은 가볍고 빠르며 s 이상은 메모리를 더 사용합니다."),
            ("에폭", self.epochs, "전체 학습 데이터를 반복할 최대 횟수입니다."),
            ("입력 크기 (px)", self.size, "작은 결함에는 큰 입력이 유리할 수 있으며 메모리 사용량도 늘어납니다."),
            ("배치 크기", self.batch, "한 번에 학습할 이미지 수입니다. 권장값은 추정치입니다."),
            ("장치", self.device, "CUDA 지원 GPU 또는 CPU를 선택합니다.")):
            settings.addRow(name, field)
            field.setToolTip(tip)
        self.hardware_info = note("학습 하드웨어를 확인할 수 있습니다.")
        settings.addRow(self.hardware_info)
        self.batch_hint = note("")
        settings.addRow(self.batch_hint)
        settings.addRow(QLabel("04  학습 준비 확인 및 시작"))
        settings.addRow(buttons(("데이터 준비 상태 확인", lambda: self.safe(self.check_preparation)),
                                ("새 데이터셋 준비", lambda: self.safe(self.prepare_current_data))))
        self.preprocessing_note = note("등록된 이미지와 학습에 필요한 라벨을 확인합니다.")
        settings.addRow(self.preprocessing_note)
        self.comparison_training_tab(tabs)
        log_panel = QWidget()
        logs = QVBoxLayout(log_panel)
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 1)
        self.train_progress.setFormat("학습 대기")
        self.train_status = QLabel("학습 대기")
        self.train_loss = QLabel("학습 손실 미측정   ·   검증 손실 미측정")
        self.train_live_metrics = note("정밀도 · 재현율 · mAP 미측정")
        self.train_device_status = note("실제 장치 미측정")
        self.live_loss_chart = LossChart()
        self.live_loss_chart.setMinimumHeight(160)
        self.live_epochs = {}
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(1800)
        for control in (self.train_status, self.train_progress, self.train_device_status, self.train_loss,
                        self.train_live_metrics, self.live_loss_chart, self.log_view):
            logs.addWidget(control)
        self.log_view.hide()
        tabs.addTab(log_panel, "학습 진행")
        self.train_logs_index = tabs.indexOf(log_panel)
        action_row = buttons(("학습 시작", lambda: self.safe(self.start_training)),
                             ("학습 중지", lambda: self.safe(self.worker.stop)),
                             ("학습 재개", lambda: self.safe(self.resume_training)),
                             ("모델 저장", lambda: self.safe(self.save_model)),
                             ("학습 결과 확인", self.open_training_results), ("상세 로그", self.toggle_training_log))
        self.train_start_btn, self.train_stop_btn, self.train_resume_btn, self.train_save_btn = [
            action_row.itemAt(i).widget() for i in range(4)]
        self.page.addLayout(action_row)
        self.training_hardware = None
        self.hardware_runner = QProcess(self)
        self.hardware_runner.finished.connect(self.hardware_checked)
        self.hardware_runner.errorOccurred.connect(lambda _: self.hardware_checked(-1, None))
        self.train_ui_mode.currentIndexChanged.connect(self.refresh_training_mode)
        self.train_purpose.currentIndexChanged.connect(self.change_training_purpose)
        self.train_preset.currentIndexChanged.connect(self.apply_training_preset)
        self.train_roi_region.currentIndexChanged.connect(self.update_batch_hint)
        for field in (self.train_arch, self.device):
            field.currentIndexChanged.connect(self.update_batch_hint)
        for field in (self.size, self.batch):
            field.valueChanged.connect(self.update_batch_hint)
        self.refresh_training_mode()
        self.apply_training_preset()

    def refresh_training_mode(self):
        expert = self.train_ui_mode.currentData() == "expert"
        marking = self.train_purpose.currentData() == "marking"
        previous = getattr(self, "_training_expert", False)
        if previous and not expert:
            self._expert_choices = self.train_mode.currentData(), self.train_dataset_task.currentData()
        if expert and not previous and hasattr(self, "_expert_choices"):
            strategy, task = self._expert_choices
            self.train_mode.setCurrentIndex(self.train_mode.findData(strategy))
            self.train_dataset_task.setCurrentIndex(self.train_dataset_task.findData(task))
        self._training_expert = expert
        self.train_tabs.setTabVisible(1, expert)
        self.train_tabs.setTabVisible(2, expert and not marking)
        self.train_settings.setRowVisible(self.train_mode, expert and not marking)
        for control in (self.train_data, self.train_scope, self.train_view_rois, self.train_roi_recipe,
                        self.train_roi_view, self.train_roi_region):
            self.train_settings.setRowVisible(control, not marking)
        for control in (self.train_dataset_task, self.train_coarse, self.train_roi_loss):
            self.train_settings.setRowVisible(control, expert and not marking)
        self.train_settings.setRowVisible(self.mark_training_controls, marking)
        if not expert:
            self.train_mode.setCurrentIndex(self.train_mode.findData("standard"))
            self.train_dataset_task.setCurrentIndex(self.train_dataset_task.findData("detect"))

    def change_training_purpose(self):
        purpose = self.train_purpose.currentData()
        self.train_data.setCurrentIndex(0)
        if purpose == "hook":
            self.train_view_rois.setChecked(True)
            self.select_hook_regions()
        elif purpose == "appearance":
            self.train_roi_view.setCurrentIndex(0)
            self.train_roi_region.setCurrentIndex(0)
            self.train_view_rois.setChecked(False)
        self.refresh_training_mode()
        self.apply_training_preset()

    def select_hook_regions(self):
        from .dobot_commands import BOTTOM

        index = self.train_roi_view.findData("하면")
        if index >= 0:
            self.train_roi_view.setCurrentIndex(index)
        elif self.train_roi_view.currentData() not in BOTTOM:
            self.train_roi_view.setCurrentIndex(0)
        index = self.train_roi_region.findData(("hooks", None))
        if index >= 0:
            self.train_roi_region.setCurrentIndex(index)

    def apply_training_preset(self):
        purpose = self.train_purpose.currentData()
        preset = self.train_preset.currentData()
        edge = self.preset_roi_edge(purpose) if preset == "precise" and purpose != "appearance" else None
        arch, epochs, size = preset_settings(preset, purpose, edge)
        self.train_arch.setCurrentIndex(self.train_arch.findData(arch))
        self.epochs.setValue(epochs)
        self.size.setValue(size)
        self.batch.setValue(-1)
        self.statusBar().showMessage(f"추천값 적용 · {arch.upper()} · {epochs} 에폭 · {size} px", 4000)
        self.update_batch_hint()

    def preset_roi_edge(self, purpose):
        from .fixed_roi import HOOK_TASKS, location_for
        from .view_recipes import get_view_recipe

        config = getattr(self, "train_roi_config", None)
        view_id = self.train_roi_view.currentData()
        _, exact = self.train_roi_region.currentData() or ("appearance", None)
        tasks = HOOK_TASKS
        if purpose == "marking":
            identifier = self.mark_roi_recipe.currentData() if self.mark_view_rois.isChecked() else None
            config = get_view_recipe(self.catalog, identifier) if identifier else None
            view_id, exact, tasks = None, None, {"marking"}
        if not config:
            return None
        views = {view["id"]: view for view in config["views"] if view["enabled"]}
        edges = []
        for entry in config["captures"]:
            view = views.get(entry["view"])
            if not view or (view_id and view["id"] != view_id):
                continue
            capture = location_for(view, entry.get("position"))["capture"]
            for region in entry["regions"]:
                if region["task"] not in tasks or (exact and exact != (view["id"], capture, entry["slot"], region["id"])):
                    continue
                x, y, right, bottom = region["roi"]
                edges.append(max(right-x, bottom-y))
        return max(edges, default=None)

    def start_hardware_check(self):
        if self.training_hardware is None and self.hardware_runner.state() == QProcess.NotRunning:
            self.hardware_info.setText("CUDA와 학습 장치를 확인하는 중입니다.")
            self.hardware_runner.start(sys.executable, ["-m", "qs1_studio.training_preferences"])

    def hardware_checked(self, exit_code, _):
        data = bytes(self.hardware_runner.readAllStandardOutput())
        try:
            self.training_hardware = json.loads(data) if exit_code == 0 else {}
        except ValueError:
            self.training_hardware = {}
        recorded = self.training_hardware
        devices = recorded.get("devices", [])
        prior = self.device.currentData()
        self.device.clear()
        self.device.addItem("자동 (CUDA 우선)", "auto")
        for item in devices:
            self.device.addItem(item["name"], str(item["index"]))
        self.device.addItem("CPU", "cpu")
        self.device.setCurrentIndex(max(0, self.device.findData(prior)))
        self.update_batch_hint()

    def device_recommendation(self):
        facts = self.training_hardware or {}
        selected = self.device.currentData()
        choices = facts.get("devices", [])
        gpu = next((device for device in choices if str(device["index"]) == (selected if selected != "auto" else "0")), None)
        return gpu, recommended_batch(self.train_arch.currentData(), self.size.value(), gpu.get("free") if gpu else None)

    def update_batch_hint(self):
        facts = self.training_hardware
        if not self.train_arch.currentData() or not self.device.currentData():
            return
        gpu, recommended = self.device_recommendation()
        self.batch_hint.setText(f"권장 배치 {recommended} · 실제 메모리 사용량에 따라 조정" +
                               (" · 현재 배치에서 메모리 부족 가능" if self.batch.value() > recommended else ""))
        if facts is not None:
            devices = [
                f"{item['name']} · 가용 {item['free'] if item['free'] is not None else '미측정'} / {item['total']} MiB"
                for item in facts.get("devices", [])]
            cuda = "사용 가능" if facts.get("cuda") else ("사용 불가" if facts else "미측정")
            self.hardware_info.setText(f"CUDA {cuda} · " + (" / ".join(devices) if devices else "GPU 미측정") +
                                       f"\nCPU {facts.get('cpu', '미측정')} · RAM {facts.get('ram', '미측정')} MiB · "
                                       f"선택 {self.device.currentText()}")

    def validate_training_recipe(self, recipe_id):
        if recipe_id and self.train_ui_mode.currentData() == "simple":
            from .view_recipes import get_view_recipe
            if not get_view_recipe(self.catalog, recipe_id).get("approved"):
                raise StudioError("간편 학습에서는 승인된 ROI 레시피를 선택해 주세요. 초안은 전문가 설정에서 검토할 수 있습니다.")

    def validate_appearance_scope(self, options):
        recipe = options.get("recipe_id")
        self.validate_training_recipe(recipe)
        if self.train_ui_mode.currentData() == "simple" and options["use_rois"] and not recipe:
            raise StudioError("ROI 자르기를 사용하려면 승인된 ROI 레시피를 선택해 주세요.")
        if self.train_purpose.currentData() == "hook":
            from .dobot_commands import BOTTOM, SEQUENCE
            from .view_recipes import get_view_recipe

            config = get_view_recipe(self.catalog, recipe) if recipe else {}
            views = BOTTOM | {None} if config.get("sequence") == SEQUENCE else {"하면"}
            if (not recipe or options["view_id"] not in views or not options["crop"] or
                    options["region_task"] not in {"hooks", "hook_left", "hook_right"}):
                raise StudioError("후크 학습에는 ROI 레시피, 하면 방향, 후크 영역과 ROI 자르기가 필요합니다.")

    def prepare_current_data(self):
        if self.train_purpose.currentData() == "marking":
            self.prepare_mark_data()
        else:
            self.prepare_dataset()

    def toggle_training_log(self):
        self.train_tabs.setCurrentIndex(self.train_logs_index)
        self.log_view.setVisible(self.log_view.isHidden())

    def open_training_results(self):
        rows = self.nav.findItems("학습 결과 분석", Qt.MatchExactly)
        if rows:
            self.nav.setCurrentItem(rows[0])

    def refresh_datasets(self):
        prior = self.train_data.currentData()
        self.train_data.blockSignals(True)
        self.train_data.clear()
        self.train_data.addItem("등록 이미지에서 자동 생성", None)
        for row in self.catalog.datasets():
            self.train_data.addItem(row["version"], row["path"])
        if self.train_data.findData(prior) >= 0:
            self.train_data.setCurrentIndex(self.train_data.findData(prior))
        self.train_data.blockSignals(False)
        self.refresh_training_summary()

    def refresh_dataset_views(self):
        from .view_recipes import get_view_recipe

        identifier = self.train_roi_recipe.currentData()
        previous = self.train_roi_view.currentData()
        self.train_roi_view.blockSignals(True)
        self.train_roi_view.clear()
        self.train_roi_view.addItem("모든 검사 방향", None)
        self.train_roi_config = get_view_recipe(self.catalog, identifier) if identifier else None
        for view in (self.train_roi_config or {}).get("views", []):
            if view["enabled"]:
                self.train_roi_view.addItem(view["name"], view["id"])
        self.train_roi_view.setCurrentIndex(max(0, self.train_roi_view.findData(previous)))
        self.train_roi_view.setEnabled(bool(identifier))
        self.train_roi_view.blockSignals(False)
        self.refresh_dataset_regions()
        if self.train_purpose.currentData() == "hook":
            self.select_hook_regions()

    def refresh_dataset_regions(self):
        from .fixed_roi import HOOK_TASKS, TASKS, location_for

        config = self.train_roi_config
        current = self.train_roi_view.currentData()
        previous = self.train_roi_region.currentData()
        self.train_roi_region.clear()
        self.train_roi_region.addItem("외관 검사 영역 전체", ("appearance", None))
        self.train_roi_region.setEnabled(bool(config))
        if not config:
            return
        views = {view["id"]: view for view in config["views"] if view["enabled"]}
        regions = []
        for entry in config["captures"]:
            view = views.get(entry["view"])
            if not view or (current and view["id"] != current):
                continue
            loc = location_for(view, entry.get("position"))
            regions.extend((region, view, loc, entry["slot"]) for region in entry["regions"]
                           if region["task"] not in {"marking", "presence"})
        if any(region["task"] in HOOK_TASKS for region, *_ in regions):
            self.train_roi_region.addItem("좌우 후크 영역 전체", ("hooks", None))
        for region, view, loc, slot in regions:
            self.train_roi_region.addItem(
                f"{view['name']} · {loc['capture']} · 슬롯 {slot} · {TASKS[region['task']]} · {region['name']}",
                (region["task"], (view["id"], loc["capture"], slot, region["id"])))
        self.train_roi_region.setCurrentIndex(max(0, self.train_roi_region.findData(previous)))

    def roi_dataset_options(self):
        identifier = self.train_roi_recipe.currentData()
        task, region = self.train_roi_region.currentData() or ("appearance", None)
        return {"recipe_id": identifier, "use_rois": self.train_view_rois.isChecked(),
                "crop": self.train_view_rois.isChecked(), "view_id": self.train_roi_view.currentData(),
                "region_task": task, "selected_region": tuple(region) if region else None}

    def prepare_dataset(self, after=None):
        ratios = tuple(control.value() for control in self.ratios)
        seed = self.seed.value()
        comparison = self.train_mode.currentData() != "standard"
        roi_options = self.roi_dataset_options()
        self.validate_appearance_scope(roi_options)
        task, coarse, allow_loss = (self.train_dataset_task.currentData(), self.train_coarse.isChecked(),
                                    self.train_roi_loss.isChecked())
        if comparison and task == "segment":
            raise StudioError("영역 분할은 일반 학습 방식에서 선택해 주세요.")

        def done(path):
            self.refresh_datasets()
            self.train_data.setCurrentIndex(self.train_data.findData(str(path)))
            self.refresh_dashboard()
            self.statusBar().showMessage(f"데이터셋 버전을 생성했습니다. · {path.name}", 9000)
            if after:
                after()
            else:
                self.display_preparation(read_json(path / "manifest.json"))

        options = {**roi_options, **self.train_scope.options(), "comparison": comparison, "task": task, "coarse": coarse}
        strategy = self.train_mode.currentData()

        def apply(report):
            if self.confirm_dataset_report(report, allow_roi_loss=allow_loss):
                self.start_background("선택한 데이터셋을 저장하는 중",
                                      lambda: build_dataset(self.catalog, ratios, seed, **options,
                                                            allow_roi_loss=allow_loss, strategy=strategy,
                                                            expected_plan=report["plan_id"]), done)

        self.start_background("선택한 이미지를 검사하는 중",
                              lambda: appearance_plan(self.catalog, ratios, seed, **options)[0], apply)

    def send_training_selection(self):
        scope = self.mark_scope if self.train_purpose.currentData() == "marking" else self.train_scope
        scope.pick(frozenset(row["id"] for row in self.selected_images()))

    def confirm_dataset_report(self, report, *, allow_roi_loss=False):
        header, details = self.preparation_report({"preparation": report})
        blocked = report["blocking"] or (report["scope"] == "all" and bool(report["excluded"]))
        blocked |= not allow_roi_loss and any(item["type"] == "excluded" for item in report.get("roi_projection", []))
        if blocked:
            header += "\n현재 범위 또는 검증 조건으로는 데이터셋을 생성할 수 없습니다."
        return preview_dataset(self, header, details, apply=not blocked)

    def refresh_training_summary(self):
        selected = self.train_data.currentData()
        if selected:
            manifest = read_json(Path(selected) / "manifest.json")
            header, _ = self.preparation_report(manifest)
        else:
            counts = self.catalog.annotation_totals()
            header = (f"등록 {counts['total']}장 · 라벨링 필요 {counts['pending']}장 · 라벨 오류 {counts['invalid']}장\n"
                      "데이터 준비 상태에서 제외 사유를 확인할 수 있습니다.")
        self.preprocessing_note.setText(header)

    def preparation_report(self, manifest):
        samples = manifest.get("samples", [])
        stats = manifest.get("preparation") or {
            "total": len(samples), "ready": len(samples), "good": sum(row["category"] == "good" for row in samples),
            "bad": sum(row["category"] == "bad" for row in samples), "pending": 0, "excluded": []}
        if "registered_images" in stats:
            from collections import Counter
            excluded = Counter(item.get("kind", "other") for item in stats["excluded"])
            off_scope = stats.get("outside_scope", []) if stats.get("scope") not in {"manual", "filtered"} else []
            excluded.update(item.get("kind", "roi") for item in off_scope)
            header = (f"전체 등록 {stats['registered_images']}장 · 선택 {len(stats['selected_image_ids'])}장 · "
                      f"학습 가능 {stats['ready_images']}장 ({stats['ready']}개 표본)\n"
                      f"양품 {stats['good']} · 불량 {stats['bad']} · 미라벨링 제외 {excluded['pending']} · "
                      f"라벨 오류 제외 {excluded['invalid']} · ROI 불일치 제외 {excluded['roi']} · 기타 제외 {excluded['other']}")
            for label, field in (("클래스별 표본", "class_samples"), ("촬영 방향별 표본", "view_samples")):
                header += "\n" + label + " · " + ", ".join(f"{key} {count}" for key, count in stats[field].items())
        else:
            header = (f"등록 {stats['total']}장 · 학습 가능 {stats['ready']}장 · 양품 {stats['good']}장 · 불량 {stats['bad']}장\n"
                      f"라벨링 미완료 {stats['pending']}장 · 제외 {len(stats['excluded'])}장")
        sizes = manifest.get("counts") or stats.get("split_counts")
        if sizes:
            header += f"\n학습 {sizes['train']}장 · 검증 {sizes['val']}장 · 시험 {sizes['test']}장"
        targets = stats.get("target_classes") or manifest.get("config", {}).get("names")
        if targets:
            header += "\n학습 클래스 · " + ", ".join(targets)
        details = [*stats.get("warnings", []),
                   *(f"제외 · {row['name']} · {row['reason']}" for row in stats["excluded"])]
        if stats.get("scope") not in {"manual", "filtered"}:
            details.extend(f"범위 밖 · {row['name']} · {row['reason']}" for row in stats.get("outside_scope", []))
        issues = stats.get("roi_projection", [])
        if issues:
            header += f"\nROI 경계에서 잘림 {sum(item['type'] == 'truncated' for item in issues)}건 · " \
                      f"라벨 제외·범위 밖·충돌 {sum(item['type'] != 'truncated' for item in issues)}건"
            details.extend(f"{item['name']} · {item['id']} · {item['reason']}" for item in issues)
        if stats.get("selected_names"):
            details.extend(["", "선택한 이미지", *stats["selected_names"]])
        return header, details

    def display_preparation(self, manifest):
        header, details = self.preparation_report(manifest)
        self.preprocessing_note.setText(header)
        self.show_report("데이터 준비 상태", header, details or ["학습 제외 이미지가 없습니다."])

    def check_preparation(self):
        if self.train_purpose.currentData() == "marking":
            self.check_mark_preparation()
            return
        selected = self.train_data.currentData()
        if selected:
            self.display_preparation(read_json(Path(selected) / "manifest.json"))
            return
        comparison = self.train_mode.currentData() != "standard"
        roi_options = {**self.roi_dataset_options(), **self.train_scope.options()}
        self.validate_appearance_scope(roi_options)
        task, coarse = self.train_dataset_task.currentData(), self.train_coarse.isChecked()
        ratios = tuple(control.value() for control in self.ratios)
        seed = self.seed.value()

        def review():
            return appearance_plan(self.catalog, ratios, seed, comparison=comparison, task=task,
                                   coarse=coarse, **roi_options)[0]

        self.start_background("이미지와 라벨을 확인하는 중", review,
                              lambda report: self.display_preparation({"preparation": report}))

    def pick_weights(self):
        file, _ = QFileDialog.getOpenFileName(self, "신뢰하는 초기 가중치 선택", "", "PyTorch 모델 (*.pt)")
        if file:
            self.weights.setText(file)

    def start_training(self):
        if self.worker.folder is not None:
            raise StudioError("다른 작업이 실행 중입니다.")
        if self.train_purpose.currentData() == "marking":
            self.train_mark()
            return
        mode = self.train_mode.currentData()
        existing = self.training_experiment.currentData() if mode != "standard" else None
        if mode == "C" and not existing:
            raise StudioError("비교 학습 설정에서 혼합 검출기가 있는 기존 비교 실험을 선택해 주세요.")
        locked = read_json(Path(existing) / "experiment.json") if existing else None
        dataset = locked["master"] if locked else self.train_data.currentData()
        if not dataset:
            self.prepare_dataset(after=self.start_training)
            return
        manifest = read_json(Path(dataset) / "manifest.json")
        if self.train_purpose.currentData() == "hook" and manifest.get("inspection_task") != "hook":
            raise StudioError("후크 검사 데이터셋을 선택해 주세요.")
        self.validate_training_recipe((manifest.get("roi_recipe") or {}).get("id"))
        if any(row.get("annotation_status") == "missing" for row in manifest["samples"]):
            raise StudioError("이 버전에는 확인하지 않은 빈 라벨이 있습니다. 양품을 확인한 뒤 새 데이터셋을 준비해 주세요.")
        header, details = self.preparation_report(manifest)
        options = None if locked else self.training_options(dataset)
        if locked:
            cls = mode == "C"
            header += (f"\n\n저장된 비교 설정 · {locked['arch'].upper()} · {locked['cls_epochs' if cls else 'epochs']} 에폭 · "
                       f"{locked['cls_imgsz' if cls else 'imgsz']} px · 배치 {locked['cls_batch' if cls else 'batch']} · "
                       f"장치 {locked['device']} · 학습률 {locked['lr']:g}")
        elif mode != "standard":
            options["patience"] = 0
            if self.batch.value() == -1:
                options["batch"] = self.comparison_batch.value()
            header += self.resolved_training_text(options) + "\n비교 실험은 동일 에폭과 고정 배치로 실행합니다."
        else:
            header += self.resolved_training_text(options)
        if manifest.get("roi_recipe"):
            recipe = manifest["roi_recipe"]
            header += f"\nROI · {recipe['product']} · {recipe.get('name', '검사 영역')} · 버전 {recipe.get('version', '미지정')}"
        if not preview_dataset(self, header, details, apply=True, action="이 데이터셋으로 학습 시작"):
            return
        if mode != "standard":
            self.comparison_training(mode, runtime=options)
            return
        self.start_job("train", directory=self.output_dir(), options=options)

    def training_options(self, dataset):
        path = self.weights.text().strip()
        size = self.size.value()
        if self.batch.value() == 0 or size % 32:
            raise StudioError("배치는 자동 또는 양수, 입력 크기는 32의 배수로 지정해 주세요.")
        requested = self.device.currentData()
        if requested != "cpu" and self.training_hardware is None:
            self.start_hardware_check()
            raise StudioError("CUDA 확인 중입니다. 완료된 뒤 다시 시작하거나 CPU를 직접 선택해 주세요.")
        gpu, recommended = self.device_recommendation()
        if requested not in {"auto", "cpu"} and not gpu:
            raise StudioError("선택한 GPU에서 CUDA를 사용할 수 없습니다. CPU 또는 다른 장치를 선택해 주세요.")
        device = str(gpu["index"]) if gpu and requested != "cpu" else "cpu"
        return dict(arch=self.train_arch.currentData(), name=self.train_name.text().strip(),
                       weights=str(Path(path).resolve()) if path else None, dataset=dataset,
                       manifest_sha=digest(Path(dataset) / "manifest.json"), epochs=self.epochs.value(),
                       batch=recommended if self.batch.value() == -1 else self.batch.value(),
                       imgsz=size, lr=self.lr.value(), device=device, requested_device=requested,
                       optimizer=self.optimizer.currentData(), patience=self.patience.value(), seed=self.seed.value(),
                       **({"augmentation": {"mosaic": 0., "mixup": 0., "copy_paste": 0., "degrees": 0.,
                                             "fliplr": 0., "flipud": 0., "translate": 0., "scale": 0.,
                                             "shear": 0., "perspective": 0.}}
                          if self.no_augmentation.isChecked() else {}))

    def resolved_training_text(self, options):
        device = options["device"]
        label = "CPU" if device == "cpu" else f"CUDA GPU {device}"
        fallback = "\nCUDA 장치를 확인할 수 없어 이 설정을 승인하면 CPU로 학습합니다." if (
            options.get("requested_device") == "auto" and device == "cpu") else ""
        weights = options.get("weights") or "YOLO26 기본 가중치"
        _, recommended = self.device_recommendation()
        memory = "\n현재 배치는 권장값보다 큽니다. 메모리가 부족할 수 있습니다." if options["batch"] > recommended else ""
        return (f"\n\n실행 설정 · {options['arch'].upper()} · {options['epochs']} 에폭 · {options['imgsz']} px · "
                f"배치 {options['batch']} · {label}\n조기 종료 대기 {options['patience']} · 학습률 {options['lr']:g} · "
                f"{options['optimizer']}\n초기 가중치 · {weights}" + fallback + memory)

    def resume_training(self):
        jobs = []
        for root in self.catalog.setting("run_roots", []):
            jobs.extend(recoverable(root))
        jobs.extend(item for item in recoverable(self.output_dir()) if item not in jobs)
        if not jobs:
            raise StudioError("복구할 작업이 없습니다. 체크포인트는 에폭이 끝날 때 저장됩니다.")
        jobs.sort(key=lambda item: item[1]["created"], reverse=True)
        labels = [f"{folder.name} · {plan['options']['arch']} · {plan['created'][:19]}" for folder, plan in jobs]
        label, ok = QInputDialog.getItem(self, "학습 재개", "이전 작업", labels, 0, False)
        if ok:
            folder = jobs[labels.index(label)][0]
            self.launch_job(folder, "train", resume=True)

    def save_model(self):
        if not self.finished_training:
            raise StudioError("저장할 완료된 학습이 없습니다.")
        model_id = result_model(self.catalog, self.finished_training)
        self.refresh_models(model_id)
        self.statusBar().showMessage(f"모델을 등록했습니다. · {model_id}", 9000)

    def results_page(self):
        self.on_page("학습 결과 분석", "학습 손실, 검증 지표와 클래스별 결과를 확인합니다.")
        self.run_combo = QComboBox()
        self.run_combo.currentIndexChanged.connect(lambda: self.safe(self.view_run))
        self.page.addWidget(self.run_combo)
        self.score_label = QLabel("학습 기록을 선택해 주세요.")
        self.score_label.setWordWrap(True)
        self.page.addWidget(self.score_label)
        self.loss_chart = LossChart()
        self.page.addWidget(self.loss_chart, 2)
        self.class_metrics = QTableWidget()
        self.setup_table(self.class_metrics, ["클래스", "이미지", "개체", "정밀도", "재현율", "mAP50", "mAP50–95"])
        self.page.addWidget(self.class_metrics, 1)
        self.page.addLayout(buttons(("혼동 행렬 열기", lambda: self.safe(self.run_artifact, "confusion_matrix.png")),
                                    ("결과 폴더 열기", lambda: self.safe(self.run_artifact, None)),
                                    ("선택 모델 저장", lambda: self.safe(self.save_run))))

    def save_run(self):
        folder = self.run_combo.currentData()
        if not folder:
            raise StudioError("완료된 학습 기록을 선택해 주세요.")
        model_id = result_model(self.catalog, folder)
        self.refresh_models(model_id)
        self.statusBar().showMessage(f"모델을 등록했습니다. · {model_id}", 9000)

    def refresh_runs(self):
        previous = self.run_combo.currentData()
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        roots = dict.fromkeys([self.output_dir(), *(Path(path) for path in self.catalog.setting("run_roots", []))])
        entries = []
        for root in roots:
            if root.exists():
                for result in root.glob("*/result.json"):
                    try:
                        data = job_result(result.parent)
                    except (OSError, ValueError):
                        continue
                    if data and data.get("best") and data["state"] == "completed":
                        entries.append((data.get("finished", ""), data["name"], result.parent))
        for _, name, folder in sorted(entries, key=lambda item: item[0], reverse=True):
            self.run_combo.addItem(f"{name} · {folder.name}", str(folder))
        index = self.run_combo.findData(previous)
        if index >= 0:
            self.run_combo.setCurrentIndex(index)
        self.run_combo.blockSignals(False)
        self.view_run()

    def view_run(self):
        selected = self.run_combo.currentData()
        self.class_metrics.setRowCount(0)
        if not selected:
            self.score_label.setText("아직 완료된 학습 기록이 없습니다.")
            self.loss_chart.load([])
            return
        info = job_result(selected)
        metrics = info["metrics"]
        self.score_label.setText(metrics_text(metrics))
        self.loss_chart.load(read_results(Path(info["artifacts"]) / "results.csv"))
        keys = ("Class", "Images", "Instances", "Box-P", "Box-R", "mAP50", "mAP50-95")
        for index, row in enumerate(metrics["classes"]):
            self.put_row(self.class_metrics, index, [self.format_cell(row.get(key)) for key in keys])

    def run_artifact(self, name):
        selected = self.run_combo.currentData()
        if not selected:
            raise StudioError("학습 기록을 선택해 주세요.")
        root = Path(job_result(selected)["artifacts"])
        if name:
            show_image(self, root / name, "혼동 행렬")
        else:
            reveal(root)
