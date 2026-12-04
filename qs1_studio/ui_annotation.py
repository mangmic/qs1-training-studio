"""Label workflow and launch diagnostics in the Studio."""
from pathlib import Path
from time import perf_counter

from PySide6.QtWidgets import QApplication, QComboBox, QFileDialog, QInputDialog, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from . import annotator
from .annotations import prepare_session, session_image_path, sync_session
from .core import StudioError, atomic_write
from .datasets import import_labels
from .ui_data import count_text, note, reveal
from .ui_support import buttons


class AnnotationPages:
    def label_page(self):
        self.on_page("데이터 라벨링", "이미지 관리에서 선택한 이미지의 라벨을 작성합니다.")
        self.annotation_mode = QComboBox()
        self.annotation_mode.addItem("간편 모드", "simple")
        self.annotation_mode.addItem("전문가 모드 · X-AnyLabeling", "expert")
        self.annotation_mode.setCurrentIndex(int(self.catalog.setting("annotation_mode", "simple") == "expert"))
        self.page.addWidget(self.annotation_mode)
        self.page.addLayout(buttons(("선택한 이미지 라벨링", lambda: self.safe(self.label_selected))))
        self.page.addWidget(note("간편 모드에서 클래스 버튼을 한 번 누르고 사각형 또는 다각형을 그립니다."))
        expert = QWidget()
        tools = QVBoxLayout(expert)
        self.annotation_mode.currentIndexChanged.connect(
            lambda: (self.catalog.set("annotation_mode", self.annotation_mode.currentData()),
                     expert.setVisible(self.annotation_mode.currentData() == "expert")))
        expert.setVisible(self.annotation_mode.currentData() == "expert")
        self.page.addWidget(expert, 1)
        tools.addLayout(buttons(("라벨링 작업 폴더 열기", lambda: self.safe(self.open_annotation_folder)),
                                    ("라벨링 결과 가져오기", lambda: self.safe(self.manual_annotation_sync)),
                                    ("가져오기 오류 검토", lambda: self.safe(self.review_import)),
                                    ("클래스 파일 저장", lambda: self.safe(self.write_classes))))
        self.annotation_reviews = []
        self.retry_annotation_import = None
        tools.addWidget(note("창을 닫으면 저장된 라벨만 검사하여 반영합니다. 실행 중에도 저장한 뒤 결과를 가져올 수 있습니다."))
        tools.addWidget(QLabel("클래스 목록 · 첫 줄은 ID 0"))
        self.class_text = QPlainTextEdit("\n".join(self.catalog.classes()))
        self.class_text.setFixedHeight(135)
        tools.addWidget(self.class_text)
        tools.addWidget(note("예약 클래스 laser_mark · 보이는 마킹 전체에 상자 하나를 그립니다."))
        tools.addLayout(buttons(("클래스 목록 저장", lambda: self.safe(self.save_classes)),
                                    ("외부 JSON 폴더", lambda: self.safe(self.read_labels, "json", False)),
                                    ("외부 YOLO 폴더", lambda: self.safe(self.read_labels, "yolo", False)),
                                    ("기존 라벨링 폴더에서 가져오기", lambda: self.safe(self.read_labels, "json", True))))
        self.label_report = QPlainTextEdit()
        self.label_report.setReadOnly(True)
        tools.addWidget(self.label_report, 1)

    def save_classes(self):
        self.ensure_catalog_idle()
        self.catalog.set_classes(self.class_text.toPlainText().splitlines())
        self.label_report.setPlainText("클래스 목록을 저장했습니다.")

    def write_classes(self):
        file, _ = QFileDialog.getSaveFileName(self, "클래스 파일 저장", str(self.catalog.library / "classes.txt"),
                                             "텍스트 (*.txt)")
        if file:
            atomic_write(file, ("\n".join(self.catalog.annotation_classes()) + "\n").encode("utf-8"))
            self.label_report.setPlainText(f"저장 위치 · {file}")

    def find_annotation(self):
        def show(matches):
            if not matches:
                raise StudioError("X-AnyLabeling 실행 파일을 찾지 못했습니다. 실행 파일 찾기를 눌러 직접 선택해 주세요.")
            pick = str(matches[0])
            if len(matches) > 1:
                pick, ok = QInputDialog.getItem(self, "X-AnyLabeling 자동 경로 탐색", "찾은 실행 파일",
                                                list(map(str, matches)), 0, False)
                if not ok:
                    return
            self.annotation_path.setText(pick)
            self.annotation_feedback.setText("실행 파일을 찾았습니다. 실행 테스트에서 창을 확인할 수 있습니다.")

        self.start_background("X-AnyLabeling 경로를 검색하는 중", annotator.discover, show)

    def label_selected(self):
        ids = [row["id"] for row in self.selected_images()]
        active_id = self.active_gallery_id(frozenset(ids))
        if self.annotation_mode.currentData() == "expert":
            self.begin_annotation(frozenset(ids), active_image_id=active_id)
            return
        self.ensure_catalog_idle()
        if self.annotator_launching or self.annotation_process is not None or self.pending_annotation_session:
            raise StudioError("전문가 창에서 저장한 뒤 창을 닫고 가져오기가 끝나면 간편 모드를 열어 주세요.")
        from .ui_operator import OperatorDialog
        from .view_recipes import get_view_recipe

        recipe_id = self.roi_versions.currentData()
        dialog = OperatorDialog(self, ids, active_id, recipe=get_view_recipe(self.catalog, recipe_id) if recipe_id else None)
        dialog.exec()
        self.images_changed()
        if dialog.expert_id is not None:
            self.annotation_mode.setCurrentIndex(self.annotation_mode.findData("expert"))
            self.begin_annotation(frozenset(ids), active_image_id=dialog.expert_id)

    def test_annotation(self):
        self.begin_annotation(None)

    def begin_annotation(self, image_ids, *, roi_kind=None, active_image_id=None):
        started = perf_counter()
        if self.annotation_process is None:
            attached = annotator.attach_running(self.catalog)
            if attached:
                self.annotation_process = attached
                folder = Path(attached.metadata.get("image_folder") or "")
                candidate = folder.parent if folder.name == "작업 이미지" else None
                if candidate and (candidate / "session.json").is_file():
                    self.active_annotation_session = candidate
                self.annotator_selection = None
        self.annotation_request_seq = getattr(self, "annotation_request_seq", 0) + 1
        request_seq = self.annotation_request_seq
        self.latest_annotation_request = (image_ids, roi_kind, active_image_id)
        requested = self.annotation_path.text().strip()
        if image_ids is None and self.annotation_process is not None:
            self.annotation_process.focus()
            self.annotation_status_message("현재 라벨링 프로그램을 사용하고 있습니다.")
            return
        if self.annotator_launching:
            return
        self.ensure_catalog_idle()
        self.annotator_launching = True
        self.annotation_status_message("라벨링 프로그램 준비 중")
        feedback_ms = (perf_counter() - started) * 1000
        auto = self.annotator_cli.isChecked()
        profile = self.annotation_profile.isChecked()
        notify = self.annotation_progress.emit
        current = self.annotation_process
        old_session = self.active_annotation_session
        spawned = []

        def action():
            recent = started

            def progress(index, total):
                nonlocal recent
                if index in {1, total} or perf_counter() - recent >= .12:
                    recent = perf_counter()
                    notify(f"이미지 불러오는 중 · {index:,}/{total:,}장")

            def prepare():
                from .core import read_json

                rows = self.catalog.images_by_id(image_ids) if image_ids else []
                if image_ids and len(rows) != len(image_ids):
                    raise StudioError("이미지 선택이 변경되었습니다. 다시 선택해 주세요.")
                if roi_kind:
                    from .view_annotation import prepare_roi_session

                    session = prepare_roi_session(self.catalog, image_ids, roi_kind, progress=progress)
                else:
                    session = prepare_session(self.catalog, rows, reuse=True, progress=progress) if rows else None
                folder = (session / "작업 이미지" if session else self.catalog.library).resolve()
                manifest = read_json(session / "session.json") if session else {}
                prepared = manifest.get("performance", {})
                prepared["button_response_ms"] = feedback_ms
                entries = manifest.get("images", [])
                paths = tuple(folder / item["file"] for item in entries)
                active_image = source_image = None
                selected_id = None
                if session:
                    # X-AnyLabeling opens the first file in this ordered
                    # collection. That gives Ctrl+B a starting image of 1.
                    entry = min(entries, key=lambda item: int(item["file"].split("-", 1)[0]))
                    selected_id = entry.get("id", entry.get("row", {}).get("id"))
                    active_image = ((folder / entry["file"]).resolve(strict=True) if roi_kind
                                    else session_image_path(session, selected_id))
                    source_image = self.catalog.original(next(row for row in rows if row["id"] == selected_id))
                return folder, session, paths, active_image, selected_id, source_image, prepared, rows

            if current is not None and current.process.poll() is None:
                def prepare_after_save():
                    if old_session:
                        sync_session(self.catalog, old_session, compact=True)
                    return prepare()

                folder, session, paths, active, selected_id, source, _, _ = current.change_directory(prepare_after_save)
                current.verify_collection(folder, paths, active, image_id=selected_id, source_path=source, timeout=20)
                return current, session, request_seq

            folder, session, paths, active, selected_id, source, prepared, rows = prepare()
            path = requested or next(iter(annotator.discover()), "")

            with annotator.launch_slot(self.catalog):
                annotator.executable(path)
                process = annotator.launch(self.catalog, path, folder, auto=auto, prepared=prepared,
                                           request_started=started, profile=profile, feedback=notify,
                                           bmp_only=not roi_kind and bool(rows) and all(row["suffix"] == ".bmp" for row in rows),
                                           active_image=active, active_image_id=selected_id,
                                           source_image_path=source, collection=bool(session))
                spawned.append((process, session))
                try:
                    self.catalog.set("annotator_running", {"pid": process.process.pid,
                                                           "created": process.process.create_time()})
                except annotator.psutil.NoSuchProcess:
                    pass
            if session:
                if process.metadata["manual"]:
                    process.wait_for_window()
                    process.change_directory(lambda: (folder,))
                process.verify_collection(folder, paths, active, image_id=selected_id, source_path=source)
            return process, session, request_seq

        def done(result):
            self.annotator_launching = False
            self.annotation_process, self.active_annotation_session, completed_seq = result
            self.annotator_selection = image_ids, roi_kind, active_image_id
            info = self.annotation_process.metadata
            self.annotation_monitor.setInterval(500 if info.get("image_collection_verified") else 100)
            count = info.get("image_count")
            self.annotation_status_message(f"라벨링 프로그램 실행 중 · {count:,}장" if count is not None
                                           else f"라벨링 프로그램 실행 중 · 프로세스 {info['pid']}")
            if info.get("manual") and not info.get("active_image_verified"):
                self.label_report.setPlainText(f"X-AnyLabeling에서 이미지 폴더 열기를 사용하세요.\n{info['image_folder']}")
            if completed_seq != self.annotation_request_seq and self.latest_annotation_request:
                next_ids, next_roi, next_active = self.latest_annotation_request
                self.begin_annotation(next_ids, roi_kind=next_roi, active_image_id=next_active)

        def failed(error):
            self.annotator_launching = False
            if spawned:
                self.annotation_process, self.active_annotation_session = spawned[0]
            if request_seq != self.annotation_request_seq and self.latest_annotation_request:
                next_ids, next_roi, next_active = self.latest_annotation_request
                self.begin_annotation(next_ids, roi_kind=next_roi, active_image_id=next_active)
                return
            self.annotation_status_message("라벨링 프로그램 실행 실패")
            self.show_error(error)

        self.start_background("라벨링 프로그램 준비 중", action, done, failed=failed)

    def annotation_status_message(self, message):
        self.annotation_feedback.setText(message)
        self.statusBar().showMessage(message, 7000)

    def annotation_tick(self):
        if self.annotator_launching:
            return
        process = self.annotation_process
        if process is not None:
            event, message = process.poll()
            if event in {"window", "image"}:
                verified = process.metadata["executable"]
                self.annotation_path.setText(verified)
                self.catalog.set("annotator", verified)
                self.catalog.set("annotator_verified", {"path": verified, "version": process.metadata["version"]})
                self.catalog.set("annotator_cli", process.metadata["auto_requested"])
                capabilities = self.catalog.setting("annotator_capabilities", {})
                signature = capabilities.get("signature")
                if signature and signature[0] == verified and process.metadata["version"] != "확인되지 않음":
                    self.catalog.set("annotator_capabilities", {**capabilities, "version": process.metadata["version"]})
                if process.first_image or process.metadata["manual"]:
                    self.annotation_monitor.setInterval(500)
                    self.annotation_status_message(f"라벨링 프로그램 실행 완료 · {message}")
                else:
                    self.annotation_status_message("이미지 불러오는 중")
                if process.metadata["manual"]:
                    self.annotation_status_message(f"라벨링 프로그램 실행 완료 · 이미지 폴더 열기\n{process.metadata['image_folder']}")
            elif event == "pending":
                self.annotation_feedback.setText(message)
                self.show_error(f"{message}\n오류 로그 확인 · {process.log}")
            elif event == "mismatch":
                self.annotation_status_message("선택한 이미지가 아닌 파일이 열렸습니다.")
                self.show_error(f"X-AnyLabeling 이미지 선택 오류 · {message}\n로그 · {process.log}")
            elif event == "exit":
                self.annotation_process = None
                self.annotator_selection = None
                self.annotation_monitor.setInterval(500)
                session, self.active_annotation_session = self.active_annotation_session, None
                if session and process.window:
                    self.pending_annotation_session = session
                if message:
                    self.annotation_status_message("라벨링 프로그램 실행 실패")
                    self.show_error(f"X-AnyLabeling · {message}\n로그 · {process.log}")
                else:
                    self.annotation_status_message("X-AnyLabeling 창이 닫혔습니다.")
        if self.pending_annotation_session and self.background is None:
            session, self.pending_annotation_session = self.pending_annotation_session, None
            self.synchronize_session(session, compact=True)

    def annotation_diagnostics(self, copy=False):
        folder = self.catalog.setting("annotator_last_log")
        if not folder:
            raise StudioError("기록된 X-AnyLabeling 실행 로그가 없습니다. 실행 테스트를 먼저 실행해 주세요.")
        report = annotator.log_text(folder)
        if copy:
            QApplication.clipboard().setText(report)
            self.statusBar().showMessage("실행 로그를 클립보드에 복사했습니다.", 6000)
        else:
            self.show_report("X-AnyLabeling 오류 로그", str(folder), [report])

    def annotation_performance(self):
        from .core import read_json

        process = self.annotation_process
        folder = self.catalog.setting("annotator_last_log")
        if not folder:
            raise StudioError("라벨링을 한 번 실행한 뒤 성능 기록을 확인해 주세요.")
        record = process.metadata if process else read_json(Path(folder) / "실행.json")
        timing = record.get("performance", {})
        work = timing.get("workspace", {})
        lines = []
        for title, values, key, scale in (
                ("버튼 상태 응답", work, "button_response_ms", 1),
                ("작업 폴더 준비", work, "prepare_s", 1000), ("이미지 복사·연결", work, "copy_s", 1000),
                ("시작 옵션 확인", timing, "probe_s", 1000), ("프로세스 생성", timing, "process_create_s", 1000),
                ("외부 프로그램 시작 로그", timing, "app_banner_s", 1000),
                ("첫 창 표시", timing, "first_window_s", 1000), ("첫 이미지 표시", timing, "first_image_s", 1000)):
            if key in values:
                lines.append(f"{title} · {values[key]*scale:,.1f} ms")
        if work.get("copy_bytes") is not None:
            lines.append(f"복사 {work['copy_bytes']/2**20:,.1f} MiB · 재사용 {work['unchanged']:,}장 · 연결 {work['linked']:,}장")
        paths = (self.active_annotation_session, self.catalog.setting("annotation_session"))
        session = next((value for value in paths if value), None)
        if session:
            manifest = read_json(Path(session) / "session.json")
            if "last_import" in manifest:
                lines.append(f"최근 결과 가져오기 · {manifest['last_import']['seconds']*1000:,.1f} ms")
        resources = timing.get("resources", {})
        for title, key, unit in (
                ("외부 프로세스 CPU 최고", "cpu_pct_one_core", "% (코어 1개 기준)"),
                ("외부 프로세스 작업 메모리 최고", "rss_mib", "MiB"),
                ("외부 프로세스 읽기량", "read_mib", "MiB"), ("외부 프로세스 쓰기량", "write_mib", "MiB"),
                ("시스템 GPU 사용률 최고", "system_gpu_pct", "%"), ("시스템 VRAM 사용량 최고", "system_vram_mib", "MiB")):
            if key in resources:
                lines.append(f"{title} · {resources[key]:,.1f} {unit}")
        self.show_report("라벨링 성능 진단", str(folder), lines or ["이 실행에 저장된 성능 기록이 없습니다."])

    def open_annotation_folder(self):
        path = self.catalog.setting("annotation_session")
        reveal(Path(path) / "작업 이미지" if path else self.catalog.library)

    def manual_annotation_sync(self):
        self.ensure_catalog_idle()
        latest = self.catalog.setting("annotation_session")
        root = self.catalog.root / "라벨링 작업"
        sessions = sorted((path.parent for path in root.glob("*/session.json")),
                          key=lambda path: path.stat().st_mtime_ns, reverse=True)
        if not sessions:
            raise StudioError("저장된 라벨링 작업이 없습니다. 이미지 관리의 라벨링에서 작업을 시작해 주세요.")
        if len(sessions) == 1 or self.active_annotation_session is not None:
            self.synchronize_session(self.active_annotation_session or sessions[0])
            return
        names = [path.name for path in sessions]
        current = next((i for i, path in enumerate(sessions) if str(path) == latest), 0)
        name, ok = QInputDialog.getItem(self, "라벨링 결과 가져오기", "라벨링 작업", names, current, False)
        if ok:
            self.synchronize_session(sessions[names.index(name)])

    def synchronize_session(self, session, *, compact=False):
        def done(report):
            self.annotation_reviews = report.get("reviews", [])
            self.retry_annotation_import = lambda: self.synchronize_session(session)
            status = count_text(report)
            self.label_report.setPlainText("\n".join([f"새로 반영 {report['updated']}장", status, *report["errors"]]))
            self.images_changed()
            self.statusBar().showMessage(status, 14000)
            if report["errors"]:
                lines = list(report["errors"])
                if self.annotation_reviews:
                    lines.append("데이터 라벨링의 가져오기 오류 검토에서 도형을 확인할 수 있습니다.")
                self.show_report("라벨 가져오기 결과", status, lines)

        self.start_background("저장한 라벨을 확인하는 중", lambda: sync_session(self.catalog, session, compact=compact), done)

    def review_import(self):
        from .label_review import shape_box
        from .ui_label_review import LabelReviewDialog

        self.ensure_catalog_idle()
        valid = []
        for request in self.annotation_reviews:
            try:
                shape_box(request["shape"], request["row"]["width"], request["row"]["height"], convert=True)
            except StudioError:
                continue
            valid.append(request)
        if not valid:
            raise StudioError("미리보기에서 수정할 라벨이 없습니다. 먼저 오류가 발생한 파일을 가져와 주세요.")
        choices = [f"{r['row']['name']} · {r['index']+1}번 · {r['message']}" for r in valid]
        choice, ok = QInputDialog.getItem(self, "가져오기 오류 검토", "검토할 라벨", choices, 0, False)
        if ok and LabelReviewDialog(self, self.catalog, valid[choices.index(choice)]).exec():
            self.class_text.setPlainText("\n".join(self.catalog.classes()))
            self.retry_annotation_import()

    def read_labels(self, kind, default):
        self.ensure_catalog_idle()
        folder = str(self.catalog.library) if default else QFileDialog.getExistingDirectory(self, "라벨 폴더 선택")
        if not folder:
            return

        self.import_label_folder(folder, kind)

    def import_label_folder(self, folder, kind):
        def done(report):
            self.annotation_reviews = report.get("reviews", [])
            self.retry_annotation_import = lambda: self.import_label_folder(folder, kind)
            header = f"라벨 저장 {report['updated']}건 · 미해결 {report['missing']}건 · 오류 {len(report['errors'])}건"
            self.label_report.setPlainText("\n".join([header, *report["errors"]]))
            self.images_changed()

        self.start_background("라벨을 검사하는 중", lambda: import_labels(self.catalog, folder, kind), done)
