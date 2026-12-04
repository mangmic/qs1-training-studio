import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import psutil

from qs1_studio.annotations import (annotation_status, label_classes, prepare_session,
                                    session_image_path, sync_session)
from qs1_studio.annotator import (AnnotationProcess, attach_running, bmp_config, child_environment, launch,
                                  launch_arguments, launch_slot, probe)
from qs1_studio.core import StudioError, digest, read_json, write_json
from qs1_studio.datasets import build_dataset, dataset_readiness, import_labels
from qs1_studio.store import Catalog


class AnnotationWorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="QS1 한글 공백 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog = Catalog(self.root / "검사 자료")
        self.catalog.set_classes(["표면 결함", "이물"])

    def bmp(self, dirname, level, category="bad"):
        folder = self.root / dirname
        folder.mkdir(exist_ok=True)
        path = folder / "같은 파일.bmp"
        image = np.full((72, 110, 3), level, dtype=np.uint8)
        cv2.rectangle(image, (15, 12), (58, 49), (190, 190, 120), -1)
        path.write_bytes(cv2.imencode(".bmp", image)[1].tobytes())
        self.assertTrue(self.catalog.import_image(path, category, f"모델-{level}", "정면", f"촬영-{level}",
                                                  "보존 분류", f"실물-{level}", "기존 결함 분류"))
        return self.catalog.images()[-1]

    def write_boxes(self, session, entry, *, parent=None, shape="rectangle", points=None, classes=("표면 결함",)):
        target = session / "작업 이미지" / Path(entry["file"]).with_suffix(".json")
        write_json(target, {"imagePath": parent or entry["file"], "imageWidth": entry["width"],
                           "imageHeight": entry["height"], "shapes": [{"label": name, "shape_type": shape,
                           "points": points or [[[12, 15], [45, 40]], [[55, 10], [82, 32]]][i]}
                           for i, name in enumerate(classes)]})
        return target

    def test_command_arguments_for_verified_and_older_versions(self):
        frames = self.root / "작업 이미지"
        config = self.root / "준비 환경"
        classes = self.root / "클래스 파일.txt"
        args, manual = launch_arguments(["--filename", "--output", "--nodata"], frames, config, classes)
        self.assertEqual(args, ["--nodata", "--filename", str(frames), "--output", str(frames)])
        self.assertFalse(manual)
        args, manual = launch_arguments(["--work-dir"], frames, config, classes)
        self.assertTrue(manual)
        self.assertEqual(args, ["--work-dir", str(config)])
        self.assertTrue(launch_arguments(["--filename"], frames, config, classes, auto=False)[1])

    def test_selected_absolute_file_overrides_folder_auto_selection(self):
        frames = self.root / "한글 경로" / "작업 이미지"
        frames.mkdir(parents=True)
        active = frames / "000042-abc123-검사.bmp"
        active.touch()
        args, manual = launch_arguments(["--filename", "--output"], frames, self.root / "config",
                                        self.root / "classes.txt", active_image=active)
        self.assertFalse(manual)
        self.assertEqual(args, ["--filename", str(active.resolve()), "--output", str(frames.resolve())])

    def test_collection_launch_keeps_folder_and_defers_active_file_selection(self):
        executable = self.root / "x-anylabeling.exe"
        executable.touch()
        folder = self.root / "선택 이미지"
        folder.mkdir()
        first = folder / "first.bmp"
        first.touch()
        capability = {"options": ["--filename", "--output"], "folder_option": True, "version": "4.1.1"}
        with patch("qs1_studio.annotator.probe", return_value=capability), patch(
                "qs1_studio.annotator.psutil.Popen") as spawn:
            spawn.return_value.pid = 17
            process = launch(self.catalog, executable, folder, collection=True,
                             active_image=first, active_image_id=42)
        self.assertEqual(process.metadata["arguments"], ["--filename", str(folder)])
        self.assertIsNone(process.metadata["active_image_id"])

    def test_bmp_profile_uses_the_same_file_as_native_custom_model_persistence(self):
        import yaml

        profile = self.root / ".xanylabelingrc"
        current = {"language": "ko_KR", "custom_models": [{"name": "qs1_legacy", "config_file": "model.yaml"}]}
        profile.write_text(yaml.safe_dump(current), encoding="utf-8")
        self.assertEqual(bmp_config(self.root, ["--work-dir", "--config"], True), profile)
        self.assertEqual(yaml.safe_load(profile.read_text(encoding="utf-8")), {**current, "exif_scan_enabled": False})

    def test_native_collection_rejects_an_unrelated_path_even_with_the_same_count(self):
        log = self.root / "라벨링 로그"
        log.mkdir()
        write_json(log / "실행.json", {"pid": 17})
        proc = Mock()
        proc.poll.return_value = None
        proc.children.return_value = []
        main = AnnotationProcess(proc, log, 0)
        folder = self.root / "작업 이미지"
        expected = [folder / "selected-a.bmp", folder / "selected-b.bmp"]
        with patch("qs1_studio.annotator.visible_window", return_value=(17, "X-AnyLabeling - selected-a.bmp [2048x2048] [1/2]")), patch(
                "qs1_studio.annotator.read_image_collection",
                return_value=[expected[0], self.root / "다른 폴더" / expected[1].name]):
            with self.assertRaisesRegex(StudioError, "목록과 다릅니다"):
                main.verify_collection(folder, expected, expected[1], image_id=42, source_path=expected[1])
        self.assertFalse(main.metadata.get("image_collection_verified"))

    def test_repeated_legacy_candidates_do_not_duplicate_review_or_change_manual_shapes(self):
        row = self.bmp("반복", 65)
        session = prepare_session(self.catalog, [row])
        target = self.write_boxes(session, read_json(session / "session.json")["images"][0])
        obj = read_json(target)
        manual, = obj["shapes"]
        proposal = dict(manual, label="검토_납볼", score=.4)
        obj["shapes"].extend([proposal, dict(proposal, score=.8)])
        write_json(target, obj)
        original = digest(self.catalog.original(row))
        report = sync_session(self.catalog, session)
        self.assertEqual(len(report["reviews"]), 1)
        self.assertEqual(read_json(target), obj)
        sync_session(self.catalog, session, compact=True)
        self.assertEqual(read_json(target)["shapes"], [manual, proposal])
        rows = self.catalog.images()
        self.assertIn("미등록 클래스: 검토_납볼", rows[0]["label_error"])
        self.assertEqual(dataset_readiness(rows, self.catalog.classes())[0], [])
        self.assertEqual(digest(self.catalog.original(row)), original)

    def test_session_image_is_resolved_by_unique_id_not_position_or_filename(self):
        first = self.bmp("A", 40)
        second = self.bmp("B", 80)
        first_session = prepare_session(self.catalog, [first, second], reuse=True)
        second_session = prepare_session(self.catalog, [second], reuse=True)
        first_path = session_image_path(first_session, first["id"])
        second_path = session_image_path(second_session, second["id"])
        self.assertNotEqual(first_path, second_path)
        self.assertTrue(first_path.is_absolute())
        self.assertTrue(second_path.is_absolute())
        self.assertEqual(digest(first_path), read_json(first_session / "session.json")["images"][0]["image_sha"])
        with self.assertRaisesRegex(StudioError, "ID"):
            session_image_path(first_session, 99999)

    def test_running_annotator_is_attached_without_starting_another_process(self):
        proc = psutil.Process()
        self.catalog.set("annotator", str(self.root / "X-AnyLabeling.exe"))
        self.catalog.set("annotator_running", {"pid": proc.pid, "created": proc.create_time()})
        with patch("qs1_studio.annotator.visible_window", return_value="X-AnyLabeling [72x72]"):
            attached = attach_running(self.catalog)
        self.assertIsNotNone(attached)
        self.assertTrue(attached.metadata["attached"])
        self.assertEqual(attached.process.pid, proc.pid)

    def test_started_session_rejects_another_active_image_title(self):
        log = self.root / "확인 로그"
        log.mkdir()
        target = self.root / "선택.bmp"
        target.touch()
        write_json(log / "실행.json", {"pid": 9, "active_image_path": str(target), "active_image_verified": False})
        process = Mock()
        process.pid = 9
        process.poll.return_value = None
        process.children.return_value = []
        monitored = AnnotationProcess(process, log, 0)
        with patch("qs1_studio.annotator.visible_window", return_value="X-AnyLabeling - 다음.bmp [72x72]"):
            state, message = monitored.poll()
        self.assertEqual(state, "mismatch")
        self.assertIn(str(target), message)

    def test_drops_inherited_qt_and_python_overrides(self):
        with patch.dict("os.environ", {"QT_PLUGIN_PATH": "wrong", "QT_QPA_PLATFORM": "offscreen",
                                       "QML2_IMPORT_PATH": "wrong", "PYTHONHOME": "wrong", "QS1_TEST_FLAG": "kept"}):
            env = child_environment()
        for key in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM", "QML2_IMPORT_PATH", "PYTHONHOME"):
            self.assertNotIn(key, env)
        self.assertEqual(env["QS1_TEST_FLAG"], "kept")

    def test_probe_distinguishes_filename_and_folder_support(self):
        exe = self.root / "별도 실행.exe"
        exe.touch()
        fake_help = ("usage: sample [--filename VALUE] [--output OUTPUT]\n"
                     "  --filename [FILENAME]\n"
                     "                   image filename, directory paths are supported\n"
                     "  --output OUTPUT  output directory\n")
        for allowed, help_text in ((True, fake_help), (False, fake_help.replace(", directory paths are supported", ""))):
            with patch("qs1_studio.annotator.probe_process",
                       return_value={"exit": 0, "stdout": help_text, "stderr": ""}):
                self.catalog.set("annotator_capabilities", {})
                self.assertEqual(probe(self.catalog, [str(exe)], {})["folder_option"], allowed)

    def test_verified_binary_can_skip_duplicate_cli_startup(self):
        exe = self.root / "공식 실행 파일.exe"
        exe.write_bytes(b"known artifact")
        details = {}
        with patch("qs1_studio.annotator.VERIFIED_411", {exe.stat().st_size: digest(exe)}), patch(
                "qs1_studio.annotator.probe_process") as process:
            first = probe(self.catalog, [str(exe)], details)
            self.assertEqual(first["version"], "4.1.1")
            self.assertTrue(first["folder_option"])
            self.assertEqual(details["capability_verified_sha256"], digest(exe))
            cached = {}
            self.assertEqual(probe(self.catalog, [str(exe)], cached), first)
            self.assertTrue(cached["capability_cache"])
            process.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows process ownership")
    def test_launch_slot_blocks_existing_session_without_terminating_it(self):
        process = psutil.Process()
        self.catalog.set("annotator_running", {"pid": process.pid, "created": process.create_time()})
        with self.assertRaisesRegex(StudioError, "이미 실행"):
            with launch_slot(self.catalog):
                self.fail("기존 프로세스가 있는 동안 새 프로세스를 시작했습니다.")
        self.assertTrue(process.is_running())
        self.catalog.set("annotator_running", {"pid": process.pid, "created": process.create_time() - 30})
        with launch_slot(self.catalog):
            pass

    def test_reused_workspace_keeps_bmp_bytes_and_unsynced_mixed_label(self):
        first, second = self.bmp("첫 촬영", 40), self.bmp("둘째 촬영", 80)
        rows = [first, second]
        session = prepare_session(self.catalog, rows, reuse=True)
        manifest = read_json(session / "session.json")
        entry = manifest["images"][0]
        work = session / "작업 이미지" / entry["file"]
        self.assertEqual(work.suffix, ".bmp")
        self.assertEqual(work.read_bytes(), self.catalog.original(first).read_bytes())
        label = self.write_boxes(session, entry, classes=("표면 결함", "laser_mark"),
                                 points=[[12, 15], [60, 35]])
        saved = digest(label)
        self.assertEqual(prepare_session(self.catalog, list(reversed(rows)), reuse=True), session)
        manifest = read_json(session / "session.json")
        self.assertEqual((manifest["performance"]["unchanged"], manifest["performance"]["copy_bytes"]), (2, 0))
        self.assertEqual(digest(label), saved)
        self.assertEqual(sync_session(self.catalog, session)["updated"], 1)
        one = self.catalog.images(limit=1)[0]
        self.assertTrue(one["mark_label"] and one["label"])
        subset = prepare_session(self.catalog, [one], reuse=True)
        self.assertNotEqual(subset, session)
        self.assertEqual(read_json(subset / "session.json")["performance"]["cache_new"], 0)

    def test_changed_source_or_workspace_cannot_be_imported(self):
        row = self.bmp("검증", 60)
        session = prepare_session(self.catalog, [row], reuse=True)
        entry = read_json(session / "session.json")["images"][0]
        self.write_boxes(session, entry)
        source = self.catalog.original(row)
        original = source.read_bytes()
        work = session / "작업 이미지" / entry["file"]
        work.write_bytes(b"corrupted")
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(sync_session(self.catalog, session)["updated"], 0)
        self.assertEqual(prepare_session(self.catalog, [row], reuse=True), session)
        self.assertEqual(work.read_bytes(), original)
        source.write_bytes(b"invalid source")
        with self.assertRaisesRegex(StudioError, "원본 파일"):
            prepare_session(self.catalog, [row], reuse=True)
        self.assertEqual(sync_session(self.catalog, session)["updated"], 0)

    def test_missing_executable_and_os_start_failure_are_logged(self):
        with self.assertRaisesRegex(StudioError, "찾을 수 없습니다"):
            launch(self.catalog, self.root / "없는.exe", self.root)
        log = Path(self.catalog.setting("annotator_last_log"))
        self.assertIn("exception", read_json(log / "실행.json"))
        exe = self.root / "작업.exe"
        exe.touch()
        with patch("qs1_studio.annotator.probe", return_value={"options": [], "version": "test"}):
            with patch("qs1_studio.annotator.psutil.Popen", side_effect=OSError("startup error detail")):
                with self.assertRaisesRegex(StudioError, "startup error detail"):
                    launch(self.catalog, exe, self.root)
        log = Path(self.catalog.setting("annotator_last_log"))
        self.assertIn("startup error detail", read_json(log / "실행.json")["exception"])

    def test_immediate_process_exit_never_marks_window_verified(self):
        log = self.root / "로그"
        log.mkdir()
        write_json(log / "실행.json", {"pid": 9})
        (log / "stderr.log").write_text("DLL error detail", encoding="utf-8")
        process = Mock()
        process.poll.return_value = 1
        monitored = AnnotationProcess(process, log, 0)
        state, reason = monitored.poll()
        self.assertEqual(state, "exit")
        self.assertIn("DLL error detail", reason)
        self.assertFalse(monitored.window)
        self.assertEqual(read_json(log / "실행.json")["exit_code"], 1)

    def test_same_named_bmp_files_bind_to_distinct_images_and_valid_labels(self):
        first, second = self.bmp("첫 폴더", 40), self.bmp("둘째 폴더", 80)
        original = digest(self.catalog.original(first))
        session = prepare_session(self.catalog, [first, second])
        entries = read_json(session / "session.json")["images"]
        self.assertNotEqual(entries[0]["file"], entries[1]["file"])
        self.assertEqual(sync_session(self.catalog, session)["pending"], 2)
        self.write_boxes(session, entries[0], parent=entries[1]["file"])
        report = sync_session(self.catalog, session)
        self.assertEqual((report["updated"], report["invalid"], report["pending"]), (0, 1, 1))
        self.assertIn("이미지 파일명", report["errors"][0])
        self.write_boxes(session, entries[0], classes=("표면 결함", "이물"))
        result = sync_session(self.catalog, session)
        self.assertEqual((result["updated"], result["complete"], result["pending"], result["invalid"]), (1, 1, 1, 0))
        self.assertEqual(digest(self.catalog.original(first)), original)
        a, b = self.catalog.images()
        self.assertEqual(label_classes(a, self.catalog.classes()), ["이물", "표면 결함"])
        self.assertEqual(annotation_status(b), "라벨링 필요")
        self.assertEqual(sync_session(self.catalog, session)["updated"], 0)
        seeded = prepare_session(self.catalog, [a])
        self.assertEqual(len(list((seeded / "작업 이미지").glob("*.json"))), 1)
        self.assertEqual(sync_session(self.catalog, seeded)["updated"], 0)

    def test_stale_or_unsupported_annotation_does_not_replace_valid_label(self):
        row = self.bmp("촬영", 60)
        old = prepare_session(self.catalog, [row])
        recent = prepare_session(self.catalog, [row])
        e1 = read_json(old / "session.json")["images"][0]
        e2 = read_json(recent / "session.json")["images"][0]
        self.write_boxes(recent, e2)
        self.assertEqual(sync_session(self.catalog, recent)["updated"], 1)
        label = self.catalog.images()[0]["label"]
        self.write_boxes(old, e1, classes=("이물",))
        report = sync_session(self.catalog, old)
        self.assertIn("다른 작업", report["errors"][0])
        self.assertEqual(self.catalog.images()[0]["label"], label)
        self.assertEqual(annotation_status(self.catalog.images()[0]), "불량 라벨링 완료")
        self.write_boxes(recent, e2, shape="polygon")
        self.assertEqual(sync_session(self.catalog, recent)["invalid"], 1)
        self.assertEqual(self.catalog.images()[0]["label"], label)

    def test_unmatched_and_invalid_external_yolo_reports_filename(self):
        self.bmp("촬영", 60)
        source = self.root / "txt"
        source.mkdir()
        (source / "같은 파일.txt").write_text("7 0.5 0.5 0.4 0.4", encoding="utf-8")
        (source / "없는 이미지.txt").write_text("0 0.5 0.5 0.4 0.4", encoding="utf-8")
        result = import_labels(self.catalog, source, "yolo")
        self.assertEqual(result["updated"], 0)
        self.assertTrue(any("없는 이미지.txt" in error for error in result["errors"]))
        self.assertEqual(annotation_status(self.catalog.images()[0]), "라벨 오류")

    def test_bulk_metadata_patch_and_verified_quality_are_independent(self):
        a, b = self.bmp("한 장", 40), self.bmp("다른 장", 80)
        ids = [a["id"], b["id"]]
        self.catalog.patch_images(ids, {"category": "good", "position": ""})
        changed = self.catalog.images()
        self.assertEqual([x["product"] for x in changed], [a["product"], b["product"]])
        self.assertEqual([x["capture_group"] for x in changed], [a["capture_group"], b["capture_group"]])
        self.assertTrue(all(row["category"] == "good" and row["position"] == "" for row in changed))
        self.assertEqual(self.catalog.annotation_totals()["pending"], 2)
        self.catalog.verify_background(ids)
        self.assertEqual(self.catalog.annotation_totals()["normal"], 2)
        self.catalog.patch_images([a["id"]], {"category": "bad"})
        self.assertIsNone(self.catalog.images()[0]["label"])
        self.assertEqual(self.catalog.images()[1]["label"], "")

    def test_dataset_readiness_blocks_implicit_background_and_empty_defect(self):
        a, b = self.bmp("결함", 40), self.bmp("양품", 80, "good")
        self.catalog.set_labels({a["id"]: ""})
        ready, report = dataset_readiness(self.catalog.images(), self.catalog.classes(), comparison=True)
        self.assertFalse(ready)
        self.assertEqual(len(report["excluded"]), 2)
        with self.assertRaisesRegex(StudioError, "양품 확인"):
            build_dataset(self.catalog)
        self.catalog.verify_background([b["id"]])
        self.catalog.set_labels({a["id"]: "0 .5 .5 .4 .4\n"})
        ready, report = dataset_readiness(self.catalog.images(), self.catalog.classes(), comparison=True)
        self.assertEqual(len(ready), 2)
        self.assertFalse(report["excluded"])

    def test_migration_creates_database_backup_preserving_models_and_labels(self):
        image = self.bmp("이미지", 40)
        weight = self.root / "운영.pt"
        weight.write_bytes(b"existing production")
        model_id = self.catalog.register_model(weight, "계속 운영", "yolo26n")
        self.catalog.set("production", model_id)
        self.catalog.set_labels({image["id"]: "0 .5 .5 .4 .4\n"})
        with self.catalog.db() as db:
            db.execute("ALTER TABLE images DROP COLUMN label_error")
        migrated = Catalog(self.catalog.root)
        backup, = (self.catalog.root / "백업").glob("*.sqlite3")
        with closing(sqlite3.connect(backup)) as saved:
            self.assertNotIn("label_error", [row[1] for row in saved.execute("PRAGMA table_info(images)")])
            self.assertEqual(saved.execute("SELECT sha FROM models WHERE id=?", (model_id,)).fetchone()[0], digest(weight))
        self.assertEqual(migrated.setting("production"), model_id)
        self.assertEqual(migrated.images()[0]["label"], "0 .5 .5 .4 .4\n")
