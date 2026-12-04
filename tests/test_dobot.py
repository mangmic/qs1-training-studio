"""Exercise command recipes, camera fixtures, native Qt and real loopback TCP."""

from copy import deepcopy
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import psutil
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QPushButton

from qs1_studio.core import StudioError, digest
from qs1_studio.dobot_commands import BACK, COMMANDS, HOST, PORT, SEQUENCE, TOP
from qs1_studio.dobot_server import DobotInspector, DobotServer, OpenCVCamera
from qs1_studio.fixed_roi import export_fixed, import_fixed, match_regions, new_recipe, register_reference, validate_fixed
from qs1_studio.inspection import approve
from qs1_studio.marking import MarkPolicy
from qs1_studio.marking_data import marking_plan
from qs1_studio.review_status import INCOMPLETE, NOT_APPLICABLE, ReviewPolicy
from qs1_studio.store import Catalog
from qs1_studio.ui import STYLE, StudioWindow
from qs1_studio.ui_roi_recipes import DobotServerDialog, FixedRecipeEditor
from qs1_studio.view_recipes import get_view_recipe, save_view_recipe
from tests import test_marking as fixtures


PRESENCE = [4, 6, 50, 56]
MARKING = [5, 78, 49, 122]
CUSTOM = [90, 83, 125, 122]


def encode(frame):
    return cv2.imencode(".bmp", frame)[1].tobytes()


def fill(frame, roi, value):
    x, y, right, bottom = roi
    frame[y:bottom, x:right] = value


def fixture(catalog):
    config = new_recipe("QS1", dobot=True)
    normal, empty = {}, {}
    for index, (view, entry) in enumerate(zip(config["views"], config["captures"])):
        command = view["id"]
        normal[command] = frame = np.full((128, 128, 3), 75 + index, np.uint8)
        appearance = [58 + 2*index, 13, 114 + index, 69]
        fill(frame, appearance, 20 + index)
        fill(frame, MARKING, 210)
        columns = np.where(np.arange(46) % 12 < 6, 210, 155).astype(np.uint8)
        fill(frame, PRESENCE, columns[None, :, None])
        view["reference"], view["size"] = register_reference(catalog, encode(frame))
        regions = [{"id": f"{command}-appearance", "task": "appearance", "name": "외관", "roi": appearance}]
        if command not in TOP:
            regions.append({"id": "mark", "task": "marking", "name": "마킹", "roi": MARKING})
        if command in BACK:
            blank = empty[command] = frame.copy()
            fill(blank, PRESENCE, (columns-130)[None, :, None])
            view["empty_reference"], _ = register_reference(catalog, encode(blank))
            regions.append({"id": "presence", "task": "presence", "name": "제품 유무", "roi": PRESENCE})
        if command == "left_front":
            regions.append({"id": "custom", "task": "custom", "name": "별도 외관 영역", "roi": CUSTOM})
        entry["regions"] = regions
    config["approved"] = True
    return config, normal, empty


class DobotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="QS1 Dobot 명령 ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.catalog = Catalog(self.root / "자료")
        self.config, self.normal, self.empty = fixture(self.catalog)
        self.recipe = save_view_recipe(self.catalog, self.config)
        self.calls, self.marked, self.captured = [], [], []

    def appearance(self, crop):
        pixel = int(crop[0, 0, 0])
        self.calls.append((crop.shape, pixel))
        return {"status": "NG" if pixel >= 245 else "OK", "reasons": ["시험 외관 결함"] if pixel >= 245 else []}

    def marking(self, crop):
        self.marked.append(crop.shape)
        return {"status": "OK" if crop.mean() > 100 else "NG", "reasons": []}

    def serve(self, capture=None, *, lines=False, inspector=None):
        if capture is None:
            def capture(command, size):
                self.captured.append((command, tuple(size)))
                return self.normal[command]

        inspector = inspector or DobotInspector(self.catalog, self.recipe, self.appearance, self.marking)
        server = DobotServer(inspector, capture, ("127.0.0.1", 0), io_timeout=.65, line_replies=lines)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .03})
        thread.start()

        def stop():
            server.shutdown()
            thread.join(3)
            server.server_close()

        self.addCleanup(stop)
        return server

    def connect(self, server):
        return socket.create_connection(server.server_address, timeout=4)

    def sequence(self, server, expected):
        with self.connect(server) as connection:
            for command, result in zip(COMMANDS, expected, strict=True):
                connection.sendall(command.encode("ascii"))
                # TCP can split a reply arbitrarily, including the four-byte PASS.
                received = bytearray()
                while len(received) < len(result):
                    part = connection.recv(len(result) - len(received))
                    self.assertTrue(part, command)
                    received.extend(part)
                self.assertEqual(received, result.encode("ascii"), command)
            connection.settimeout(.1)
            with self.assertRaises(TimeoutError):
                connection.recv(1)

    def test_independent_regions_and_reference_export_legacy_retention(self):
        self.assertEqual((HOST, PORT), ("192.168.5.123", 6001))
        self.assertEqual({entry["view"]: entry["slot"] for entry in validate_fixed(self.config, self.catalog)},
                         {command: slot for command, (slot, _) in COMMANDS.items()})
        source = self.root / "한글 상면.bmp"
        source.write_bytes(encode(self.normal["left_top"]))
        self.assertTrue(self.catalog.import_image(source, "bad", "QS1", "left_top"))
        image, = self.catalog.images()
        self.catalog.set_labels({image["id"]: "0 .70 .32 .1 .1"})
        before = self.catalog.images()[0]
        self.assertEqual({region["task"] for region in match_regions(self.config, before)}, {"appearance"})
        with self.assertRaisesRegex(StudioError, "촬영 ID 미지정"):
            match_regions(self.config, {**before, "position": "상면", "capture_id": ""})
        legacy = fixtures_legacy(self.catalog)
        self.assertNotIn("sequence", get_view_recipe(self.catalog, legacy))
        self.assertEqual([task.state for task in ReviewPolicy(self.catalog).assess(before)][1:],
                         [NOT_APPLICABLE, NOT_APPLICABLE])
        back = {**before, "capture_id": "right_back"}
        self.assertEqual(ReviewPolicy(self.catalog).assess(back)[2].state, INCOMPLETE)
        report = marking_plan(self.catalog, "QS1", MarkPolicy(), recipe_id=self.recipe, scope="manual",
                              image_ids={image["id"]})[0]
        self.assertEqual(report["excluded"][0]["reason"], "이 명령은 마킹 검사 대상이 아닙니다.")
        target = self.root / "Dobot 레시피.json"
        export_fixed(self.catalog, self.recipe, target)
        other = Catalog(self.root / "가져오기")
        imported = import_fixed(other, target)
        copy = get_view_recipe(other, imported)
        self.assertEqual(copy, get_view_recipe(self.catalog, self.recipe))
        self.assertEqual(self.catalog.images()[0], before)
        self.assertEqual(digest(source), digest(self.catalog.original(before)))
        self.assertIn("views", get_view_recipe(Catalog(self.catalog.root), legacy))

    def test_recipe_rejects_additional_slot_and_forbidden_tasks(self):
        for index, task in ((1, "marking"), (4, "presence")):
            edited = deepcopy(self.config)
            edited["captures"][index]["regions"].append({"id": "invalid", "task": task, "name": "금지", "roi": PRESENCE})
            with self.assertRaisesRegex(StudioError, "사용할 수 없는"):
                validate_fixed(edited)
        edited = deepcopy(self.config)
        edited["captures"][0]["slot"] = 2
        with self.assertRaisesRegex(StudioError, "제품 슬롯 한 개"):
            validate_fixed(edited)
        edited = deepcopy(self.config)
        edited["views"][0].pop("empty_reference")
        with self.assertRaisesRegex(StudioError, "빈 기준 이미지"):
            validate_fixed(edited)
        flat = np.full((128, 128, 3), 50, np.uint8)
        edited["views"][0]["empty_reference"], _ = register_reference(self.catalog, encode(flat))
        with self.assertRaisesRegex(StudioError, "ROI 차이가"):
            DobotInspector(self.catalog, save_view_recipe(self.catalog, edited), self.appearance, self.marking)

    def test_tcp_normal_defective_and_each_absence_in_complete_sequences(self):
        frames = self.normal.copy()

        def capture(command, size):
            self.captured.append(command)
            self.assertEqual(size, [128, 128])
            return frames[command]

        server = self.serve(capture)
        self.sequence(server, ["OK"] * 8)
        self.assertEqual(self.captured, list(COMMANDS))
        self.assertEqual(len(self.marked), 6)
        self.assertEqual([pixel for _, pixel in self.calls if 20 <= pixel < 28], list(range(20, 28)))
        self.assertEqual(len(self.calls), 9)  # Includes the independently cropped custom region.

        frames["left_front"] = self.normal["left_front"].copy()
        fill(frames["left_front"], CUSTOM, 250)
        frames["right_bottom"] = self.normal["right_bottom"].copy()
        fill(frames["right_bottom"], MARKING, 0)
        self.sequence(server, ["OK", "OK", "OK", "OK", "NG", "OK", "OK", "NG"])
        for absent in ({1}, {2}, {1, 2}):
            with self.subTest(absent=absent):
                frames.update(self.normal)
                frames.update({command: self.empty[command] for command in BACK if COMMANDS[command][0] in absent})
                self.captured.clear()
                expected = ["OK" if slot not in absent else ("PASS" if command in BACK else "NG")
                            for command, (slot, _) in COMMANDS.items()]
                self.sequence(server, expected)
                self.assertEqual(self.captured, [command for command, (slot, _) in COMMANDS.items()
                                                 if command in BACK or slot not in absent])
        server = self.serve(capture, lines=True)
        frames["left_back"] = self.empty["left_back"]
        for command, expected in (("left_back", b"PASS\n"), ("left_top", b"NG\n")):
            with self.connect(server) as connection, connection.makefile("rb") as reply:
                connection.sendall(command.encode("ascii"))
                self.assertEqual(reply.readline(), expected)
        frames["left_back"] = self.normal["left_back"]
        for command in ("left_back", "left_top"):
            with self.connect(server) as connection, connection.makefile("rb") as reply:
                connection.sendall(command.encode("ascii"))
                self.assertEqual(reply.readline(), b"OK\n")

    def test_tcp_framing_timeouts_disconnect_recovery_and_camera_error(self):
        def capture(command, _):
            self.captured.append(command)
            if command == "right_back":
                raise OSError("카메라 연결 실패")
            if command == "right_top":
                return self.normal[command][:40]
            if command == "left_back":
                frame = self.normal[command].copy()
                fill(frame, PRESENCE, 105)
                return frame
            return self.normal[command]

        server = self.serve(capture, lines=True)
        with self.assertLogs(level="WARNING") as failures:
            with self.connect(server) as connection, connection.makefile("rb") as reply:
                connection.sendall(b"left_")
                connection.sendall(b"back\x00left_top\r\nright_back\nright_top\nleft_front\n")
                self.assertEqual([reply.readline() for _ in range(5)], [b"NG\n", b"OK\n", b"NG\n", b"NG\n", b"OK\n"])
        self.assertIn("right_back → NG · 카메라 연결 실패", "\n".join(failures.output))
        self.assertIn("right_top → NG", "\n".join(failures.output))
        calls = self.captured.copy()
        with self.assertLogs(level="WARNING"):
            for invalid in (b"LEFT_BACK\n", b"left_back_extra\r\n", b"right_bo", bytes([255]) * 2048):
                with self.connect(server) as connection, connection.makefile("rb") as reply:
                    connection.sendall(invalid)
                    self.assertEqual(reply.readline(), b"NG\n")
        self.assertEqual(self.captured, calls)
        with self.connect(server) as connection, connection.makefile("rb") as reply:
            connection.sendall(b"left_to")
            connection.shutdown(socket.SHUT_WR)
            self.assertEqual(reply.readline(), b"NG\n")
        with self.connect(server):
            pass
        with self.connect(server) as connection, connection.makefile("rb") as reply:
            sleep(.8)  # An idle robot connection can remain open between cycles.
            connection.sendall(b"right_front")
            self.assertEqual(reply.readline(), b"OK\n")
        with self.assertRaises(OSError):
            DobotServer(server.inspector, capture, server.server_address)

    def test_camera_requests_a_new_frame_and_times_out_when_stream_stalls(self):
        class Capture:
            def __init__(self):
                self.size = [0, 0]
                self.number = 0
                self.release_read = Event()
                self.release_read.set()
                self.blocked = Event()
                self.closed = False

            def isOpened(self):
                return True

            def set(self, prop, value):
                if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
                    dimension = 0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 1
                    self.size[dimension] = value

            def read(self):
                if not self.release_read.is_set():
                    self.blocked.set()
                if not self.release_read.wait(.5):
                    return False, None
                sleep(.015)
                self.number += 1
                return True, np.full((self.size[1], self.size[0], 3), self.number % 255, np.uint8)

            def release(self):
                self.closed = True

        source = Capture()
        with patch("qs1_studio.dobot_server.cv2.VideoCapture", return_value=source):
            camera = OpenCVCamera(0, frame_timeout=.15)
            try:
                first = camera("left_back", (40, 30))
                second = camera("left_top", (40, 30))
                self.assertGreater(second[0, 0, 0], first[0, 0, 0])
                self.assertEqual(camera("right_back", (45, 36)).shape, (36, 45, 3))
                source.release_read.clear()
                self.assertTrue(source.blocked.wait(1))
                with self.assertRaisesRegex(StudioError, "새 검사 영상"):
                    camera("right_top", (45, 36))
            finally:
                source.release_read.set()
                camera.close()
            self.assertTrue(source.closed)

    def test_tcp_with_catalog_approved_onnx_models(self):
        app = fixtures.MarkingTests.register(self, "외관")
        mark = fixtures.MarkingTests.register(self, "마킹", marking=True)
        for identifier in (app, mark):
            approve(self.catalog, identifier)
        inspector = DobotInspector.from_models(self.catalog, self.recipe, app, mark)
        self.sequence(self.serve(inspector=inspector), ["OK"] * 8)
        missing = self.normal["left_front"].copy()
        fill(missing, MARKING, 0)
        self.assertEqual(inspector.inspect("left_front", missing)["status"], "NG")
        self.assertEqual(inspector.inspect("left_back", self.empty["left_back"])["status"], "PASS")
        with self.assertRaisesRegex(StudioError, "승인된 마킹 모델"):
            DobotInspector.from_models(self.catalog, self.recipe, app)

    def test_server_process_stops_with_idle_robot_connection(self):
        app = fixtures.MarkingTests.register(self, "외관")
        mark = fixtures.MarkingTests.register(self, "마킹", marking=True)
        for identifier in (app, mark):
            approve(self.catalog, identifier)
        program = ("from unittest.mock import Mock, patch\n"
                   "from qs1_studio import dobot_server\n"
                   "with patch.object(dobot_server, 'OpenCVCamera', return_value=Mock(return_value=None)):\n"
                   "    raise SystemExit(dobot_server.main())\n")
        log = self.root / "서버 프로세스.log"
        with log.open("wb") as sink:
            worker = subprocess.Popen([sys.executable, "-c", program, "--catalog", str(self.catalog.root),
                                       "--recipe", self.recipe, "--appearance-model", app, "--marking-model", mark,
                                       "--host", "127.0.0.1", "--port", "0", "--stdio-control"], stdin=subprocess.PIPE,
                                      stdout=sink, stderr=sink,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = monotonic() + 15
            while monotonic() < deadline and worker.poll() is None:
                match = re.search(rb"127\.0\.0\.1:(\d+)", log.read_bytes())
                if match:
                    break
                sleep(.05)
            else:
                self.fail(log.read_text(encoding="utf-8", errors="replace"))
            with socket.create_connection(("127.0.0.1", int(match[1])), timeout=4) as idle:
                idle.sendall(b"left_top")
                self.assertEqual(idle.makefile("rb").read(2), b"NG")
                worker.stdin.write(b"STOP\n")
                worker.stdin.close()
                self.assertEqual(worker.wait(timeout=7), 0)
                self.assertEqual(idle.recv(1), b"")
        finally:
            if worker.stdin and not worker.stdin.closed:
                worker.stdin.close()
            if worker.poll() is None:
                for child in psutil.Process(worker.pid).children(recursive=True)[::-1]:
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        continue
                worker.kill()
                worker.wait(timeout=5)


def fixtures_legacy(catalog):
    from tests.test_fixed_roi import fixture_recipe

    return save_view_recipe(catalog, fixture_recipe(catalog))


class DobotGuiTests(unittest.TestCase):
    def test_windows_command_editor_single_slot_and_korean_server_controls(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix="QS1 명령 GUI ") as directory:
            root = Path(directory)
            with patch.object(StudioWindow, "poll_gpu"):
                window = StudioWindow(root / "자료")
            window.setStyleSheet(STYLE)
            window.show()
            window.nav.setCurrentItem(window.nav.findItems("ROI 레시피 관리", Qt.MatchExactly)[0])
            QTest.qWait(80)
            errors = []
            window.show_error = errors.append
            config, normal, empty = fixture(window.catalog)
            present = root / "제품 있음.bmp"
            blank = root / "빈 그리퍼.bmp"
            present.write_bytes(encode(normal["left_back"]))
            blank.write_bytes(encode(empty["left_back"]))

            def click(parent, title):
                button = next(item for item in parent.findChildren(QPushButton) if item.text() == title and item.isVisible())
                QTest.mouseClick(button, Qt.LeftButton)

            def edit():
                dialog = app.activeModalWidget()
                try:
                    self.assertIsInstance(dialog, FixedRecipeEditor)
                    self.assertEqual([dialog.direction.itemData(i) for i in range(8)], list(COMMANDS))
                    self.assertFalse(dialog.slot.isEnabled())
                    self.assertEqual(dialog.slot.currentData(), 1)
                    self.assertTrue(dialog.capture.isReadOnly())
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(present), "")):
                        click(dialog, "기준 이미지 등록")
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(blank), "")):
                        click(dialog, "빈 그리퍼 기준 이미지 등록")
                    self.assertIn("빈 그리퍼 기준 등록됨", dialog.reference.text())
                    dialog.direction.setCurrentIndex(1)
                    self.assertFalse(dialog.empty_reference.isVisible())
                    self.assertNotIn("등록됨", dialog.reference.text())
                    with patch.object(QInputDialog, "getItem", return_value=("", False)) as choose:
                        dialog.region_details()
                    self.assertNotIn("레이저 마킹 검사", choose.call_args.args[3])
                    self.assertNotIn("제품 유무 검사", choose.call_args.args[3])
                    dialog.direction.setCurrentIndex(2)
                    self.assertEqual(dialog.slot.currentData(), 2)
                    click(dialog, "새 버전 저장")
                except Exception as exc:
                    errors.append(exc)
                    dialog.reject()

            try:
                QTimer.singleShot(80, edit)
                click(window, "새 Dobot 레시피")
                self.assertFalse(errors)
                draft = get_view_recipe(window.catalog, window.roi_versions.currentData())
                self.assertEqual((draft["sequence"], len(draft["captures"])), (SEQUENCE, 8))
                self.assertEqual(draft["views"][0]["empty_reference"], digest(blank))
                approved = save_view_recipe(window.catalog, config)
                window.refresh_fixed_versions(approved)

                def check_server():
                    dialog = app.activeModalWidget()
                    try:
                        self.assertIsInstance(dialog, DobotServerDialog)
                        self.assertEqual(dialog.windowTitle(), "Dobot TCP 검사 서버")
                        self.assertFalse(dialog.start_button.isEnabled())
                    except Exception as exc:
                        errors.append(exc)
                    finally:
                        if dialog:
                            dialog.reject()

                QTimer.singleShot(80, check_server)
                click(window, "Dobot TCP 검사 서버")
                self.assertFalse(errors)
                print(f"Qt GUI platform: {app.platformName()} · 8 commands · single slot")
            finally:
                window.close()


if __name__ == "__main__":
    unittest.main()
