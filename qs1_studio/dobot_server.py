"""Command-based QS1 inspection and TCP adapter for the unchanged Dobot client."""

import argparse
import logging
import os
import socketserver
import sys
from threading import Condition, Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np

from .core import StudioError, image_load
from .dobot_commands import BACK, COMMANDS, HOST, PORT, SEQUENCE
from .fixed_roi import reference_path, validate_fixed
from .geometry import crop_image
from .inspection import OnnxDetector, inspect
from .marking import MarkPolicy, inspect_mark
from .view_recipes import get_view_recipe


class PresenceReference:
    """Confirm presence only when a live crop is close to a calibrated reference."""

    def __init__(self, present, empty):
        self.present = self.signature(present)
        self.empty = self.signature(empty)
        separation = self.distance(self.present, self.empty)
        if self.contrast(self.empty) < .025 or self.contrast(self.present) < .025 or separation < .06:
            raise StudioError("제품이 있는 영상과 빈 그리퍼 영상의 제품 유무 ROI 차이가 너무 작습니다.")
        self.limit = min(.05, separation / 4)

    @staticmethod
    def signature(image):
        return cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    @staticmethod
    def distance(left, right):
        return float(np.mean(np.abs(left - right)))

    @staticmethod
    def contrast(signature):
        return float(np.std(signature, axis=(0, 1)).mean())

    def __call__(self, crop):
        signature = self.signature(crop)
        if self.contrast(signature) < .015:
            return "unknown"
        if self.distance(signature, self.empty) <= self.limit:
            return "absent"
        if self.distance(signature, self.present) <= self.limit:
            return "present"
        return "unknown"


class DobotInspector:
    """Run exactly one gripper's configured regions for each command."""

    def __init__(self, catalog, recipe_id, appearance, marking=None):
        recipe = get_view_recipe(catalog, recipe_id)
        if recipe.get("sequence") != SEQUENCE or not recipe.get("approved"):
            raise StudioError("승인된 Dobot 명령별 ROI 레시피를 선택해 주세요.")
        self.entries = {entry["view"]: entry["regions"] for entry in validate_fixed(recipe, catalog)}
        self.views = {view["id"]: view for view in recipe["views"]}
        if not callable(appearance) or marking is not None and not callable(marking):
            raise StudioError("검사 모델이 유효하지 않습니다.")
        self.appearance, self.marking = appearance, marking
        if marking is None and any(region["task"] == "marking" for regions in self.entries.values() for region in regions):
            raise StudioError("마킹 ROI가 설정되어 있습니다. 승인된 마킹 모델을 선택해 주세요.")
        self.presence = {}
        for command in BACK:
            view = self.views[command]
            roi = next(region["roi"] for region in self.entries[command] if region["task"] == "presence")
            crops = [crop_image(image_load(reference_path(catalog, view[field])), roi, view["size"])
                     for field in ("reference", "empty_reference")]
            try:
                self.presence[command] = PresenceReference(*crops)
            except StudioError as exc:
                raise StudioError(f"{command} · {exc}") from exc

    @classmethod
    def from_models(cls, catalog, recipe_id, appearance_id, marking_id=None):
        from .marking_eval import appearance_context
        from .recipes import approved_mark

        recipe = get_view_recipe(catalog, recipe_id)
        if recipe.get("sequence") != SEQUENCE or not recipe.get("approved"):
            raise StudioError("승인된 Dobot 명령별 ROI 레시피를 선택해 주세요.")
        rules, config, _ = appearance_context(catalog, appearance_id)
        detector = OnnxDetector(config["path"], config["classes"], config["imgsz"])
        appearance_sha = config["sha"]
        marking = None
        if marking_id:
            report, config = approved_mark(catalog, marking_id)
            spec = report["spec"]
            product = recipe["product"]
            if spec["product"].strip().casefold() != product.casefold():
                raise StudioError("마킹 모델의 승인 제품과 Dobot 레시피 제품이 다릅니다.")
            if spec.get("appearance") and (spec["appearance"] != appearance_id or spec["appearance_sha"] != appearance_sha):
                raise StudioError("마킹 모델의 통합 시험에 사용한 외관 모델을 지정해 주세요.")
            policy = MarkPolicy.from_config(spec["policy"], product, legacy=True)
            mark_detector = OnnxDetector(config["path"], config["classes"], config["imgsz"])

            def marking(frame):
                return inspect_mark(mark_detector, frame, policy, product)

        return cls(catalog, recipe_id, lambda frame: inspect(detector, frame, rules), marking)

    def inspect(self, command, frame):
        if command not in self.entries:
            raise StudioError("지원하지 않는 Dobot 검사 명령입니다.")
        regions = self.entries[command]
        size = self.views[command]["size"]
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != (size[1], size[0], 3):
            raise StudioError("카메라의 BGR 영상 또는 원본 해상도가 검사 설정과 다릅니다.")
        if not frame.any() or np.all(frame == 255):
            raise StudioError("카메라 영상 전체가 검정 또는 흰색입니다.")
        presence = self.presence.get(command)
        if presence is not None:
            region = next(region for region in regions if region["task"] == "presence")
            status = presence(crop_image(frame, region["roi"], size))
            if status == "absent":
                return {"status": "PASS", "presence": status, "checks": [], "reasons": ["빈 그리퍼 확인"]}
            if status != "present":
                return {"status": "NG", "presence": status, "checks": [], "reasons": ["제품 유무 판정 불확실"]}
        checks = []
        for region in regions:
            task = region["task"]
            if task == "presence":
                continue
            run = self.marking if task == "marking" else self.appearance
            result = run(crop_image(frame, region["roi"], size))
            checks.append({**result, "region": region["id"], "name": region["name"], "task": task, "roi": region["roi"]})
        return {"status": "OK" if all(result.get("status") == "OK" for result in checks) else "NG",
                "presence": "present" if presence is not None else "not_applicable", "checks": checks,
                "reasons": [reason for result in checks for reason in result.get("reasons", [])]}


class OpenCVCamera:
    """Drain the stream continuously and serve a frame read after the command."""

    def __init__(self, index, *, frame_timeout=3.):
        self.condition = Condition()
        self.opened = None
        self.stopping = False
        self.requested_size = None
        self.latest = None
        self.frame_timeout = frame_timeout
        self.worker = Thread(target=self.read_frames, args=(index,), daemon=True)
        self.worker.start()
        with self.condition:
            self.condition.wait_for(lambda: self.opened is not None, timeout=8.)
        if not self.opened:
            self.close()
            raise StudioError(f"카메라 {index}번을 열 수 없습니다.")

    def read_frames(self, index):
        camera = None
        try:
            camera = cv2.VideoCapture(index)
            ready = camera.isOpened()
            if ready:
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            with self.condition:
                self.opened = ready
                self.condition.notify_all()
            if not ready:
                return
            applied_size = None
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopping or self.requested_size is not None)
                    if self.stopping:
                        return
                    size = self.requested_size
                if applied_size != size:
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
                    applied_size = size
                read_started = monotonic()
                success, frame = camera.read()
                with self.condition:
                    self.latest = (size, read_started, frame if success else None)
                    self.condition.notify_all()
                    if not success:
                        self.condition.wait(.08)
        except Exception:
            logging.exception("카메라 영상 읽기 실패")
            with self.condition:
                self.opened = False
                self.condition.notify_all()
        finally:
            if camera is not None:
                camera.release()

    def __call__(self, command, size):
        with self.condition:
            started = monotonic()
            self.requested_size = size = tuple(size)
            self.condition.notify_all()

            def new_frame():
                return self.latest is not None and self.latest[0] == size and self.latest[1] >= started

            self.condition.wait_for(lambda: new_frame() or not self.opened or self.stopping, timeout=self.frame_timeout)
            if new_frame() and self.latest[2] is not None and not self.stopping:
                return self.latest[2]
        raise StudioError(f"명령 이후 카메라에서 새 검사 영상을 받지 못했습니다. · {command}")

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.worker.join(timeout=1.)


WIRE_COMMANDS = {command.encode("ascii"): command for command in COMMANDS}
SEPARATORS = b"\r\n\x00 \t"


class DobotConnection(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(min(self.server.io_timeout, .5))
        pending = b""
        partial_since = None
        try:
            while not self.server.stopping.is_set():
                try:
                    data = self.request.recv(1024)
                except TimeoutError:
                    if partial_since is not None and monotonic() - partial_since >= self.server.io_timeout:
                        self.reply("NG")
                        return
                    continue
                if not data:
                    if pending:
                        self.reply("NG")
                    return
                pending = (pending + data).lstrip(SEPARATORS)
                while pending:
                    token = next((token for token in WIRE_COMMANDS if pending.startswith(token)), None)
                    if token is None and any(token.startswith(pending) for token in WIRE_COMMANDS):
                        break
                    tail = pending[len(token):] if token else b""
                    if token is None or (tail and tail[0] not in SEPARATORS and
                            not any(candidate.startswith(tail) or tail.startswith(candidate) for candidate in WIRE_COMMANDS)):
                        logging.warning("알 수 없는 TCP 검사 명령 · %r", pending[:64])
                        self.reply("NG")
                        return
                    self.reply(self.server.execute(WIRE_COMMANDS[token], self.client_address[0]))
                    pending = tail.lstrip(SEPARATORS)
                partial_since = monotonic() if pending else None
        except OSError as exc:
            logging.info("Dobot TCP 연결 종료 · %s", exc)

    def reply(self, status):
        self.request.sendall(status.encode("ascii") + self.server.reply_end)


class DobotServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = os.name != "nt"

    def __init__(self, inspector, capture, address=(HOST, PORT), *, io_timeout=30., line_replies=False):
        self.inspector, self.capture = inspector, capture
        self.io_timeout = io_timeout
        self.reply_end = b"\n" if line_replies else b""
        self.inspection_lock = Lock()
        self.absent_by_robot = {}
        self.stopping = Event()
        super().__init__(address, DobotConnection)

    def server_close(self):
        self.stopping.set()
        super().server_close()

    def execute(self, command, robot):
        slot, _ = COMMANDS[command]
        with self.inspection_lock:
            absent_slots = self.absent_by_robot.get(robot, set())
            if command == "left_back":
                absent_slots.clear()
            if command in BACK:
                absent_slots.discard(slot)
            try:
                if slot in absent_slots:
                    logging.info("%s → NG · 같은 주기에서 빈 그리퍼를 확인했습니다.", command)
                    return "NG"
                frame = self.capture(command, self.inspector.views[command]["size"])
                result = self.inspector.inspect(command, frame)
                status = result.get("status")
                if status == "PASS" and command in BACK and result.get("presence") == "absent":
                    absent_slots.add(slot)
                elif status != "OK":
                    status = "NG"
                logging.info("%s → %s · %s", command, status, " / ".join(result.get("reasons", [])))
                return status
            except (OSError, StudioError) as exc:
                logging.warning("%s → NG · %s", command, exc)
                return "NG"
            except Exception:
                logging.exception("%s → NG · 검사 처리 실패", command)
                return "NG"
            finally:
                if command == "right_bottom" or not absent_slots:
                    self.absent_by_robot.pop(robot, None)
                else:
                    self.absent_by_robot[robot] = absent_slots


def stop_on_parent_input(server):
    # EOF also stops the child if the Studio window or process disappears.
    for line in sys.stdin:
        if line.strip() == "STOP":
            break
    server.shutdown()


def main():
    from .store import Catalog

    parser = argparse.ArgumentParser(description="QS1 Dobot TCP 검사 서버")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--appearance-model", required=True)
    parser.add_argument("--marking-model")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--line-replies", action="store_true")
    parser.add_argument("--stdio-control", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    camera = None
    try:
        inspector = DobotInspector.from_models(Catalog(args.catalog), args.recipe, args.appearance_model, args.marking_model)
        camera = OpenCVCamera(args.camera)
        with DobotServer(inspector, camera, (args.host, args.port), line_replies=args.line_replies) as server:
            logging.info("Dobot TCP 서버 대기 중 · %s:%s", *server.server_address)
            if args.stdio_control:
                Thread(target=stop_on_parent_input, args=(server,), daemon=True).start()
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except Exception:
        logging.exception("Dobot TCP 서버를 시작할 수 없습니다.")
        return 1
    finally:
        if camera is not None:
            camera.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
