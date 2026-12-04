"""Probe and monitor the external Windows annotation application."""
import base64
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import psutil

from .core import StudioError, atomic_write, digest, read_json, write_json
from .store import now

PROJECT = Path(__file__).resolve().parent.parent
OPTION = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
VERSION = re.compile(r"\b\d+\.\d+\.\d+(?:[-+][\w.]+)?\b")
IMAGE_TITLE = re.compile(r"\[\d+\s*x\s*\d+\]", re.I)
IMAGE_PROGRESS = re.compile(r"\[(\d+)/(\d+)\]\s*$")
VERIFIED_411 = {
    27458034: "c3f04357163b11b6e4012d1a264bc71824f4e0514bc100b195a4901711ab2ee9",
    378279428: "b8c51b1f0117bdc639fd5bc0e9679b0541ea282f0a3de5ed91ab8136f9cdf4de",
}
VERIFIED_OPTIONS = ("--config", "--filename", "--labels", "--no-auto-update-check",
                    "--nodata", "--output", "--validatelabel", "--work-dir")


def executable(path):
    if not str(path or "").strip():
        raise StudioError("X-AnyLabeling 실행 파일이 설정되지 않았습니다. 환경 설정에서 자동 경로 탐색을 누르거나 실행 파일을 선택해 주세요.")
    path = Path(os.path.expandvars(str(path).strip().strip('"'))).expanduser().resolve()
    if path.suffix.casefold() != ".exe" or not path.is_file():
        raise StudioError(f"실행 파일 (.exe)을 찾을 수 없습니다. · {path}")
    if re.search(r"setup|installer|unins\d*", path.stem, re.I):
        raise StudioError(f"설치가 끝난 X-AnyLabeling 실행 파일을 선택해 주세요. · {path}")
    if path.name.lower() in {"python.exe", "pythonw.exe"} and path == Path(sys.executable).resolve():
        raise StudioError("X-AnyLabeling이 설치된 별도 환경의 Python 실행 파일을 선택해 주세요.")
    return path


def discover():
    matches = []
    commands = [shutil.which("xanylabeling.exe"), shutil.which("X-AnyLabeling.exe")]
    roots = [PROJECT / ".local" / "annotation-runtime", PROJECT / "dist", PROJECT / ".local",
             Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
             Path(os.environ.get("ProgramFiles", "C:/Program Files")),
             Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))]
    for root in roots:
        try:
            commands.extend(root.glob("*[Ll]abeling*.exe"))
            for directory in root.glob("*[Ll]abeling*"):
                if directory.is_dir():
                    commands.extend(directory.glob("*[Ll]abeling*.exe"))
                    commands.extend(directory.glob("Scripts/xanylabeling.exe"))
        except OSError:
            continue
    for value in filter(None, commands):
        try:
            match = executable(value)
        except (OSError, ValueError):
            continue
        if match not in matches:
            matches.append(match)
    return sorted(matches, key=lambda item: item.name.casefold() != "x-anylabeling.exe")


def base_command(path):
    path = executable(path)
    args = ["-m", "anylabeling.app"] if path.name.lower() in {"python.exe", "pythonw.exe"} else []
    return [str(path), *args]


def child_environment():
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("QT_", "QML", "_PYI"))
           and key.upper() not in {"PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"}}
    studio = Path(sys.prefix).resolve() if sys.prefix != sys.base_prefix else None
    if studio:
        key = next((k for k in env if k.upper() == "PATH"), "PATH")
        env[key] = os.pathsep.join(part for part in env.get(key, "").split(os.pathsep)
                                  if part and not Path(part.strip('"')).is_relative_to(studio))
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    return env


def decode(data):
    for encoding in ("utf-8", "cp949"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", errors="replace")


def probe_process(command):
    process = psutil.Popen(command, cwd=Path(command[0]).parent, env=child_environment(),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        out, err = process.communicate(timeout=25)
        return {"exit": process.returncode, "stdout": decode(out), "stderr": decode(err)}
    except subprocess.TimeoutExpired:
        for child in reversed(process.children(recursive=True)):
            try:
                child.kill()
            except psutil.Error:
                continue
        process.kill()
        process.communicate(timeout=5)
        return {"exit": None, "stdout": "", "stderr": "지원 옵션 확인이 25초 안에 끝나지 않았습니다."}


def probe(catalog, command, metadata, *, check_version=True):
    path = Path(command[0])
    st = path.stat()
    signature = [str(path), st.st_size, st.st_mtime_ns]
    cached = catalog.setting("annotator_capabilities", {})
    if cached.get("signature") == signature and "folder_option" in cached:
        metadata["capability_cache"] = True
        return cached
    expected = VERIFIED_411.get(st.st_size) if len(command) == 1 else None
    if expected and digest(path) == expected:
        metadata["capability_verified_sha256"] = expected
        result = {"signature": signature, "options": list(VERIFIED_OPTIONS),
                  "folder_option": True, "version": "4.1.1"}
        catalog.set("annotator_capabilities", result)
        return result
    help_result = probe_process([*command, "--help"])
    metadata["help"] = help_result
    output = help_result["stdout"] + "\n" + help_result["stderr"]
    options = sorted(set(OPTION.findall(output))) if help_result["exit"] == 0 else []
    if help_result["exit"] not in (0, None) and re.search(r"No module named|DLL load failed|ModuleNotFound", output, re.I):
        raise StudioError(f"X-AnyLabeling의 실행 환경에 필수 모듈 또는 DLL이 없습니다.\n{output.strip()[-1200:]}")
    version_result = None
    if check_version and help_result["exit"] == 0 and re.search(r"\bversion\s+show", output, re.I):
        version_result = probe_process([*command, "version"])
    elif check_version and "--version" in options:
        version_result = probe_process([*command, "--version"])
    if version_result:
        metadata["version_check"] = version_result
    version = VERSION.search(version_result["stdout"] if version_result else "")
    folder_help = re.search(r"(?m)^[ \t]+--filename\b[^\n]*(?:\n[ \t]{8,}(?![ \t-])[^\n]+)*", output)
    folder_option = bool("--filename" in options and folder_help
                         and re.search(r"directory|folder", folder_help.group(), re.I))
    result = {"signature": signature, "options": options, "folder_option": folder_option,
              "version": version.group() if version else "확인되지 않음"}
    if options:
        catalog.set("annotator_capabilities", result)
    return result


def launch_arguments(options, folder, config, classes, auto=True, *, active_image=None):
    args = []
    if "--work-dir" in options:
        args.extend(["--work-dir", str(config)])
    if "--no-auto-update-check" in options:
        args.append("--no-auto-update-check")
    if "--nodata" in options:
        args.append("--nodata")
    if "--labels" in options:
        args.extend(["--labels", str(classes)])
        if "--validatelabel" in options:
            args.extend(["--validatelabel", "exact"])
    manual = not (auto and "--filename" in options)
    if not manual:
        target = Path(active_image).resolve() if active_image else Path(folder).resolve()
        args.extend(["--filename", str(target)])
        if "--output" in options:
            args.extend(["--output", str(Path(folder).resolve())])
    return args, manual


@contextmanager
def launch_slot(catalog):
    if os.name != "nt":
        yield
        return
    import msvcrt

    with (catalog.root / "라벨링 실행 잠금").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise StudioError("다른 Studio에서 라벨링 프로그램을 준비 중입니다.") from exc
        try:
            active = catalog.setting("annotator_running", {})
            if active:
                try:
                    process = psutil.Process(active["pid"])
                    if abs(process.create_time() - active["created"]) < .01 and process.is_running():
                        raise StudioError("이 자료 폴더의 라벨링 프로그램이 이미 실행 중입니다. 기존 창을 확인해 주세요.")
                except psutil.NoSuchProcess:
                    pass
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def bmp_config(config, options, enabled):
    if "--work-dir" not in options or "--config" not in options:
        return None
    import yaml

    default = config / ".xanylabelingrc"
    if not default.exists():
        atomic_write(default, b"language: ko_KR\n")
    if not enabled:
        return None
    # 4.1.1 always saves custom models to .xanylabelingrc and reloads the
    # profile passed via --config.  Read and write the same file.
    preferences = yaml.safe_load(default.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(preferences, dict):
        raise StudioError("X-AnyLabeling 환경 설정 파일을 확인해 주세요.")
    if preferences.get("exif_scan_enabled") is not False:
        preferences["exif_scan_enabled"] = False
        atomic_write(default, yaml.safe_dump(preferences, allow_unicode=True).encode("utf-8"))
    return default


def launch(catalog, path, folder, *, auto=True, prepared=None, request_started=None, feedback=None, profile=False,
           bmp_only=False, active_image=None, active_image_id=None, source_image_path=None, collection=False):
    started = request_started if request_started is not None else perf_counter()
    record = catalog.root / "라벨링 로그" / (now()[:10] + "-" + uuid4().hex[:8])
    record.mkdir(parents=True)
    catalog.set("annotator_last_log", str(record))
    timing = {"workspace": prepared or {}}
    metadata = {"started": now(), "configured": str(path or ""), "image_folder": str(folder), "performance": timing}
    try:
        command = base_command(path)
        metadata.update(executable=command[0], cwd=str(Path(command[0]).parent))
        checking = perf_counter()
        if feedback:
            feedback("라벨링 프로그램 실행 중 · 지원 옵션 확인")
        capabilities = probe(catalog, command, metadata, check_version=False)
        timing["probe_s"] = perf_counter() - checking
        metadata["version"] = capabilities["version"]
        config = catalog.root / "X-AnyLabeling"
        config.mkdir(exist_ok=True)
        classes = config / "classes.txt"
        class_data = ("\n".join(catalog.annotation_classes()) + "\n").encode("utf-8")
        if not classes.is_file() or classes.read_bytes() != class_data:
            atomic_write(classes, class_data)
        # A persistent session may switch between different cache directories.
        # Let the verified annotator read and save each JSON beside its image.
        options = [flag for flag in capabilities["options"]
                   if flag != "--output" or capabilities["version"] != "4.1.1"]
        if collection and auto and not capabilities["folder_option"]:
            raise StudioError("선택한 이미지 목록을 열려면 폴더 열기를 지원하는 X-AnyLabeling이 필요합니다.")
        args, manual = launch_arguments(options, Path(folder).resolve(), config, classes,
                                        auto, active_image=None if collection else active_image)
        optimized = bmp_only and not manual and capabilities["version"] == "4.1.1"
        manual_profile = bmp_config(config, capabilities["options"], optimized)
        if manual_profile:
            args.extend(["--config", str(manual_profile)])
        metadata["bmp_exif_scan_skipped"] = bool(manual_profile)
        metadata["active_image_path"] = str(Path(active_image).resolve()) if active_image and not collection else ""
        metadata["active_image_id"] = None if collection else active_image_id
        metadata["source_image_path"] = str(Path(source_image_path).resolve()) if source_image_path else ""
        metadata.update(arguments=[*command[1:], *args], manual=manual, auto_requested=auto)
        with (record / "stdout.log").open("wb") as stdout, (record / "stderr.log").open("wb") as stderr:
            if feedback:
                feedback("라벨링 프로그램 실행 중")
            spawning = perf_counter()
            process = psutil.Popen([*command, *args], cwd=metadata["cwd"], env=child_environment(),
                                    stdout=stdout, stderr=stderr,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        metadata["pid"] = process.pid
        timing["process_create_s"] = perf_counter() - spawning
        timing["spawn_from_request_s"] = spawning - started
        if profile:
            timing["resource_sampling"] = True
    except (OSError, ValueError, subprocess.SubprocessError, psutil.Error) as exc:
        metadata["exception"] = str(exc)
        write_json(record / "실행.json", metadata)
        raise StudioError(f"X-AnyLabeling 실행 실패 · {exc}\n로그 · {record}") from exc
    write_json(record / "실행.json", metadata)
    return AnnotationProcess(process, record, spawning)


class AttachedProcess:
    """Small psutil-backed process handle for an X-AnyLabeling instance started elsewhere."""
    def __init__(self, process):
        self.process = process
        self.pid = process.pid

    def poll(self):
        try:
            return None if self.process.is_running() and self.process.status() != psutil.STATUS_ZOMBIE else 0
        except psutil.Error:
            return 0

    def children(self, recursive=False):
        return self.process.children(recursive=recursive)

    def create_time(self):
        return self.process.create_time()


def attach_running(catalog):
    """Reconnect to an already-running X-AnyLabeling window without spawning another process."""
    configured = str(catalog.setting("annotator", "") or "")
    expected_path = str(Path(configured).expanduser().resolve()) if configured else ""
    saved = catalog.setting("annotator_running", {}) or {}
    candidates = []
    if saved.get("pid"):
        try:
            process = psutil.Process(int(saved["pid"]))
            if not saved.get("created") or abs(process.create_time() - float(saved["created"])) < .1:
                candidates.append(process)
        except (psutil.Error, ValueError, TypeError):
            pass
    for process in psutil.process_iter(["name", "exe", "cmdline"]):
        if any(item.pid == process.pid for item in candidates):
            continue
        try:
            exe = str(Path(process.info.get("exe") or "").resolve()) if process.info.get("exe") else ""
            command = " ".join(process.info.get("cmdline") or [])
            matches = (expected_path and exe.casefold() == expected_path.casefold()) or (
                "anylabeling.app" in command.casefold() and
                (not expected_path or Path(configured).stem.casefold() in command.casefold()))
            if matches:
                candidates.append(process)
        except (psutil.Error, OSError, ValueError):
            continue
    for process in candidates:
        pids = {process.pid}
        try:
            pids.update(item.pid for item in process.children(recursive=True))
        except psutil.Error:
            pass
        title = visible_window(pids)
        if not title or "anylabeling" not in title.casefold():
            continue
        log = Path(catalog.setting("annotator_last_log", "") or "")
        try:
            metadata = read_json(log / "실행.json")
            valid_log = int(metadata.get("pid", -1)) == process.pid
        except (OSError, ValueError, TypeError):
            valid_log = False
        if not valid_log:
            log = catalog.root / "라벨링 로그" / (now()[:10] + "-attached-" + uuid4().hex[:8])
            log.mkdir(parents=True)
            metadata = {"started": now(), "pid": process.pid, "executable": expected_path,
                        "attached": True, "image_folder": "", "active_image_verified": False}
            write_json(log / "실행.json", metadata)
            catalog.set("annotator_last_log", str(log))
        attached = AnnotationProcess(AttachedProcess(process), log, perf_counter())
        attached.metadata["attached"] = True
        attached.window = title
        attached.first_image = bool(IMAGE_TITLE.search(title))
        catalog.set("annotator_running", {"pid": process.pid, "created": process.create_time()})
        return attached
    return None


def visible_window(pids, *, handle=False):
    if os.name != "nt":
        return ""
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    matches = []

    @callback
    def scan(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value in pids and user32.IsWindowVisible(hwnd) and not user32.IsHungAppWindow(hwnd):
            title = ctypes.create_unicode_buffer(768)
            cls = ctypes.create_unicode_buffer(128)
            user32.GetWindowTextW(hwnd, title, len(title))
            user32.GetClassNameW(hwnd, cls, len(cls))
            if "anylabeling" in title.value.lower() and cls.value != "#32770":
                matches.append((hwnd, title.value))
        return True

    user32.EnumWindows(scan, 0)
    if not matches:
        return None if handle else ""
    result = next((item for item in matches if IMAGE_TITLE.search(item[1])), matches[0])
    return result if handle else result[1]


def log_text(folder, limit=6000):
    folder = Path(folder)
    lines = [(folder / "실행.json").read_text(encoding="utf-8")]
    for title, filename in (("표준 출력", "stdout.log"), ("표준 오류", "stderr.log")):
        path = folder / filename
        if path.is_file():
            lines.append(f"{title}\n{tail(path, limit)}")
    return "\n\n".join(lines)


def tail(path, limit):
    if not path.is_file():
        return ""
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - limit))
        return decode(log.read())


def exit_reason(code):
    return {0xC0000135: "필수 DLL이 없습니다.", 0xC000007B: "실행 파일과 DLL의 아키텍처가 일치하지 않습니다.",
            0xC0000142: "DLL 초기화에 실패했습니다."}.get(code & 0xFFFFFFFF, f"종료 코드 {code}")


def window_command():
    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = Path(__file__).with_name("annotator_window.ps1").read_text(encoding="utf-8")
    return [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand",
            base64.b64encode(script.encode("utf-16-le")).decode("ascii")]


def window_environment(hwnd, *, active=None, count=0, preserve=False):
    return {**os.environ, "QS1_ANNOTATOR_WINDOW": str(hwnd), "QS1_ANNOTATOR_ACTIVE": str(active or ""),
            "QS1_ANNOTATOR_COUNT": str(count),
            "QS1_ANNOTATOR_PRESERVE": str(int(preserve)), "QS1_REPLACE_ON_KO": "덮어쓰기 (켜짐)",
            "QS1_REPLACE_OFF_KO": "덮어쓰기 (꺼짐)"}


def read_image_collection(hwnd, active, count):
    try:
        result = subprocess.run(window_command(), env=window_environment(hwnd, active=active, count=count),
                                capture_output=True, timeout=max(20, 8 + count / 5),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise StudioError(decode(result.stderr).strip())
        return [Path(path) for path in json.loads(decode(result.stdout))]
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        raise StudioError(f"X-AnyLabeling 이미지 목록을 확인하지 못했습니다. · {exc}") from exc


class AnnotationProcess:
    def __init__(self, process, log, started):
        self.process = process
        self.log = log
        self.started = started
        self.metadata = read_json(log / "실행.json")
        self.window = ""
        self.first_image = False
        self.warned = False
        self._sampled = started
        self._tracked = {}
        self._model_log_position = -1
        self._preserve_job = None
        self._preserve_until = 0

    def pids(self):
        try:
            return {self.process.pid, *(item.pid for item in self.process.children(recursive=True))}
        except psutil.Error:
            return {self.process.pid}

    def focus(self):
        if os.name != "nt" or not self.window:
            return False
        result = visible_window(self.pids(), handle=True)
        if not result:
            return False
        return self._activate_window(result[0], self.pids())

    @staticmethod
    def _activate_window(hwnd, pids):
        user32 = ctypes.windll.user32
        from ctypes import wintypes

        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindowAsync.restype = wintypes.BOOL
        user32.BringWindowToTop.argtypes = [wintypes.HWND]
        user32.BringWindowToTop.restype = wintypes.BOOL
        user32.SetActiveWindow.argtypes = [wintypes.HWND]
        user32.SetActiveWindow.restype = wintypes.HWND
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
        user32.AttachThreadInput.restype = wintypes.BOOL
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL

        if user32.IsIconic(hwnd):
            user32.ShowWindowAsync(hwnd, 9)
        owner = wintypes.DWORD()
        target_thread = user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        foreground = user32.GetForegroundWindow()
        foreground_thread = (user32.GetWindowThreadProcessId(foreground, None) if foreground else 0)
        if hasattr(user32, "AllowSetForegroundWindow"):
            user32.AllowSetForegroundWindow(owner.value)
        current_thread = kernel32.GetCurrentThreadId()
        attached_threads = []
        for thread_id in {foreground_thread, current_thread}:
            if thread_id and target_thread != thread_id and user32.AttachThreadInput(thread_id, target_thread, True):
                attached_threads.append(thread_id)
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetActiveWindow(hwnd)
            user32.SetForegroundWindow(hwnd)
            for _ in range(10):
                if user32.GetForegroundWindow() == hwnd:
                    return True
                time.sleep(.05)
            return False
        finally:
            for thread_id in attached_threads:
                user32.AttachThreadInput(thread_id, target_thread, False)

    @staticmethod
    def _key(vk, *, up=False):
        ctypes.windll.user32.keybd_event(vk, 0, 0x0002 if up else 0, 0)

    @classmethod
    def _shortcut(cls, key):
        cls._key(0x11)  # Ctrl
        cls._key(key)
        cls._key(key, up=True)
        cls._key(0x11, up=True)

    @staticmethod
    def _type_path(path):
        """Type Unicode through SendInput so the shell dialog processes live edits."""
        from ctypes import wintypes

        class Keyboard(ctypes.Structure):
            _fields_ = [("key", wintypes.WORD), ("character", wintypes.WORD),
                        ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]

        class Mouse(ctypes.Structure):
            _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG), ("data", wintypes.DWORD),
                        ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]

        class InputPayload(ctypes.Union):
            _fields_ = [("keyboard", Keyboard), ("mouse", Mouse)]

        class Input(ctypes.Structure):
            _fields_ = [("kind", wintypes.DWORD), ("payload", InputPayload)]

        utf16 = str(path).encode("utf-16-le")
        characters = [int.from_bytes(utf16[i:i+2], "little") for i in range(0, len(utf16), 2)]
        events = (Input * (2 * len(characters)))(
            *(Input(1, InputPayload(keyboard=Keyboard(0, char, flag, 0, 0)))
              for char in characters for flag in (0x0004, 0x0006)))
        send = ctypes.windll.user32.SendInput
        send.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
        send.restype = wintypes.UINT
        if send(len(events), events, ctypes.sizeof(Input)) != len(events):
            raise StudioError("X-AnyLabeling의 폴더 경로를 입력하지 못했습니다.")

    @staticmethod
    def _dialog_address(hwnd):
        from ctypes import wintypes

        class ThreadInfo(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("flags", wintypes.DWORD), ("active", wintypes.HWND),
                        ("focus", wintypes.HWND), ("capture", wintypes.HWND), ("menu", wintypes.HWND),
                        ("move", wintypes.HWND), ("caret", wintypes.HWND), ("bounds", wintypes.RECT)]

        user32 = ctypes.windll.user32
        user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(ThreadInfo)]
        user32.IsChild.argtypes = [wintypes.HWND, wintypes.HWND]
        user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.SendMessageTimeoutW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                                              wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t)]
        info = ThreadInfo(size=ctypes.sizeof(ThreadInfo))
        thread = user32.GetWindowThreadProcessId(hwnd, None)
        if not user32.GetGUIThreadInfo(thread, ctypes.byref(info)) or not user32.IsChild(hwnd, info.focus):
            return None
        name = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(info.focus, name, len(name))
        if name.value != "Edit":
            return None
        value = ctypes.create_unicode_buffer(32768)
        result = ctypes.c_size_t()
        user32.SendMessageTimeoutW(info.focus, 0x000D, len(value), ctypes.addressof(value), 0x0002, 1000,
                                   ctypes.byref(result))  # WM_GETTEXT
        return value.value

    def _focus_address(self, hwnd):
        self._key(0x12)  # Alt+D opens the editable Explorer address bar.
        self._key(0x44)
        self._key(0x44, up=True)
        self._key(0x12, up=True)
        for _ in range(10):
            time.sleep(.05)
            address = self._dialog_address(hwnd)
            if address is not None:
                return address
        raise StudioError("X-AnyLabeling 폴더 주소 입력란에 포커스를 설정하지 못했습니다.")

    @staticmethod
    def _fill_qt_dialog(hwnd, path):
        """Use UI Automation because Qt's dialog widgets have no child HWNDs."""
        script = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$root = [Windows.Automation.AutomationElement]::FromHandle([IntPtr]([long]$env:QS1_QT_DIALOG))
$children = $root.FindAll([Windows.Automation.TreeScope]::Descendants,
                         [Windows.Automation.Condition]::TrueCondition)
$entry = $null
$accept = $null
foreach ($child in $children) {
    $properties = $child.Current
    if ($properties.ControlType -eq [Windows.Automation.ControlType]::Edit -and
        ($properties.AutomationId -match 'fileNameEdit$' -or $properties.Name -match '^(File name|파일 이름|파일명)')) {
        $entry = $child
    }
    if ($properties.ControlType -eq [Windows.Automation.ControlType]::Button -and
        $properties.Name.Replace('&','') -match '^(Open|열기)(\s|$)') {
        $accept = $child
    }
}
if (-not $entry -or -not $accept) {
    $children | ForEach-Object { $_.Current | Select-Object Name, AutomationId, ClassName } | ConvertTo-Json -Compress
    throw 'Qt file-name field or Open button not found'
}
$value = $entry.GetCurrentPattern([Windows.Automation.ValuePattern]::Pattern)
$value.SetValue($env:QS1_QT_IMAGE_PATH)
if ($value.Current.Value -cne $env:QS1_QT_IMAGE_PATH) { throw 'Qt file-name confirmation failed' }
$invoker = $accept.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern)
$invoker.Invoke()
"""
        powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand",
             base64.b64encode(script.encode("utf-16-le")).decode("ascii")],
            env={**os.environ, "QS1_QT_DIALOG": str(hwnd), "QS1_QT_IMAGE_PATH": str(path)},
            capture_output=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return result.returncode == 0, decode(result.stdout + result.stderr)

    def _open_dialog(self, timeout, *, directory=False):
        if os.name != "nt":
            return None
        from ctypes import wintypes

        pids = self.pids()
        found = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        @callback_type
        def visit(hwnd, _):
            owner = wintypes.DWORD()
            ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value in pids and ctypes.windll.user32.IsWindowVisible(hwnd):
                cls = ctypes.create_unicode_buffer(128)
                ctypes.windll.user32.GetClassNameW(hwnd, cls, len(cls))
                title = ctypes.create_unicode_buffer(512)
                ctypes.windll.user32.GetWindowTextW(hwnd, title, len(title))
                children = []
                child_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

                @child_type
                def child_visit(child, _):
                    value = ctypes.create_unicode_buffer(512)
                    child_cls = ctypes.create_unicode_buffer(128)
                    ctypes.windll.user32.GetClassNameW(child, child_cls, len(child_cls))
                    ctypes.windll.user32.GetWindowTextW(child, value, len(value))
                    children.append((child, child_cls.value, value.value))
                    return True

                ctypes.windll.user32.EnumChildWindows(hwnd, child_visit, 0)
                found.append((hwnd, cls.value, title.value, children))
            return True

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            found.clear()
            ctypes.windll.user32.EnumWindows(visit, 0)
            for hwnd, cls, title, children in found:
                def normalized(value):
                    return re.sub(r"\s*\(&[a-z]\)$", "", value.casefold().strip()).replace("&", "")

                labels = [normalized(value) for _, _, value in children]
                text = " ".join([title, *(value for _, _, value in children)]).casefold()
                save_button = next((button for button, child_cls, value in children
                                    if child_cls == "Button" and
                                    normalized(value) in {"save", "저장", "yes", "예"}), None)
                if save_button and any(word in text for word in ("save", "저장", "변경", "unsaved", "modified")):
                    return hwnd, "save", save_button, None, None, [(child_cls, value)
                                                                    for _, child_cls, value in children]
                qt_title = title.casefold()
                if ("qt" in cls.casefold() and
                        (qt_title == "save annotations?" or qt_title in {"주석을 저장하시겠습니까?", "라벨을 저장하시겠습니까?"})):
                    return hwnd, "save", None, None, None, []
                if directory and cls == "#32770" and any(word in qt_title for word in ("directory", "폴더", "디렉토리", "디렉터리")):
                    # Common Items Dialog exposes the folder field as 1152.
                    # The adjacent Search edit is also an HWND of class Edit.
                    edit = next((child for child, child_cls, _ in children if child_cls == "Edit"
                                 and ctypes.windll.user32.GetDlgCtrlID(child) == 1152), None)
                    accept = next((child for child, child_cls, value in children if child_cls == "Button"
                                   and normalized(value) in {"select folder", "폴더 선택", "ok", "확인"}), None)
                    return hwnd, "directory", None, edit, accept, [(child_cls, value)
                                                                    for _, child_cls, value in children]
                if directory:
                    continue
                if ("qt" in cls.casefold() and "anylabeling" in qt_title and
                        (("image" in qt_title and "label" in qt_title and "file" in qt_title)
                         or ("이미지" in qt_title and "파일" in qt_title))):
                    return hwnd, "qt_open", None, None, None, [(cls, title)]
                if cls == "#32770" and (any(word in text for word in ("open", "열기", "file name", "파일 이름"))
                                        or any(value in {"open", "열기"} for value in labels)):
                    edit = next((child for child, child_cls, _ in children if child_cls == "Edit"), None)
                    open_button = next((child for child, child_cls, value in children
                                        if child_cls == "Button" and normalized(value) in {"open", "열기"}), None)
                    return hwnd, "open", None, edit, open_button, [(child_cls, value)
                                                                    for _, child_cls, value in children]
            time.sleep(.05)
        return None

    def change_directory(self, prepare):
        """Wait for X-AnyLabeling's save confirmation before preparing the next collection."""
        window = visible_window(self.pids(), handle=True)
        if not window or not self._activate_window(window[0], self.pids()):
            raise StudioError("X-AnyLabeling 창을 찾지 못해 선택한 이미지 목록을 열지 못했습니다.")
        self._shortcut(0x55)  # Ctrl+U: Open Directory in X-AnyLabeling 4.1.1
        dialog = self._open_dialog(10, directory=True)
        if dialog and dialog[1] == "save":
            self._accept_save(dialog)
            dialog = self._open_dialog(10, directory=True)
        if not dialog or dialog[1] != "directory":
            raise StudioError("X-AnyLabeling에서 이미지 폴더 열기를 확인하지 못했습니다. 편집 내용을 저장한 뒤 다시 시도해 주세요.")
        hwnd, _, _, edit, accept, controls = dialog
        if not edit or not accept:
            self.save(switch_failure={"directory_controls": controls})
            raise StudioError("X-AnyLabeling의 폴더 경로 입력란을 찾지 못했습니다.")
        try:
            prepared = prepare()
            folder = prepared[0]
            args = self.metadata.get("arguments", [])
            if "--output" in args and Path(args[args.index("--output")+1]) != folder:
                raise StudioError("이전 전문가 창의 라벨 저장 위치가 고정돼 있습니다. 저장 후 창을 다시 열어 주세요.")
        except Exception:
            if self._activate_window(hwnd, self.pids()):
                self._key(0x1B)
                self._key(0x1B, up=True)
            raise
        user32 = ctypes.windll.user32
        from ctypes import wintypes
        user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        if not self._activate_window(hwnd, self.pids()):
            raise StudioError("X-AnyLabeling 폴더 열기 창에 입력 포커스를 설정하지 못했습니다.")
        previous_address = self._focus_address(hwnd)
        self._shortcut(0x41)
        self._type_path(folder)
        # Explorer's address bar can process the queued characters slowly
        # while completing path components, especially for large folders.
        deadline = time.monotonic() + 10
        entered = None
        while time.monotonic() < deadline:
            entered = self._dialog_address(hwnd)
            if Path(entered or "") == folder:
                break
            time.sleep(.08)
        if Path(entered or "") != folder:
            self.save(folder_edit={"previous": previous_address, "entered": entered, "expected": str(folder)})
            raise StudioError("X-AnyLabeling의 폴더 경로가 요청과 다릅니다.")
        self._key(0x0D)
        self._key(0x0D, up=True)
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        time.sleep(.25)
        if user32.IsWindowVisible(hwnd):
            if Path(self._focus_address(hwnd) or "") != folder:
                raise StudioError("X-AnyLabeling에서 요청한 폴더로 이동하지 못했습니다.")
            self._key(0x1B)
            self._key(0x1B, up=True)
            if not user32.PostMessageW(accept, 0x00F5, 0, 0):  # BM_CLICK
                raise StudioError("X-AnyLabeling의 폴더 열기를 실행하지 못했습니다.")
        deadline = time.monotonic() + 8
        while user32.IsWindowVisible(hwnd):
            if time.monotonic() >= deadline:
                raise StudioError("X-AnyLabeling의 폴더 열기가 완료되지 않았습니다.")
            time.sleep(.05)
        return prepared

    def _accept_save(self, dialog):
        hwnd, _, button, *_ = dialog
        if button:
            ctypes.windll.user32.PostMessageW(button, 0x00F5, 0, 0)
        elif self._activate_window(hwnd, self.pids()):
            self._key(0x0D)
            self._key(0x0D, up=True)

    def wait_for_window(self, timeout=60):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            event, message = self.poll()
            if event == "exit":
                raise StudioError(message)
            if self.window:
                return
            time.sleep(.15)
        raise StudioError("X-AnyLabeling 창이 60초 안에 열리지 않았습니다.")

    def verify_collection(self, folder, paths, active, *, image_id, source_path, timeout=60):
        expected = set(paths)
        deadline = time.monotonic() + timeout
        observed = None
        title = ""
        while time.monotonic() < deadline and self.process.poll() is None:
            window = visible_window(self.pids(), handle=True)
            if window:
                hwnd, title = window
                match = IMAGE_PROGRESS.search(title)
                # The basename includes the catalog ID and the image hash.
                if match and int(match[2]) == len(expected) and any(path.name in title for path in expected):
                    observed = read_image_collection(hwnd, active, len(expected))
                    if len(observed) != len(expected) or set(observed) != expected:
                        self.save(switch_failure={"expected_folder": str(folder),
                                                  "observed_paths": [str(path) for path in observed]})
                        raise StudioError("X-AnyLabeling에 열린 이미지 목록이 Studio에서 선택한 목록과 다릅니다.")
                    break
            time.sleep(.1)
        if observed is not None:
            deadline = max(deadline, time.monotonic() + 8)
            while time.monotonic() < deadline and self.process.poll() is None:
                title = visible_window(self.pids())
                if IMAGE_TITLE.search(title) and title.split(" - ", 1)[-1].startswith(active.name + " "):
                    self.window = title
                    self.first_image = True
                    if not self.metadata.get("image_collection_verified"):
                        self._preserve_until = perf_counter() + 3
                    self.save(image_folder=str(folder), image_count=len(observed), image_collection_verified=True,
                              image_paths=[str(path) for path in observed],
                              active_image_path=str(active), active_image_id=image_id, source_image_path=str(source_path),
                              active_image_verified=True, window=title, active_image_observed=now())
                    self.focus()
                    return
                time.sleep(.1)
        self.save(switch_failure={"expected_folder": str(folder), "expected_path": str(active),
                                  "expected_count": len(expected), "window_title": title})
        raise StudioError(f"X-AnyLabeling에 선택한 {len(expected):,}장과 활성 이미지가 열렸는지 확인하지 못했습니다. · {title}")

    def preserve_on_model_load(self):
        """Set the stock 4.1.1 preservation toggle without blocking the Qt UI."""
        if os.name != "nt" or not self.metadata.get("image_collection_verified"):
            return
        now_s = perf_counter()
        log = self.log / "stderr.log"
        try:
            position = log.stat().st_size
            if position != self._model_log_position:
                with log.open("rb") as stream:
                    stream.seek(max(0, self._model_log_position, position - 8192))
                    if b"Model loaded successfully:" in stream.read():
                        self._preserve_until = now_s + 8
                self._model_log_position = position
        except OSError:
            pass
        if self._preserve_job:
            if self._preserve_job.poll() is None:
                return
            out, _ = self._preserve_job.communicate()
            self._preserve_job = None
            if decode(out).strip() in {"preserved", "already-preserved"}:
                self._preserve_until = 0
                self.save(preserve_existing_annotations=True)
                return
        if now_s < self._preserve_until:
            window = visible_window(self.pids(), handle=True)
            if window:
                try:
                    self._preserve_job = subprocess.Popen(window_command(),
                                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                                          env=window_environment(window[0], preserve=True),
                                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                except OSError as exc:
                    self._preserve_until = 0
                    self.save(preserve_existing_annotations_error=str(exc))

    def open_image(self, path, *, image_id=None, source_path=None, before_switch=None, timeout=12):
        """Save current edits, open the exact workspace image and verify its title."""
        path = Path(path).resolve(strict=True)
        if not path.is_file():
            raise StudioError(f"전환할 이미지 파일을 찾을 수 없습니다. · {path}")
        args = self.metadata.get("arguments", [])
        if "--output" in args:
            target = Path(args[args.index("--output")+1]).resolve()
            if target != path.parent:
                raise StudioError("이전 전문가 창에 라벨 저장 폴더가 고정돼 있습니다. 저장 후 창을 다시 열어 주세요.")
        if os.name != "nt":
            raise StudioError("실행 중인 X-AnyLabeling 이미지 전환은 Windows에서만 지원합니다.")
        result = visible_window(self.pids(), handle=True)
        if not result:
            raise StudioError("실행 중인 X-AnyLabeling 창을 확인하지 못해 이미지를 전환하지 못했습니다.")
        hwnd, _ = result
        user32 = ctypes.windll.user32
        from ctypes import wintypes
        user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
        user32.SendMessageW.restype = ctypes.c_ssize_t
        user32.SetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
        user32.SetWindowTextW.restype = wintypes.BOOL
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.SetFocus.argtypes = [wintypes.HWND]
        user32.SetFocus.restype = wintypes.HWND
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        if not self._activate_window(hwnd, self.pids()):
            raise StudioError("X-AnyLabeling 창에 입력 포커스를 설정하지 못해 이미지를 전환하지 않았습니다.")
        time.sleep(.1)

        # Let X-AnyLabeling decide whether the current image is dirty. Its native
        # confirmation saves edits without creating empty JSON files for untouched images.
        self._shortcut(0x49)  # Ctrl+I: Open Image; Ctrl+O opens video in X-AnyLabeling 4.1.1.
        dialog = self._open_dialog(6)
        if dialog and dialog[1] == "save":
            self._accept_save(dialog)
            dialog = self._open_dialog(8)
        if not dialog or dialog[1] not in {"open", "qt_open"}:
            raise StudioError("X-AnyLabeling의 이미지 열기 창을 확인하지 못했습니다. 편집 중이라면 저장한 뒤 다시 시도해 주세요.")
        self.save(switch_dialog={"title": dialog[0], "kind": dialog[1],
                                 "controls": dialog[5]})
        if before_switch:
            before_switch()
        if not self._activate_window(dialog[0], self.pids()):
            raise StudioError("이미지 열기 창에 입력 포커스를 설정하지 못해 이미지를 전환하지 않았습니다.")
        if dialog[1] == "qt_open":
            try:
                entered, diagnostic = self._fill_qt_dialog(dialog[0], path)
            except (OSError, subprocess.TimeoutExpired) as exc:
                entered, diagnostic = False, str(exc)
            if not entered:
                self.save(switch_failure={"expected_path": str(path), "dialog_diagnostic": diagnostic[-8000:]})
                raise StudioError("X-AnyLabeling 이미지 열기 창에서 정확한 경로를 설정하지 못했습니다.")
        else:
            if not dialog[3]:
                raise StudioError("이미지 열기 대화상자에서 파일 경로 입력란을 찾지 못했습니다.")
            # WM_SETTEXT marshals Unicode text to the file dialog's process.
            user32.SetWindowTextW(dialog[3], str(path))
            value = ctypes.create_unicode_buffer(2048)
            user32.GetWindowTextW(dialog[3], value, len(value))
            if Path(value.value) != path:
                raise StudioError(f"이미지 경로를 열기 창에 설정하지 못했습니다. · {value.value}")
            user32.SendMessageW(dialog[0], 0x0111, 1, 0)  # WM_COMMAND / IDOK

        deadline = time.monotonic() + timeout
        title = ""
        while time.monotonic() < deadline:
            title = visible_window(self.pids())
            if path.name.casefold() in title.casefold() and IMAGE_TITLE.search(title):
                self.window = title
                self.first_image = True
                self.save(active_image_path=str(path), active_image_id=image_id,
                          source_image_path=str(Path(source_path).resolve()) if source_path else "",
                          active_image_verified=True, window=title,
                          active_image_observed=now())
                self.focus()
                return title
            time.sleep(.1)
        self.save(switch_failure={"expected_path": str(path), "window_title": title,
                                  "open_dialog_still_visible": bool(user32.IsWindow(dialog[0]) and
                                                                     user32.IsWindowVisible(dialog[0]))})
        self._key(0x1B)
        raise StudioError(f"X-AnyLabeling에서 선택 이미지 경로를 확인하지 못했습니다. · {path}\n창 제목 · {title or '없음'}")

    def resources(self):
        performance = self.metadata.get("performance", {})
        if not performance.get("resource_sampling") or perf_counter() - self._sampled < .75:
            return
        self._sampled = perf_counter()
        cpu = rss = private = reads = writes = 0
        for pid in self.pids():
            try:
                if pid not in self._tracked:
                    self._tracked[pid] = psutil.Process(pid)
                process = self._tracked[pid]
                mem, io = process.memory_info(), process.io_counters()
                cpu += process.cpu_percent()
                rss += mem.rss
                private += getattr(mem, "private", mem.rss)
                reads += io.read_bytes
                writes += io.write_bytes
            except psutil.Error:
                continue
        maxima = performance.setdefault("resources", {})
        for key, value in (("cpu_pct_one_core", cpu), ("rss_mib", rss / 2**20),
                           ("private_mib", private / 2**20), ("read_mib", reads / 2**20),
                           ("write_mib", writes / 2**20)):
            maxima[key] = max(maxima.get(key, 0), round(value, 2))

    def gpu_sample(self, utilization, memory):
        performance = self.metadata.get("performance", {})
        if not performance.get("resource_sampling"):
            return
        maxima = performance.setdefault("resources", {})
        maxima["system_gpu_pct"] = max(maxima.get("system_gpu_pct", 0), utilization)
        maxima["system_vram_mib"] = max(maxima.get("system_vram_mib", 0), memory)

    def save(self, **values):
        self.metadata.update(values)
        write_json(self.log / "실행.json", self.metadata)

    def poll(self):
        code = self.process.poll()
        if code is not None:
            self.save(exit_code=code, finished=now())
            detail = ""
            if code or not self.window:
                lines = (tail(self.log / "stderr.log", 2000) or tail(self.log / "stdout.log", 2000)).strip()
                detail = f"{exit_reason(code)}\n{lines}" if lines else exit_reason(code)
            return "exit", detail
        self.resources()
        self.preserve_on_model_load()
        performance = self.metadata.setdefault("performance", {})
        if not self.first_image:
            elapsed = perf_counter() - self.started
            if "app_banner_s" not in performance:
                logs = tail(self.log / "stderr.log", 6000) + tail(self.log / "stdout.log", 6000)
                match = re.search(r"\bVersion\s+(" + VERSION.pattern + ")", logs, re.IGNORECASE)
                if match:
                    performance["app_banner_s"] = elapsed
                    self.metadata["version"] = match.group(1)
            title = visible_window(self.pids())
            if title:
                expected = self.metadata.get("active_image_path")
                if expected and IMAGE_TITLE.search(title):
                    expected_name = Path(expected).name
                    if expected_name.casefold() not in title.casefold():
                        self.save(active_image_verified=False, active_image_error=(
                            f"요청한 이미지와 X-AnyLabeling 활성 이미지가 다릅니다. 요청 · {expected} / 창 · {title}"))
                        return "mismatch", self.metadata["active_image_error"]
                    self.metadata["active_image_verified"] = True
                    self.metadata["active_image_observed"] = now()
                new = not self.window
                self.window = title
                if new:
                    performance["first_window_s"] = elapsed
                first = not self.first_image and bool(IMAGE_TITLE.search(title))
                if first:
                    self.first_image = True
                    performance["first_image_s"] = elapsed
                if new or first:
                    self.save(window=title, observed=now())
                    return ("window" if new else "image"), title
            if not self.first_image and not self.warned and elapsed > 25:
                self.warned = True
                self.save(window_check="25초 안에 요청한 이미지가 X-AnyLabeling 창에서 확인되지 않았습니다.")
                return "pending", self.metadata["window_check"]
        return "", ""
