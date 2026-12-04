"""Local files, image decoding and operational settings."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CATEGORIES = {"unknown": "미분류", "good": "양품", "bad": "불량"}
MARK_EXPECTATIONS = {"auto": "레시피 기준", "not_required": "마킹 없이 정상인 사양", "required": "필수 마킹 · 없으면 누락 불량"}
PRESENCE_STATUSES = {"unknown": "제품 유무 미확인", "present": "제품 있음", "absent": "제품 없음"}
MODELS = ("yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x")


class StudioError(ValueError):
    """An error with an operator-readable message."""


def app_root():
    return Path(os.environ.get("QS1_STUDIO_HOME") or
                Path(os.environ.get("LOCALAPPDATA", Path.home())) / "QS1TrainingStudio").resolve()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def image_decode(data):
    import cv2
    import numpy as np

    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise StudioError("이미지를 디코딩할 수 없습니다.") from exc
    if image is None or min(image.shape[:2]) < 10:
        raise StudioError("손상된 이미지이거나 가로·세로가 10픽셀 미만입니다.")
    return image


def image_load(path):
    return image_decode(Path(path).read_bytes())


def png(image):
    import cv2

    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise StudioError("PNG 변환에 실패했습니다.")
    return buffer.tobytes()


def thumbnail_size(width, height):
    scale = min(440 / width, 300 / height, 1)
    return max(1, round(width * scale)), max(1, round(height * scale))


def thumbnail_jpeg(image):
    import cv2

    height, width = image.shape[:2]
    try:
        thumbnail = cv2.resize(image, thumbnail_size(width, height), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".jpg", thumbnail)
    except cv2.error as exc:
        raise StudioError("썸네일 생성 실패") from exc
    if not ok:
        raise StudioError("썸네일 생성 실패")
    return buffer.tobytes()


def fingerprint(image):
    import cv2

    gray = cv2.cvtColor(cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return f"{int(''.join('1' if bit else '0' for bit in (gray[:, 1:] > gray[:, :-1]).ravel()), 2):016x}"


def image_paths(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(file for file in path.rglob("*") if file.is_file() and file.suffix.lower() in FORMATS)
        else:
            yield path
