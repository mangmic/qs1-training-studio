"""Coordinate transformations use original image pixel edges."""
import math

from .core import StudioError


def checked_box(box, width, height):
    left, top, right, bottom = box
    if not all(map(math.isfinite, box)) or left >= right or top >= bottom:
        raise StudioError("잘못된 라벨 좌표")
    if left < -1e-6 or top < -1e-6 or right > width + 1e-6 or bottom > height + 1e-6:
        raise StudioError("이미지 영역을 벗어난 라벨")
    return max(0., left), max(0., top), min(width, right), min(height, bottom)


def yolo_pixels(box, width, height):
    _, x, y, w, h = box
    return checked_box(((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height), width, height)


def pixels_yolo(class_id, box, width, height):
    left, top, right, bottom = checked_box(box, width, height)
    return class_id, (left+right)/(2*width), (top+bottom)/(2*height), (right-left)/width, (bottom-top)/height


def validate_roi(roi, size):
    if (not isinstance(roi, (list, tuple)) or len(roi) != 4 or any(type(value) is not int for value in roi)
            or not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(value) is not int for value in size)):
        raise StudioError("검사 영역과 원본 해상도는 정수 픽셀로 지정해 주세요.")
    left, top, right, bottom = roi
    width, height = size
    if not (0 <= left <= right-10 <= width-10 and 0 <= top <= bottom-10 <= height-10):
        raise StudioError("검사 ROI는 원본 안에서 가로·세로 10픽셀 이상이어야 합니다.")
    return tuple(roi)


def crop_image(image, roi, size):
    x, y, right, bottom = validate_roi(roi, size)
    if getattr(image, "ndim", 0) != 3 or image.shape[2] != 3 or str(image.dtype) != "uint8":
        raise StudioError("8비트 BGR 검사 이미지가 필요합니다.")
    if tuple(image.shape[:2][::-1]) != tuple(size):
        raise StudioError("카메라 이미지 해상도가 검사 설정과 다릅니다.")
    return image[y:bottom, x:right]


def project_box(box, size, roi):
    """Project a full-frame YOLO box into an ROI without clipping."""
    x, y, right, bottom = validate_roi(roi, size)
    a, b, c, d = yolo_pixels(box, *size)
    return pixels_yolo(box[0], (a-x, b-y, c-x, d-y), right-x, bottom-y)


def lift_box(box, roi, size):
    x, y, right, bottom = validate_roi(roi, size)
    a, b, c, d = yolo_pixels(box, right-x, bottom-y)
    return pixels_yolo(box[0], (a+x, b+y, c+x, d+y), *size)
