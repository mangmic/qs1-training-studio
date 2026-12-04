"""Fixed inspection regions stored as versions in the existing view recipe catalog."""
import base64
import hashlib
import json
import math
import re
from pathlib import Path
from uuid import uuid4

from .annotation_geometry import area, box_points, clip_outline, detection_box, polygon
from .capture_metadata import VIEWS, identity, image_location, physical_view
from .classes import resolve
from .core import StudioError, atomic_write, digest, image_decode, read_json, write_json
from .dobot_commands import BACK, COMMANDS, SEQUENCE, TOP, command_name
from .geometry import validate_roi

TASKS = {"appearance": "외관 검사", "marking": "레이저 마킹 검사",
         "custom": "사용자 지정 검사 영역", "hook_left": "좌측 후크 ROI", "hook_right": "우측 후크 ROI",
         "presence": "제품 유무 검사"}
HOOK_TASKS = {"hook_left", "hook_right"}
SCHEMA = "qs1-fixed-roi/1"


def new_recipe(product, *, dobot=False):
    config = {"schema": SCHEMA, "product": product, "name": "검사 영역", "family": uuid4().hex,
            "views": [{"id": name, "name": name, "capture": name, "enabled": True,
                       "size": [2048, 2048]} for name in ("정면", "후면", "상면", "하면")],
            "captures": []}
    if dobot:
        config.update(sequence=SEQUENCE, name="Dobot 명령별 검사", views=[
            {"id": command, "name": command_name(command), "capture": command, "direction": direction,
             "enabled": True, "size": [2048, 2048]} for command, (_, direction) in COMMANDS.items()],
            captures=[{"view": command, "slot": slot, "regions": []} for command, (slot, _) in COMMANDS.items()])
    return config


def locations(view):
    return [view, *view.get("positions", [])]


def location_for(view, position):
    return next((item for item in locations(view) if item.get("position_id") == position), None)


def class_enabled(view, record, hook_id):
    default = record["id"] != hook_id or view.get("direction", view["id"]) == "하면"
    return view.get("class_enabled", {}).get(record["id"], default)


def hook_class_id(records):
    record = resolve("후크불량", records)
    return record["id"] if record else None


def reference_path(catalog, sha):
    if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
        raise StudioError("기준 이미지 식별자가 올바르지 않습니다.")
    return catalog.root / "ROI 기준 이미지" / (sha + ".img")


def register_reference(catalog, data):
    height, width = image_decode(data).shape[:2]
    sha = hashlib.sha256(data).hexdigest()
    path = reference_path(catalog, sha)
    if not path.exists():
        atomic_write(path, data)
    elif digest(path) != sha:
        raise StudioError("보관된 기준 이미지의 내용이 변경되었습니다.")
    return sha, [width, height]


def validate_fixed(config, catalog=None):
    try:
        if config["schema"] != SCHEMA or not all(identity(config[key]) for key in ("product", "name", "family")):
            raise StudioError("제품 모델과 레시피 이름을 입력해 주세요.")
        if type(config.get("version", 1)) is not int or config.get("version", 1) < 1:
            raise StudioError("레시피 버전은 양의 정수여야 합니다.")
        dobot = config.get("sequence") == SEQUENCE
        if config.get("sequence") not in (None, SEQUENCE):
            raise StudioError("지원하지 않는 로봇 검사 순서입니다.")
        if dobot and (len(config["views"]) != len(COMMANDS) or {view["id"] for view in config["views"]} != COMMANDS.keys()):
            raise StudioError("Dobot 명령 8개의 검사 설정이 필요합니다.")
        if not dobot and len(config["views"]) != 4:
            raise StudioError("검사 방향 네 개를 설정해 주세요.")
        views, keys, captures = {}, {}, set()
        for view in config["views"]:
            if type(view["enabled"]) is not bool:
                raise StudioError("촬영 방향의 사용 상태를 확인해 주세요.")
            if view["id"] in views:
                raise StudioError("촬영 방향 ID가 중복됩니다.")
            views[view["id"]] = view
            if dobot:
                command = view["id"]
                if (view["capture"] != command or view.get("direction") != COMMANDS[command][1] or not view["enabled"]
                        or view.get("positions") or view.get("require_slot") or view.get("position_id")):
                    raise StudioError(f"Dobot 명령의 촬영 ID·방향은 고정됩니다. · {command}")
                if view.get("empty_reference") and (command not in BACK or view["empty_reference"] == view.get("reference")):
                    raise StudioError(f"후면 명령에 제품이 있는 기준 이미지와 별도의 빈 기준 이미지를 등록해 주세요. · {command}")
            flags = view.get("class_enabled", {})
            if not isinstance(flags, dict) or any(not identity(key) or type(value) is not bool
                                                 for key, value in flags.items()):
                raise StudioError("방향별 검사 클래스 설정을 확인해 주세요.")
            for key in map(identity, (view["id"], view["name"])):
                if not key or (key in keys and keys[key] != view["id"]):
                    raise StudioError("촬영 방향 이름은 다른 방향과 중복될 수 없습니다.")
                keys[key] = view["id"]
        capture_names = set()
        for view in config["views"]:
            position_ids = {None}
            for location in locations(view):
                position = location.get("position_id")
                key = identity(location["capture"])
                if (not key or key in capture_names or
                        (key in keys and keys[key] != view["id"]) or
                        (location is not view and (not position or position in position_ids)) or
                        (location is view and position is not None)):
                    raise StudioError("촬영 ID는 비어 있거나 다른 위치와 중복될 수 없습니다.")
                capture_names.add(key)
                position_ids.add(position)
                size = location["size"]
                if len(size) != 2 or any(type(v) is not int or v < 10 for v in size):
                    raise StudioError("원본 해상도를 확인해 주세요.")
                if type(location.get("require_slot", False)) is not bool:
                    raise StudioError("촬영 위치의 슬롯 필수 설정을 확인해 주세요.")
                if catalog:
                    for sha in (location.get("reference"), location.get("empty_reference")):
                        if not sha:
                            continue
                        path = reference_path(catalog, sha)
                        if not path.is_file() or digest(path) != sha:
                            raise StudioError(f"기준 이미지를 확인할 수 없습니다. · {location['capture']}")
                        if list(image_decode(path.read_bytes()).shape[1::-1]) != size:
                            raise StudioError(f"기준 이미지의 원본 해상도가 다릅니다. · {location['capture']}")
        configured = []
        for entry in config["captures"]:
            view = views[entry["view"]]
            slot = entry["slot"]
            position = entry.get("position")
            location = location_for(view, position)
            if location is None:
                raise StudioError("슬롯에 등록된 촬영 위치를 찾을 수 없습니다.")
            key = (view["id"], position, slot)
            if type(slot) is not int or slot not in (1, 2) or key in captures:
                raise StudioError("촬영 위치마다 슬롯 1과 슬롯 2를 한 번씩 설정할 수 있습니다.")
            if dobot and (slot != COMMANDS[view["id"]][0] or position is not None):
                raise StudioError(f"Dobot 명령마다 해당 그리퍼의 제품 슬롯 한 개만 설정할 수 있습니다. · {view['id']}")
            captures.add(key)
            regions = entry["regions"]
            if len({region["id"] for region in regions}) != len(regions):
                raise StudioError("검사 영역 ID가 중복됩니다.")
            for region in regions:
                if not identity(region["name"]) or region["task"] not in TASKS or not identity(region["id"]):
                    raise StudioError("검사 영역 이름과 검사 종류를 확인해 주세요.")
                validate_roi(region["roi"], location["size"])
            if dobot:
                tasks = [region["task"] for region in regions]
                command = view["id"]
                if ((command in TOP and "marking" in tasks) or (command not in BACK and "presence" in tasks)
                        or (COMMANDS[command][1] != "하면" and HOOK_TASKS.intersection(tasks))):
                    raise StudioError(f"이 명령에서 사용할 수 없는 검사 영역입니다. · {command}")
                if tasks.count("presence") > 1:
                    raise StudioError(f"제품 유무 영역은 명령마다 한 개만 지정합니다. · {command}")
                if config.get("approved") and ("appearance" not in tasks or
                        (command in BACK and ("presence" not in tasks or not view.get("empty_reference")))):
                    raise StudioError(f"승인하려면 외관 ROI와 후면 명령의 제품 유무 ROI·빈 기준 이미지를 등록해 주세요. · {command}")
            if regions and view["enabled"]:
                if not location.get("reference"):
                    raise StudioError(f"먼저 기준 이미지를 등록해 주세요. · {location['capture']}")
                configured.append(entry)
        if dobot and {entry[0] for entry in captures} != COMMANDS.keys():
            raise StudioError("Dobot 명령마다 제품 슬롯을 한 개씩 등록해 주세요.")
        if not configured and not dobot:
            raise StudioError("사용할 검사 영역을 한 개 이상 설정해 주세요.")
        return configured
    except (KeyError, TypeError, AttributeError) as exc:
        raise StudioError("ROI 레시피 JSON 형식을 확인해 주세요.") from exc


def export_fixed(catalog, recipe_id, target):
    from .view_recipes import get_view_recipe

    if Path(target).exists():
        raise StudioError("기존 JSON을 보존하기 위해 새 파일 이름을 선택해 주세요.")
    config = get_view_recipe(catalog, recipe_id)
    validate_fixed(config, catalog)
    assets = {sha: base64.b64encode(reference_path(catalog, sha).read_bytes()).decode("ascii")
              for sha in {loc[field] for view in config["views"] for loc in locations(view)
                          for field in ("reference", "empty_reference") if loc.get(field)}}
    write_json(target, {"recipe_id": recipe_id, **config, "reference_images": assets})


def import_fixed(catalog, source):
    from .view_recipes import save_view_recipe

    payload = read_json(source)
    if not isinstance(payload, dict):
        raise StudioError("ROI 레시피 JSON 형식을 확인해 주세요.")
    config = {key: value for key, value in payload.items() if key not in {"reference_images", "recipe_id"}}
    validate_fixed(config)
    assets = payload.get("reference_images", {})
    pending = {}
    try:
        for loc in (loc for view in config["views"] for loc in locations(view)):
            for sha in filter(None, (loc.get("reference"), loc.get("empty_reference"))):
                data = base64.b64decode(assets[sha], validate=True)
                if hashlib.sha256(data).hexdigest() != sha or list(image_decode(data).shape[1::-1]) != loc["size"]:
                    raise StudioError("기준 이미지의 내용 또는 해상도가 레시피와 다릅니다.")
                pending[sha] = data
    except (KeyError, TypeError, ValueError) as exc:
        raise StudioError("가져올 기준 이미지가 없거나 손상되었습니다.") from exc
    for data in pending.values():
        register_reference(catalog, data)
    return save_view_recipe(catalog, config)


def match_regions(config, row):
    """Resolve a single capture from the selected version, then validate its slots."""
    if identity(row["product"]) != identity(config["product"]):
        raise StudioError("등록 제품과 레시피의 제품 모델이 다릅니다.")
    direction, capture, slot = image_location(row)
    entries = {(entry["view"], entry.get("position"), entry["slot"]): entry for entry in config["captures"]}
    available = [(view, loc) for view in config["views"] if view["enabled"] for loc in locations(view)]
    if capture:
        key = identity(capture)
        matches = [(view, loc) for view, loc in available if identity(loc["capture"]) == key]
        if not matches and config.get("sequence") != SEQUENCE:
            matches = [(view, loc) for view, loc in available if loc is view and not view.get("positions")
                       and key in map(identity, (view["id"], view["name"]))]
        if not matches:
            raise StudioError(f"레시피에 등록된 촬영 ID가 아닙니다. · {capture}")
    else:
        if not direction:
            raise StudioError("촬영 ID 미지정 · 검사 방향 또는 레시피의 촬영 ID를 확인해 주세요.")
        matches = [(view, loc) for view, loc in available if physical_view(view) == direction
                   and any((entry := entries.get((view["id"], loc.get("position_id"), side))) and entry["regions"]
                           for side in ((slot,) if slot is not None else (1, 2)))]
    if not matches:
        raise StudioError("검사 방향과 그리퍼 슬롯에 해당하는 촬영 ID를 찾을 수 없습니다.")
    if len(matches) > 1:
        raise StudioError("촬영 ID 미지정 · 같은 방향에 여러 촬영이 있습니다. 레시피의 촬영 ID 또는 그리퍼 슬롯을 확인해 주세요.")
    view, location = matches[0]
    resolved_direction = physical_view(view)
    if direction and resolved_direction and direction != resolved_direction:
        raise StudioError("이미지의 검사 방향과 촬영 ID의 레시피 방향이 다릅니다.")
    if location.get("require_slot") and slot is None:
        raise StudioError("그리퍼 슬롯 미지정 · 이 촬영에는 슬롯 번호가 필요합니다.")
    if (row["width"], row["height"]) != tuple(location["size"]):
        raise StudioError("원본 해상도가 레시피와 다릅니다.")
    selected = [entry for side in ((slot,) if slot is not None else (1, 2))
                if (entry := entries.get((view["id"], location.get("position_id"), side)))]
    if slot is not None and not selected:
        raise StudioError("이미지의 그리퍼 슬롯이 촬영 ID의 레시피 슬롯과 일치하지 않습니다.")
    return [{**region, "slot": entry["slot"], "capture": location["capture"],
             "view": view["id"], "view_name": resolved_direction or view["name"], "size": location["size"]}
            for entry in selected for region in entry["regions"]]


def matching_images(catalog, config, image_ids=None):
    for row in catalog.images() if image_ids is None else catalog.images_by_id(image_ids):
        if identity(row["product"]) != identity(config["product"]):
            continue
        try:
            regions = match_regions(config, row)
            yield row, regions, "" if regions else "해당 촬영과 슬롯에 등록된 검사 영역이 없습니다."
        except StudioError as exc:
            yield row, [], str(exc)


def project_annotations(row, regions, class_count, *, domain="appearance", target_indices=None,
                        hook_index=None, scoped=False):
    from .datasets import parse_yolo

    size = row["width"], row["height"]
    label, geometry = ("label", "geometry") if domain == "appearance" else ("mark_label", "mark_geometry")
    saved = json.loads(row.get(geometry) or "[]")
    boxes = parse_yolo(row[label] or "", class_count)
    represented = set()
    outlines = []
    for item in saved:
        index = item["index"] if domain == "appearance" else 0
        shape_box = detection_box({**item, "index": index}, *size)
        matches = [number for number, box in enumerate(boxes) if box[0] == index and
                   all(abs(a-b) < 1e-7 for a, b in zip(box[1:], shape_box[1:]))]
        if matches:
            represented.update(matches)
            outlines.append((index, item["outline"], item["shape"].get("shape_type", "polygon"), item["id"]))
    for number, box in enumerate(boxes, 1):
        if number - 1 not in represented:
            outlines.append((box[0], box_points(box, *size), "rectangle", f"상자 {number}"))
    results = {(region["slot"], region["id"]): [] for region in regions}
    notices = []
    for index, points, kind, label_id in outlines:
        included = False
        for region in regions:
            roi = region["roi"]
            clipped = []
            for point in clip_outline(points, roi):
                if not clipped or point != clipped[-1]:
                    clipped.append(point)
            if len(clipped) > 1 and clipped[0] == clipped[-1]:
                clipped.pop()
            if len(clipped) < 3 or area(clipped) <= 1e-8:
                continue
            if target_indices is not None and index not in target_indices:
                notices.append({"id": label_id, "slot": region["slot"], "region": region["id"],
                                "class_index": index, "type": "conflict",
                                "reason": "대상 외 클래스 라벨이 학습 이미지에 남아 있습니다."})
                continue
            truncated = not math.isclose(area(points), area(clipped), abs_tol=1e-7, rel_tol=1e-9)
            if index == hook_index and kind == "rectangle" and truncated:
                notices.append({"id": label_id, "slot": region["slot"], "region": region["id"],
                                "type": "conflict", "reason": "후크 불량 사각형 전체가 ROI 안에 있어야 합니다."})
                continue
            try:
                polygon(clipped)
            except StudioError:
                notices.append({"id": label_id, "slot": region["slot"], "region": region["id"],
                                "type": "excluded", "reason": "자른 윤곽을 하나의 단순 다각형으로 표현할 수 없습니다."})
                continue
            included = True
            if truncated:
                notices.append({"id": label_id, "slot": region["slot"], "region": region["id"], "type": "truncated",
                                "reason": "ROI 경계에서 라벨을 잘랐습니다."})
            local = [(x-roi[0], y-roi[1]) for x, y in clipped]
            results[region["slot"], region["id"]].append((index, local, kind, label_id))
        if not included and (target_indices is None or index in target_indices):
            notices.append({"id": label_id, "type": "outside_scope" if scoped else "excluded",
                            "reason": "선택한 검사 ROI 밖에 있거나 사용할 수 없는 라벨입니다."})
    return results, notices


def region_key(region):
    return region["view"], region["capture"], region["slot"], region["id"]


def training_targets(config, records, *, view_id=None, region_task="appearance", selected_region=None):
    enabled_views = {view["id"]: view for view in config["views"] if view["enabled"]}
    view_ids = set()
    for entry in config["captures"]:
        view = enabled_views.get(entry["view"])
        if not view or (view_id and view["id"] != view_id):
            continue
        capture = location_for(view, entry.get("position"))["capture"]
        if any(region["task"] in (HOOK_TASKS if region_task == "hooks" else {region_task}) and
               (selected_region is None or (view["id"], capture, entry["slot"], region["id"]) == selected_region)
               for region in entry["regions"]):
            view_ids.add(view["id"])
    hook_id = hook_class_id(records)
    hooks = region_task in HOOK_TASKS | {"hooks"}
    if hooks:
        view_ids = {view for view in view_ids if hook_id and class_enabled(
            enabled_views[view], {"id": hook_id}, hook_id)}
    if not view_ids:
        raise StudioError("선택한 방향과 영역에 활성 검사 설정이 없습니다. 후크 검사에는 후크불량 클래스가 필요합니다.")
    selected = [record for record in records if record["active"] and (not hooks or record["id"] == hook_id)
                and all(class_enabled(enabled_views[view], record, hook_id) for view in view_ids)]
    if not selected:
        raise StudioError("선택 범위에 공통으로 활성화된 학습 클래스가 없습니다.")
    return selected, view_ids, next((record["index"] for record in records if record["id"] == hook_id), None)


def recipe_samples(catalog, recipe_id, *, domain="appearance", config=None, target_indices=None,
                   view_ids=None, region_task="appearance", selected_region=None, hook_index=None, crop=True,
                   scoped=False, image_ids=None):
    from .datasets import yolo_text
    from .view_recipes import get_view_recipe

    config = config if config is not None else get_view_recipe(catalog, recipe_id)
    validate_fixed(config, catalog)
    samples, notices = [], []
    appearance = domain == "appearance"
    class_names = catalog.classes() if appearance else ["레이저 마킹"]
    label, error, field = ("label", "label_error", "product_roi") if appearance else (
        "mark_label", "mark_error", "mark_roi")
    target_directions = {physical_view(view) for view in config["views"] if view_ids and view["id"] in view_ids}
    target_captures = {identity(loc["capture"]) for view in config["views"] if view_ids and view["id"] in view_ids
                       for loc in locations(view)}
    for row, regions, reason in matching_images(catalog, config, image_ids):
        if view_ids is not None and regions and regions[0]["view"] not in view_ids:
            continue
        if (scoped and reason and target_directions and "" not in target_directions and row["position"]
                and row["position"] not in target_directions and identity(row["capture_id"]) not in target_captures):
            continue
        tasks = HOOK_TASKS if region_task == "hooks" else {region_task if appearance else domain}
        regions = [region for region in regions if region["task"] in tasks and
                   (selected_region is None or region_key(region) == selected_region)]
        if scoped and not regions and not reason:
            continue
        if reason or not regions or row[error]:
            samples.append({**row, error: reason or row[error] or f"{TASKS[domain]} ROI가 없습니다."})
            continue
        if not crop:
            regions = [{**regions[0], "id": "full-frame", "name": "전체 이미지",
                        "roi": [0, 0, row["width"], row["height"]]}]
        try:
            projected, issues = project_annotations(row, regions, len(class_names), domain=domain,
                                                    target_indices=target_indices, hook_index=hook_index,
                                                    scoped=scoped)
        except StudioError as exc:
            samples.append({**row, error: str(exc)})
            continue
        for issue in issues:
            if "class_index" in issue:
                issue["reason"] += f" · {class_names[issue['class_index']]}"
            notices.append({"image_id": row["id"], "name": row["name"], **issue})
        for region in regions:
            slot, region_id = region["slot"], region["id"]
            x, y, right, bottom = region["roi"]
            w, h = right-x, bottom-y
            shapes = projected[slot, region_id]
            conflicts = [item["reason"] for item in issues if item["type"] in {"conflict", "excluded"} and
                         item.get("slot") == slot and item.get("region") == region_id]
            boxes = [detection_box({"index": index, "outline": points}, w, h) for index, points, _, _ in shapes]
            sha = hashlib.sha256(f"{row['sha']}:{recipe_id}:{slot}:{region_id}".encode()).hexdigest()
            binding = {**region, "recipe": recipe_id, "version": config["version"], field: region["roi"]}
            if not appearance:
                binding["appearance"] = False
                binding["marking"] = True
            marking_meta = {"mark_label": None, "mark_status": "unknown", "mark_text": "",
                            "mark_cases": "", "mark_error": ""} if appearance else {}
            sample = {**row, "name": f"{row['name']} · 슬롯 {slot} · {region['name']}",
                            "sha": sha, "source_sha": row["sha"], "width": w, "height": h,
                            "position": region["view_name"] if region["view_name"] in VIEWS else row["position"],
                            "capture_id": region["capture"], "gripper_slot": slot if crop else row["gripper_slot"],
                            **marking_meta, label: None if row[label] is None else yolo_text(boxes),
                            "roi_training_shapes": shapes, "view_binding": binding}
            if conflicts:
                sample[error] = " ".join(dict.fromkeys(conflicts))
            if not crop:
                sample["recipe_frame"] = {key: binding[key] for key in ("view", "view_name", "capture", "size")}
                sample.pop("view_binding")
                sample["sha"] = row["sha"]
            samples.append(sample)
    return samples, notices
