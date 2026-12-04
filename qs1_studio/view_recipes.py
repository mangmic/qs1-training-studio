"""Versioned camera layouts and isolated image-to-capture assignments."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from .capture_metadata import identity, image_location, physical_view
from .core import StudioError, digest, image_load, read_json
from .geometry import crop_image, project_box, validate_roi
from .store import now

VIEW_NAMES = ("정면", "후면", "상면", "하면", "좌측면", "우측면")
VIEW_PREPROCESSING = {"camera": "uint8 BGR", "roi": "xyxy pixels", "detection": "YOLO26 RGB letterbox",
                      "classification": "RGB square pad and bilinear"}


def validate_view_recipe(config, *, complete=True):
    if not config.get("product", "").strip():
        raise StudioError("제품 모델을 입력해 주세요.")
    views = config["views"]
    names = [view["name"].strip() for view in views]
    ids = [view["id"] for view in views]
    if len(set(ids)) != len(views) or not all(names) or len(set(names)) != len(names):
        raise StudioError("촬영 방향 이름은 비어 있거나 중복될 수 없습니다.")
    enabled = {view["id"] for view in views if view["enabled"]}
    captures = config["captures"]
    configured = []
    keys, sizes = set(), {}
    for row in captures:
        slot, key, view = row["slot"], row["capture"].strip(), row["view"]
        if type(slot) is not int or slot not in (1, 2) or not key or view not in ids or (key, slot) in keys:
            raise StudioError("촬영 순서에서 제품 번호와 촬영 방향을 확인해 주세요.")
        keys.add((key, slot))
        size = tuple(row["size"])
        if sizes.setdefault(key, size) != size:
            raise StudioError("같은 촬영의 제품 슬롯은 카메라 해상도가 같아야 합니다.")
        if view not in enabled:
            continue
        validate_roi(row["product_roi"], size)
        if row["marking"]:
            validate_roi(row["mark_roi"], size)
        if not (row["appearance"] or row["marking"]):
            raise StudioError("사용 중인 촬영에는 외관 또는 마킹 검사를 지정해 주세요.")
        if row.get("mode", "B") not in {"A", "B", "C"} or (row.get("mode") == "C" and not row["appearance"]):
            raise StudioError("외관 검사 모드를 확인해 주세요.")
        if any(not 0 < row.get(field, .25) < 1 for field in ("appearance_conf", "mark_conf")):
            raise StudioError("검출 기준은 0보다 크고 1보다 작아야 합니다.")
        configured.append(row)
    slots = {row["slot"] for row in configured}
    if complete and not slots:
        raise StudioError("사용할 검사 촬영을 한 개 이상 설정해 주세요.")
    for slot in slots if complete else ():
        required = [row for row in configured if row["slot"] == slot and row["required"]]
        if not required:
            raise StudioError(f"제품 {slot}에 최소 한 개의 필수 촬영을 지정해 주세요.")
        if config["product"].strip().casefold() == "qs1" and not any(row["marking"] for row in required):
            raise StudioError(f"제품 {slot}에 필수 레이저 마킹 촬영을 지정해 주세요.")
    return configured


def save_view_recipe(catalog, config):
    from .fixed_roi import SCHEMA, validate_fixed

    fixed = config.get("schema") == SCHEMA
    if fixed:
        validate_fixed(config, catalog)
        config = {**config, "product": config["product"].strip(), "name": config["name"].strip(),
                  "coordinates": {"format": "xyxy", "units": "source_pixels", "origin": "top_left",
                                  "right_bottom": "exclusive"}}
    else:
        config = {**config, "product": config["product"].strip(), "preprocessing": VIEW_PREPROCESSING, "captures": [
            {"mode": "B", "appearance_conf": .25, "mark_conf": .25, **row, "capture": row["capture"].strip()}
            for row in config["captures"]]}
        validate_view_recipe(config)
    recipe_id = "view-" + uuid4().hex[:12]
    with catalog.db() as db:
        if fixed:
            db.execute("BEGIN IMMEDIATE")
            versions = (json.loads(row[0]) for row in db.execute("SELECT config FROM view_recipes"))
            latest = max((item["version"] for item in versions
                          if item.get("schema") == SCHEMA and item.get("family") == config["family"]), default=0)
            config["version"] = max(latest + 1, config.get("version", 1))
            config["approved"] = config.get("approved") is True
        db.execute("INSERT INTO view_recipes VALUES (?,?,?,?)",
                   (recipe_id, config["product"].strip(), json.dumps(config, ensure_ascii=False), now()))
    return recipe_id


def view_recipes(catalog):
    with catalog.db() as db:
        items = []
        archived = {row[0].removeprefix("roi_deleted:") for row in
                    db.execute("SELECT key FROM settings WHERE key GLOB 'roi_deleted:*'")}
        for row in db.execute("SELECT id,product,created,config FROM view_recipes ORDER BY rowid DESC"):
            item = dict(row)
            if item["id"] in archived:
                continue
            config = json.loads(item.pop("config"))
            items.append({**item, **{field: config.get(field) for field in ("schema", "name", "version", "approved", "sequence")}})
        return items


def get_view_recipe(catalog, recipe_id):
    with catalog.db() as db:
        row = db.execute("SELECT config FROM view_recipes WHERE id=?", (recipe_id,)).fetchone()
        archived = db.execute("SELECT 1 FROM settings WHERE key=?", ("roi_deleted:" + recipe_id,)).fetchone()
    if not row or archived:
        raise StudioError("저장한 검사 영역 버전을 찾을 수 없습니다.")
    return json.loads(row["config"])


def remember_recipe_use(catalog, recipe_id):
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM settings WHERE key=?", ("roi_deleted:" + recipe_id,)).fetchone():
            raise StudioError("삭제된 ROI 레시피 버전입니다. 다른 버전을 선택해 주세요.")
        db.execute("INSERT OR IGNORE INTO settings(key,value) VALUES (?,?)", ("roi_used:" + recipe_id, "true"))


def delete_unused_fixed(catalog, recipe_id):
    from .fixed_roi import SCHEMA

    config = get_view_recipe(catalog, recipe_id)
    if config.get("schema") != SCHEMA or config.get("approved"):
        raise StudioError("승인된 버전이나 이전 형식의 레시피는 삭제할 수 없습니다.")
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        if (db.execute("SELECT 1 FROM settings WHERE key=?", ("roi_used:" + recipe_id,)).fetchone() or
                db.execute("SELECT 1 FROM view_assignments WHERE recipe=?", (recipe_id,)).fetchone()):
            raise StudioError("이미지 또는 데이터셋에서 사용한 레시피 버전입니다.")
        paths = {Path(row[0]) / "manifest.json" for row in db.execute("SELECT path FROM datasets")}
        paths.update((catalog.root / "데이터셋").glob("*/manifest.json"))
        paths.update((catalog.root / "마킹 데이터셋").glob("*/manifest.json"))
        for path in paths:
            try:
                manifest = read_json(path)
                used = ((manifest.get("roi_recipe") or {}).get("id") == recipe_id or
                        any((row.get("view_binding") or {}).get("recipe") == recipe_id
                            for row in manifest.get("samples", [])))
            except (OSError, ValueError, AttributeError) as exc:
                raise StudioError(f"사용 여부를 확인할 수 없는 데이터셋이 있습니다. · {path}") from exc
            if used:
                raise StudioError("데이터셋에서 사용한 레시피 버전은 삭제할 수 없습니다.")
        db.execute("INSERT OR IGNORE INTO settings(key,value) VALUES (?,?)", ("roi_deleted:" + recipe_id, "true"))


def assign_capture(catalog, rows, recipe_id, capture, physical=None, *, slots=None):
    config = get_view_recipe(catalog, recipe_id)
    entries = [entry for entry in validate_view_recipe(config)
               if entry["capture"] == capture and (slots is None or entry["slot"] in slots)]
    if not rows or not entries:
        raise StudioError("이미지와 적용할 촬영을 선택해 주세요.")
    if physical and len(rows) != 1:
        raise StudioError("제품 고유 ID는 한 이미지씩 입력해 주세요.")
    physical = {slot: identity.strip() for slot, identity in (physical or {}).items()}
    if set(physical) - {entry["slot"] for entry in entries}:
        raise StudioError("선택한 촬영에 없는 제품 슬롯의 ID입니다.")
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        for row in rows:
            saved = db.execute("SELECT * FROM images WHERE id=? AND deleted=0", (row["id"],)).fetchone()
            if not saved or saved["sha"] != row["sha"] or (saved["width"], saved["height"]) != tuple(entries[0]["size"]):
                raise StudioError(f"카메라 해상도 또는 원본 이미지가 일치하지 않습니다. · {row['name']}")
            if saved["product"] and saved["product"].strip().casefold() != config["product"].strip().casefold():
                raise StudioError(f"등록 제품과 검사 영역 버전의 제품이 다릅니다. · {row['name']}")
            previous = dict(db.execute("SELECT slot,physical_id FROM view_assignments WHERE image=? AND capture=? AND active=1",
                                       (row["id"], capture)).fetchall())
            identities = {**previous, **physical}
            if len(entries) == 1:
                slot = entries[0]["slot"]
                if slot not in physical and not identities.get(slot):
                    identities[slot] = saved["product_id"].strip()
            used = [identity.casefold() for identity in identities.values() if identity]
            if len(set(used)) != len(used):
                raise StudioError("서로 다른 제품 슬롯에는 서로 다른 고유 ID가 필요합니다.")
            db.execute("UPDATE view_assignments SET active=0 WHERE image=? AND (recipe<>? OR capture<>?)",
                       (row["id"], recipe_id, capture))
            for entry in entries:
                slot = entry["slot"]
                db.execute("UPDATE view_assignments SET active=0 WHERE image=? AND slot=?", (row["id"], slot))
                db.execute("""INSERT INTO view_assignments(recipe,image,slot,capture,physical_id) VALUES (?,?,?,?,?)
                    ON CONFLICT(recipe,image,slot,capture,physical_id) DO UPDATE SET active=1""",
                           (recipe_id, row["id"], slot, capture, identities.get(slot, "")))


def assignments(catalog, image_ids=None):
    specs = {}
    with catalog.db() as db:
        rows = [dict(row) for row in db.execute("""SELECT a.* FROM view_assignments a
              JOIN images i ON i.id=a.image WHERE a.active=1 AND i.deleted=0 ORDER BY a.id""")]
        labels = {(label["assignment"], label["domain"]): dict(label)
                  for label in db.execute("SELECT * FROM view_labels")}
    for row in rows:
        if image_ids is not None and row["image"] not in image_ids:
            continue
        if row["recipe"] not in specs:
            config = get_view_recipe(catalog, row["recipe"])
            specs[row["recipe"]] = ({(entry["capture"], entry["slot"]): entry
                                     for entry in validate_view_recipe(config)},
                                    {view["id"]: view for view in config["views"]}, config["product"])
        captures, names, product = specs[row["recipe"]]
        part = captures[(row["capture"], row["slot"])]
        view = names[part["view"]]
        yield {**row, **part, "view_name": view["name"], "view_direction": physical_view(view), "product_model": product,
               "roi_labels": {domain: labels[(row["id"], domain)] for domain in ("appearance", "marking", "quality")
                              if (row["id"], domain) in labels}}


def roi_field(domain):
    return "product_roi" if domain == "appearance" else "mark_roi"


def view_sample(catalog, image, binding, domain, peers):
    """Retain source geometry and report every annotation excluded by active crops."""
    from .datasets import parse_yolo, yolo_text

    if not binding[domain]:
        raise StudioError("이 촬영에서 선택한 검사를 사용하지 않습니다.")
    size = tuple(binding["size"])
    if size != (image["width"], image["height"]):
        raise StudioError("등록 해상도가 ROI와 일치하지 않습니다.")
    field = roi_field(domain)
    label, err, classes = ("label", "label_error", len(catalog.classes())) if domain == "appearance" else (
        "mark_label", "mark_error", 1)
    override = binding["roi_labels"].get(domain)
    if override and override["error"]:
        raise StudioError(override["error"])
    if image.get(err) and not override:
        raise StudioError(image[err])
    original = parse_yolo(image[label] or "", classes)
    projected = []
    for box in original:
        contained = []
        for peer in peers:
            if not peer[domain]:
                continue
            try:
                contained.append((peer["id"], project_box(box, size, peer[field])))
            except StudioError:
                continue
        if not contained:
            raise StudioError("ROI 밖에 있거나 경계에서 잘리는 원본 라벨이 있습니다. 검사 영역을 수정해 주세요.")
        if len(contained) > 1:
            raise StudioError("원본 라벨이 두 제품 슬롯의 ROI에 포함됩니다. 각 제품의 경계를 확인해 주세요.")
        target, result = contained[0]
        if target == binding["id"]:
            projected.append(result)
    region = binding[field]
    if override:
        if override["label"] == "" and projected:
            raise StudioError("현재 ROI의 빈 라벨과 보존된 원본 라벨이 일치하지 않습니다.")
        projected = [project_box(box, size, region) for box in parse_yolo(override["label"] or "", classes)]
    return override["label"] if override and override["label"] is None else (
        None if image[label] is None and not override else yolo_text(projected))


def assigned_samples(catalog, domain, *, product=None, image_ids=None):
    bindings = defaultdict(list)
    for binding in assignments(catalog, image_ids):
        bindings[binding["image"]].append(binding)
    samples = []
    for image in catalog.images_by_id(bindings):
        direction, capture, slot = image_location(image)
        enabled = [binding for binding in bindings[image["id"]] if binding[domain]
                   and (not capture or identity(capture) == identity(binding["capture"]))
                   and (not direction or not binding["view_direction"] or direction == binding["view_direction"])
                   and (slot is None or slot == binding["slot"])]
        for binding in enabled:
            if product and binding["product_model"].casefold() != product.casefold():
                continue
            region = binding[roi_field(domain)]
            sha = hashlib.sha256(f"{image['sha']}:{binding['id']}:{domain}".encode()).hexdigest()
            row = {**image, "sha": sha, "source_sha": image["sha"],
                   "width": region[2]-region[0], "height": region[3]-region[1],
                   "product": binding["product_model"], "position": binding["view_direction"] or direction,
                   "capture_id": binding["capture"], "gripper_slot": binding["slot"],
                   "product_id": binding["physical_id"], "view_binding": {key: binding[key] for key in
                    ("recipe", "slot", "view_name", "capture", "size", "mark_roi", "product_roi", "required",
                     "appearance", "marking")},
                   "name": f"{image['name']} · 제품 {binding['slot']} · {binding['view_name']}"}
            label, error = ("label", "label_error") if domain == "appearance" else ("mark_label", "mark_error")
            try:
                row[label] = view_sample(catalog, image, binding, domain, enabled)
                row[error] = ""
            except StudioError as exc:
                row[error] = str(exc)
            quality = binding["roi_labels"].get("quality")
            if quality:
                row["category"] = quality["label"]
            elif len(bindings[image["id"]]) > 1:
                row["category"] = "unknown"
            if domain == "marking":
                override = binding["roi_labels"].get("marking")
                if override and not row[error]:
                    row["mark_status"] = "present" if row[label] else ("absent" if row[label] == "" else "unknown")
                elif len(enabled) > 1 and not row[label]:
                    row["mark_status"] = "unknown"
                    row[label] = None
            elif binding["marking"]:
                try:
                    row["mark_view_label"] = view_sample(catalog, image, binding, "marking", bindings[image["id"]])
                    if row["mark_view_label"]:
                        row["mark_status"] = "present"
                    elif binding["roi_labels"].get("marking") and row["mark_view_label"] == "":
                        row["mark_status"] = "absent"
                    elif len(bindings[image["id"]]) > 1 or image["mark_status"] != "absent":
                        row["mark_status"] = "unknown"
                except StudioError as exc:
                    row["mark_error"] = str(exc)
            samples.append(row)
    return samples


def save_roi_label(catalog, binding, domain, label, error="", *, expected=None, expected_epoch=None):
    from .annotation_state import current_epoch

    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        active = db.execute("SELECT active,image FROM view_assignments WHERE id=?", (binding,)).fetchone()
        if not active or not active["active"]:
            raise StudioError("이미지의 ROI 설정이 변경되었습니다. 현재 영역의 작업을 다시 열어 주세요.")
        if expected_epoch is not None and current_epoch(db, active["image"]) != expected_epoch:
            raise StudioError("초기화 또는 복원 이전 ROI 작업입니다.")
        old = db.execute("SELECT label FROM view_labels WHERE assignment=? AND domain=?", (binding, domain)).fetchone()
        if expected is not None and (old["label"] if old else None) != expected[0]:
            raise StudioError("다른 작업에서 이 ROI의 라벨을 변경했습니다.")
        db.execute("""INSERT INTO view_labels(assignment,domain,label,error) VALUES (?,?,?,?)
            ON CONFLICT(assignment,domain) DO UPDATE SET label=excluded.label,error=excluded.error""",
                   (binding, domain, label, error))
        if label is None and not error:
            db.execute("UPDATE view_labels SET geometry='[]' WHERE assignment=? AND domain=?", (binding, domain))


def source_path(catalog, row):
    return catalog.original({**row, "sha": row.get("source_sha", row["sha"])})


def load_sample(catalog, row, domain):
    path = source_path(catalog, row)
    if digest(path) != row.get("source_sha", row["sha"]):
        raise StudioError(f"원본 파일이 변경되었습니다. · {row['name']}")
    frame = image_load(path)
    binding = row.get("view_binding")
    return crop_image(frame, binding[roi_field(domain)], binding["size"]) if binding else frame
