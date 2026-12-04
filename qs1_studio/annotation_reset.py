"""Recoverable reset of Studio-owned annotation work files and active label records."""
import base64
import json
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from .annotation_state import current_epoch, epoch_key, record_source, source_key
from .classes import is_mark
from .core import StudioError, atomic_write, digest, read_json, write_json
from .store import now

DOMAINS = {
    "appearance": ("label", "geometry", "label_error"),
    "marking": ("mark_label", "mark_geometry", "mark_error", "mark_status", "mark_source", "mark_text", "mark_cases"),
}
MODES = {"외관 라벨만 초기화": ("appearance",), "마킹 라벨만 초기화": ("marking",),
         "전체 라벨링 초기화": ("appearance", "marking")}


def annotation_root(catalog):
    return catalog.root / "라벨링 초기화 백업"


def key_for(operation):
    return "annotation_operation:" + operation


def dir_for(catalog):
    return annotation_root(catalog) / f"{now()[:19].replace(':', '')}-{uuid4().hex[:10]}"


def blob(data):
    return base64.b64encode(data).decode("ascii")


def unblob(data):
    return base64.b64decode(data, validate=True)


def read_setting(db, key):
    found = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(found[0]) if found else None


def work_path(catalog, relative):
    root = (catalog.root / "라벨링 작업").resolve()
    path = (catalog.root / relative).resolve()
    if (not path.is_relative_to(root) or path.suffix.lower() != ".json"
            or path.parent.name != "작업 이미지" or path.parent.parent.parent != root
            or path != catalog.root / relative):
        raise StudioError("작업 라벨 파일 경로를 확인할 수 없습니다.")
    return path


def known_sources(db, row):
    result = {fields[0]: read_setting(db, source_key(row["id"], fields[0])) for fields in DOMAINS.values()}
    history = db.execute("""SELECT path,validation FROM annotation_history WHERE image=? AND scope='original'
                          ORDER BY rowid DESC LIMIT 1""", (row["id"],)).fetchone()
    if history:
        issues = json.loads(history["validation"])
        for fields in DOMAINS.values():
            key, geometry, error = fields[:3]
            if result[key] is not None:
                continue
            if row[error] and key in issues:
                result[key] = {"path": history["path"], "sha": row["sha"]}
                continue
            shapes = json.loads(row[geometry])
            sources = {shape["source"] for shape in shapes if shape.get("source")}
            if len(sources) == 1:
                result[key] = {"path": sources.pop(), "sha": row["sha"]}
            elif row[error] or row[key]:
                result[key] = {"path": history["path"], "sha": row["sha"]}
    return result


def workspace_changes(catalog, images, domains):
    changes, notes, retained = [], [], {}
    for manifest in (catalog.root / "라벨링 작업").glob("*/session.json"):
        try:
            spec = read_json(manifest)
        except (OSError, ValueError):
            notes.append(f"{manifest.parent.name} · 손상된 작업 목록을 보존했습니다.")
            continue
        roi = spec.get("roi_kind")
        if roi and roi not in domains:
            continue
        for entry in spec.get("images", []):
            saved = entry["row"] if roi else entry
            row = images.get(saved["id"])
            if row is None or row["sha"] != saved.get("source_sha", saved["sha"]):
                continue
            image = manifest.parent / "작업 이미지" / entry["file"]
            path = image.with_suffix(".json")
            if not path.is_file():
                continue
            reference = {"path": str(path), "sha": row["sha"], "workspace_image": str(image),
                         "workspace_sha": entry.get("image_sha"), "roi": roi,
                         "assignment": entry.get("assignment")}
            original = None
            try:
                path = work_path(catalog, path.relative_to(catalog.root))
                if image.resolve().parent != path.parent or digest(image) != entry.get("image_sha"):
                    raise StudioError("작업 이미지의 원본 연결이 다릅니다.")
                original = path.read_bytes()
                obj = json.loads(original)
                if (PureWindowsPath(obj["imagePath"]).name != image.name or
                        (obj["imageWidth"], obj["imageHeight"]) != (saved["width"], saved["height"]) or
                        not isinstance(obj["shapes"], list)):
                    raise StudioError("JSON 이미지 연결 또는 해상도가 다릅니다.")
                if not all(isinstance(shape, dict) and isinstance(shape.get("label"), str) for shape in obj["shapes"]):
                    raise StudioError("검사 작업 종류를 식별할 수 없는 도형이 있습니다.")
                retained_shapes = [shape for shape in obj["shapes"]
                                   if ("marking" if is_mark(shape["label"]) else "appearance") not in domains]
                if len(retained_shapes) == len(obj["shapes"]):
                    updated = original
                else:
                    obj["shapes"] = retained_shapes
                    updated = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                notes.append(f"{row['name']} · {path.name} · 확인이 필요한 JSON을 보존했습니다. ({exc})")
                retained.setdefault(row["id"], []).append({"reference": reference,
                                                           "raw": blob(original) if original is not None else None})
                continue
            changes.append({"path": str(path.relative_to(catalog.root)), "before": blob(original), "after": blob(updated),
                            "image_id": row["id"], "reference": reference})
    return changes, notes, retained


def read_images(catalog, db, ids):
    selected = {}
    for image_id in sorted(set(ids)):
        saved = db.execute("SELECT * FROM images WHERE id=? AND deleted=0", (image_id,)).fetchone()
        if saved is None or digest(catalog.original(saved)) != saved["sha"]:
            raise StudioError(f"등록 원본과 일치하지 않습니다. · 이미지 ID {image_id}")
        selected[image_id] = dict(saved)
    if not selected:
        raise StudioError("이미지를 선택해 주세요.")
    return selected


def read_overrides(db, image_id, domains):
    rows = db.execute("""SELECT a.id AS assignment,a.active,l.domain,l.label,l.error,l.geometry
                         FROM view_assignments a JOIN view_labels l ON a.id=l.assignment
                         WHERE a.image=? ORDER BY a.id,l.domain""", (image_id,))
    return [dict(row) for row in rows if row["domain"] in domains]


def reset_values(row, domains):
    values = {"metadata_conflicts": row["metadata_conflicts"]}
    conflicts = json.loads(values["metadata_conflicts"])
    for domain in domains:
        fields = DOMAINS[domain]
        values.update({fields[0]: None, fields[1]: "[]", fields[2]: row[fields[2]]})
        conflicts.pop(fields[0], None)
        if domain == "marking":
            values.update(mark_status="unknown", mark_source="", mark_text="", mark_cases="")
    values["metadata_conflicts"] = json.dumps(conflicts, ensure_ascii=False)
    return values


def check_files(catalog, files):
    for file in files:
        path = work_path(catalog, file["path"])
        if not path.is_file() or path.read_bytes() != unblob(file["before"]):
            raise StudioError(f"백업 이후 작업 JSON이 변경됐습니다. · {path.name}")


def replace_files(catalog, files, *, roll_back=False):
    collisions = []
    for file in files:
        path = work_path(catalog, file["path"])
        before, after = map(unblob, (file["before"], file["after"]))
        expected, desired = (after, before) if roll_back else (before, after)
        current = path.read_bytes() if path.is_file() else None
        if current == desired:
            continue
        if current != expected:
            if roll_back:
                collisions.append(path.name)
                continue
            raise StudioError(f"다른 편집 내용을 보존했습니다. 작업 JSON을 확인해 주세요. · {path}")
        atomic_write(path, desired)
    if collisions:
        raise StudioError("다른 편집 내용을 덮어쓰지 않았습니다. 초기화 백업을 확인해 주세요. · " + ", ".join(collisions))


def apply_rows(db, entries):
    for entry in entries:
        image_id = entry["image_id"]
        values = entry["after"]
        db.execute("UPDATE images SET " + ", ".join(f"{field}=?" for field in values) + " WHERE id=?",
                   (*values.values(), image_id))
        for old in entry["roi_before"]:
            db.execute("DELETE FROM view_labels WHERE assignment=? AND domain=?", (old["assignment"], old["domain"]))
        for item in entry["roi_after"]:
            db.execute("INSERT INTO view_labels(assignment,domain,label,error,geometry) VALUES (?,?,?,?,?)",
                       tuple(item[key] for key in ("assignment", "domain", "label", "error", "geometry")))
        db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES (?,?)",
                   (epoch_key(image_id), str(entry["epoch_after"])))
        for column, sources in entry["sources_after"].items():
            if sources is None:
                db.execute("DELETE FROM settings WHERE key=?", (source_key(image_id, column),))
            else:
                record_source(db, {"id": image_id}, column, sources)


def finish_operation(directory, *, rolled_back=False):
    try:
        write_json(directory / "결과.json", {"completed": not rolled_back, "time": now()})
    except OSError:
        # The SQLite commit receipt determines recovery even if the file marker cannot be written.
        pass


def recover_operations(catalog):
    for journal in annotation_root(catalog).glob("*/backup.json"):
        if (journal.parent / "결과.json").is_file():
            continue
        payload = read_json(journal)
        with catalog.db() as db:
            db.execute("BEGIN IMMEDIATE")
            committed = read_setting(db, key_for(payload["id"]))
            if not committed:
                replace_files(catalog, payload["files"], roll_back=True)
        finish_operation(journal.parent, rolled_back=not committed)


def execute_operation(catalog, directory, make_payload):
    payload = None
    try:
        with catalog.db() as db:
            db.execute("BEGIN IMMEDIATE")
            payload = make_payload(db)
            check_files(catalog, payload["files"])
            write_json(directory / "backup.json", payload)
            replace_files(catalog, payload["files"])
            apply_rows(db, payload["images"])
            db.execute("INSERT INTO settings(key,value) VALUES (?,?)", (key_for(payload["id"]), "true"))
            if payload["kind"] == "restore":
                db.execute("INSERT INTO settings(key,value) VALUES (?,?)",
                           ("annotation_restored:" + payload["original"], "true"))
    except Exception:
        if payload and (directory / "backup.json").is_file():
            replace_files(catalog, payload["files"], roll_back=True)
            finish_operation(directory, rolled_back=True)
        raise
    finish_operation(directory)
    return {"count": len(payload["images"]), "backup": directory, "notes": payload.get("notes", [])}


def reset_annotations(catalog, image_ids, domains):
    from .annotation_recheck import check_reference
    from .datasets import marking_regions

    if not domains or set(domains) - set(DOMAINS):
        raise StudioError("초기화할 검사 범위를 선택해 주세요.")
    recover_operations(catalog)
    directory = dir_for(catalog)

    def build(db):
        selected = read_images(catalog, db, image_ids)
        files, notes, retained = workspace_changes(catalog, selected, domains)
        records, regions = catalog.class_records(), marking_regions(catalog)
        entries = []
        for row in selected.values():
            image_id = row["id"]
            after = reset_values(row, domains)
            versions = current_epoch(db, image_id)
            scopes = read_overrides(db, image_id, domains)
            # Keep unresolved ROI errors in place, with the active geometry and label removed.
            pending = [{**item, "label": None, "geometry": "[]"} for item in scopes if item["error"]]
            references = known_sources(db, row)
            sources = {}
            for domain in domains:
                column = DOMAINS[domain][0]
                eligible = [item["reference"] for item in files if item["image_id"] == image_id
                            and not item["reference"]["roi"]]
                invalid = [item["reference"] for item in retained.get(image_id, []) if not item["reference"]["roi"]]
                previous = references[column]
                checked = bool(previous and previous.get("verified_reset"))
                if row[DOMAINS[domain][2]] and previous:
                    for ref in previous.get("references", [previous]):
                        if ref.get("path") and not any(item["path"] == ref["path"] for item in [*eligible, *invalid]):
                            # External source files are read-only. A valid source may be
                            # superseded by this explicit reset; damaged evidence stays pending.
                            try:
                                check_reference(catalog, row, ref, column, records, regions, compare=False)
                            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                                invalid.append(ref)
                            else:
                                checked = True
                sources[column] = {"reset": True, "sha": row["sha"], "epoch": versions+1,
                                   "references": [*invalid, *eligible], "verified_reset": checked and not invalid}
            entries.append({"image_id": image_id, "sha": row["sha"], "image_name": row["name"],
                            "before": {field: row[field] for field in after}, "after": after,
                            "sources_before": {key: read_setting(db, source_key(image_id, key)) for key in sources},
                            "sources_after": sources, "epoch_before": versions, "epoch_after": versions+1,
                            "roi_before": scopes, "roi_after": pending})
        return {"id": directory.name, "kind": "reset", "created": now(), "domains": list(domains),
                "images": entries, "files": files, "retained": retained, "notes": notes}

    return execute_operation(catalog, directory, build)


def available_restores(catalog):
    result = []
    with catalog.db() as db:
        for journal in sorted(annotation_root(catalog).glob("*/backup.json"), reverse=True):
            if read_setting(db, key_for(journal.parent.name)) and not read_setting(
                    db, "annotation_restored:" + journal.parent.name):
                payload = read_json(journal)
                if payload["kind"] == "reset":
                    result.append((journal.parent, payload))
    return result


def restore_annotations(catalog, backup):
    recover_operations(catalog)
    backup = Path(backup).resolve()
    selected = next((payload for path, payload in available_restores(catalog) if path == backup), None)
    if selected is None:
        raise StudioError("복원할 초기화 백업을 찾을 수 없습니다.")
    directory = dir_for(catalog)

    def build(db):
        rows = read_images(catalog, db, [entry["image_id"] for entry in selected["images"]])
        entries = []
        for entry in selected["images"]:
            image_id = entry["image_id"]
            row = rows[image_id]
            generation = current_epoch(db, image_id)
            if (row["sha"] != entry["sha"] or generation != entry["epoch_after"] or
                    any(row[field] != value for field, value in entry["after"].items()
                        if field not in {"label_error", "mark_error"}) or
                    read_overrides(db, image_id, selected["domains"]) != entry["roi_after"] or
                    any(read_setting(db, source_key(image_id, key)) != receipt
                        for key, receipt in entry["sources_after"].items())):
                raise StudioError(f"초기화 후 새 검수 또는 라벨 작업이 있어 덮어쓰지 않았습니다. · {row['name']}")
            for item in entry["roi_before"]:
                assignment = db.execute("SELECT image,active FROM view_assignments WHERE id=?", (item["assignment"],)).fetchone()
                if not assignment or (assignment["image"], assignment["active"]) != (image_id, item["active"]):
                    raise StudioError(f"초기화 후 검사 영역 연결이 변경됐습니다. · {row['name']}")
            entries.append({**entry, "before": entry["after"], "after": entry["before"],
                            "epoch_before": generation, "epoch_after": generation+1,
                            "roi_before": entry["roi_after"], "roi_after": entry["roi_before"],
                            "sources_before": entry["sources_after"], "sources_after": entry["sources_before"]})
        files = [{**file, "before": file["after"], "after": file["before"]} for file in selected["files"]]
        return {"id": directory.name, "original": selected["id"], "kind": "restore", "created": now(),
                "domains": selected["domains"], "images": entries, "files": files}

    return execute_operation(catalog, directory, build)
