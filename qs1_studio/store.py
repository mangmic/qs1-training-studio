"""SQLite catalog for source images, dataset snapshots and model versions."""
import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .capture_metadata import migrate_capture_metadata, split_location
from .classes import MARK_CLASS, is_mark, key, legacy_record, resolve, validate_records
from .core import (CATEGORIES, FORMATS, MARK_EXPECTATIONS, PRESENCE_STATUSES, StudioError, atomic_write, digest,
                   fingerprint, image_decode, png, thumbnail_jpeg)

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Catalog:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.library = self.root / "라벨링"
        self.library.mkdir(exist_ok=True)
        existing = (self.root / "studio.sqlite3").exists()
        with self.db() as db:
            base_schema = """
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY, sha TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
                    suffix TEXT NOT NULL, phash TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                    category TEXT NOT NULL DEFAULT 'unknown', product TEXT NOT NULL DEFAULT '',
                    position TEXT NOT NULL DEFAULT '', capture_group TEXT NOT NULL DEFAULT '',
                    label TEXT, version TEXT, deleted INTEGER NOT NULL DEFAULT 0,
                    image_tag TEXT NOT NULL DEFAULT '', product_id TEXT NOT NULL DEFAULT '',
                    defect_category TEXT NOT NULL DEFAULT '', label_error TEXT NOT NULL DEFAULT '',
                    mark_status TEXT NOT NULL DEFAULT 'unknown', mark_text TEXT NOT NULL DEFAULT '',
                    mark_label TEXT, mark_error TEXT NOT NULL DEFAULT '', mark_cases TEXT NOT NULL DEFAULT '');
                CREATE TABLE IF NOT EXISTS datasets (
                    version TEXT PRIMARY KEY, path TEXT NOT NULL, created TEXT NOT NULL, counts TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, arch TEXT NOT NULL, version TEXT,
                    created TEXT NOT NULL, path TEXT NOT NULL, sha TEXT NOT NULL, run TEXT,
                    parameters TEXT NOT NULL, validation TEXT NOT NULL, test TEXT NOT NULL DEFAULT '{}',
                    export TEXT NOT NULL DEFAULT '{}', approved INTEGER NOT NULL DEFAULT 0,
                    kind TEXT NOT NULL DEFAULT 'appearance', UNIQUE(path, sha));
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY, created TEXT NOT NULL, model TEXT, status TEXT NOT NULL,
                    payload TEXT NOT NULL);
            """
            definitions = {"images": {
                **dict.fromkeys(("image_tag", "product_id", "defect_category", "label_error", "mark_text",
                                 "mark_error", "mark_cases"), "TEXT NOT NULL DEFAULT ''"),
                "mark_status": "TEXT NOT NULL DEFAULT 'unknown'", "mark_label": "TEXT",
                "mark_expectation": "TEXT NOT NULL DEFAULT 'auto'", "presence_status": "TEXT NOT NULL DEFAULT 'unknown'",
                "capture_id": "TEXT NOT NULL DEFAULT ''", "gripper_slot": "INTEGER CHECK(gripper_slot IN (1,2))",
                **dict.fromkeys(("category_source", "mark_source"), "TEXT NOT NULL DEFAULT ''"),
                **dict.fromkeys(("geometry", "mark_geometry"), "TEXT NOT NULL DEFAULT '[]'"),
                "metadata_conflicts": "TEXT NOT NULL DEFAULT '{}'",
            }, "models": {"kind": "TEXT NOT NULL DEFAULT 'appearance'"},
                "view_labels": {"geometry": "TEXT NOT NULL DEFAULT '[]'"}}
            migrations = []
            for table, fields in definitions.items():
                columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                migrations.extend((table, name, sql) for name, sql in fields.items() if name not in columns)
            capture_migration_key = "capture_metadata_v1"
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            required_tables = {"settings", "images", "datasets", "models", "inspections", "comparison_test_samples", "recipes",
                               "marking_freezes", "view_recipes", "view_assignments", "view_labels", "annotation_history",
                               "metadata_history"}
            capture_migration = "settings" not in tables or not db.execute(
                "SELECT 1 FROM settings WHERE key=?", (capture_migration_key,)).fetchone()
            if existing and (migrations or capture_migration or not required_tables <= tables):
                backup = self.root / "백업"
                backup.mkdir(exist_ok=True)
                with closing(sqlite3.connect(backup / f"studio-{uuid4().hex[:8]}.sqlite3")) as target:
                    db.backup(target)
            db.executescript(base_schema)
            db.execute("BEGIN IMMEDIATE")
            for table, column, sql in migrations:
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                    continue
                if column not in {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql}")
            db.execute("""CREATE TABLE IF NOT EXISTS comparison_test_samples (
                key TEXT PRIMARY KEY, experiment TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS recipes (
                id TEXT PRIMARY KEY, product TEXT NOT NULL, created TEXT NOT NULL,
                appearance TEXT NOT NULL, marking TEXT, config TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS marking_freezes (
                model TEXT PRIMARY KEY, settings TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS view_recipes (
                id TEXT PRIMARY KEY, product TEXT NOT NULL, config TEXT NOT NULL, created TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS view_assignments (
                id INTEGER PRIMARY KEY, recipe TEXT NOT NULL, image INTEGER NOT NULL, slot INTEGER NOT NULL,
                capture TEXT NOT NULL, physical_id TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
                UNIQUE(recipe,image,slot,capture,physical_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS view_labels (
                assignment INTEGER NOT NULL, domain TEXT NOT NULL, label TEXT, error TEXT NOT NULL,
                geometry TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY(assignment,domain))""")
            db.execute("""CREATE TABLE IF NOT EXISTS annotation_history (
                image INTEGER NOT NULL, scope TEXT NOT NULL, checksum TEXT NOT NULL, path TEXT NOT NULL,
                imported TEXT NOT NULL, raw BLOB NOT NULL, validation TEXT NOT NULL,
                PRIMARY KEY(image,scope,checksum,path))""")
            db.execute("""CREATE TABLE IF NOT EXISTS metadata_history (
                id INTEGER PRIMARY KEY, image INTEGER NOT NULL, field TEXT NOT NULL,
                previous TEXT NOT NULL, current TEXT NOT NULL, source TEXT NOT NULL, created TEXT NOT NULL)""")
            if not db.execute("SELECT 1 FROM settings WHERE key=?", (capture_migration_key,)).fetchone():
                migrate_capture_metadata(db, now())
                db.execute("INSERT INTO settings VALUES (?, 'true')", (capture_migration_key,))

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.root / "studio.sqlite3", timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def setting(self, key, default=None):
        with self.db() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set(self, key, value):
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, json.dumps(value, ensure_ascii=False)))

    def original(self, row):
        return self.root / "원본" / (row["sha"] + row["suffix"])

    def counterpart(self, row):
        return self.library / (row["sha"][:16] + ".png")

    def thumbnail(self, row):
        return self.root / "썸네일" / (row["sha"] + ".jpg")

    def import_image(self, path, category="unknown", product="", position="", capture_group="", image_tag="",
                     product_id="", defect_category="", mark_status="unknown", mark_text="", mark_cases="",
                     mark_expectation="auto", presence_status="unknown", capture_id="", gripper_slot=None):
        path = Path(path)
        if (path.suffix.lower() not in FORMATS or category not in CATEGORIES
                or mark_status not in {"present", "absent", "unknown"} or mark_expectation not in MARK_EXPECTATIONS
                or presence_status not in PRESENCE_STATUSES):
            raise StudioError("지원하지 않는 이미지 형식 또는 품질 분류입니다.")
        position, capture_id, gripper_slot = split_location(position, capture_id, gripper_slot)
        if gripper_slot is not None and (type(gripper_slot) is not int or gripper_slot not in (1, 2)):
            raise StudioError("그리퍼 슬롯은 1, 2 또는 미지정을 선택해 주세요.")
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        with self.db() as db:
            row = db.execute("SELECT * FROM images WHERE sha=?", (sha,)).fetchone()
            if row and not row["deleted"]:
                return False
        image = image_decode(data)
        height, width = image.shape[:2]
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM images WHERE sha=?", (sha,)).fetchone()
            if row and not row["deleted"]:
                return False
            record = row or {"sha": sha, "suffix": path.suffix.lower()}
            atomic_write(self.original(record), data)
            atomic_write(self.counterpart(record), png(image))
            # Thumbnail errors do not prevent retaining the inspection frame.
            try:
                atomic_write(self.thumbnail(record), thumbnail_jpeg(image))
            except (OSError, StudioError):
                pass
            if row:
                db.execute("""UPDATE images SET deleted=0, label=NULL, label_error='', mark_status='unknown',
                    mark_label=NULL, mark_error='', mark_text='', mark_cases='', category=?, product=?, position=?,
                    capture_group=?, image_tag=?, product_id=?, defect_category=? WHERE id=?""",
                           (category, product, position, capture_group, image_tag, product_id, defect_category, row["id"]))
                image_id = row["id"]
            else:
                inserted = db.execute("""INSERT INTO images
                    (sha,name,suffix,phash,width,height,category,product,position,capture_group,image_tag,
                     product_id,defect_category) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                           (sha, path.name, record["suffix"], fingerprint(image), width, height,
                            category, product, position, capture_group, image_tag, product_id, defect_category))
                image_id = inserted.lastrowid
            db.execute("""UPDATE images SET mark_status=?, mark_text=?, mark_cases=?, mark_label=?,
                       mark_expectation=?, presence_status=?,capture_id=?,gripper_slot=?,
                       category_source=?,mark_source=?,geometry='[]',mark_geometry='[]',metadata_conflicts='{}' WHERE id=?""",
                       (mark_status, "" if mark_status == "absent" else mark_text, mark_cases,
                            "" if mark_status == "absent" else None, mark_expectation, presence_status, capture_id, gripper_slot,
                            "manual" if category != "unknown" else "",
                        "manual" if mark_status != "unknown" else "", image_id))
        return True

    def images(self, category=None, search="", offset=0, limit=-1, *, marking=None):
        statement, args = "SELECT * FROM images WHERE deleted=0", []
        if category:
            statement += " AND category=?"
            args.append(category)
        if search:
            statement += """ AND (instr(name,?) OR instr(product,?) OR instr(position,?)
                OR instr(capture_group,?) OR instr(image_tag,?) OR instr(product_id,?) OR instr(defect_category,?)
                OR instr(mark_text,?) OR instr(capture_id,?))"""
            args.extend([search] * 9)
        if marking in {"present", "absent", "unknown"}:
            statement += " AND mark_status=?"
            args.append(marking)
        with self.db() as db:
            filtered = marking in {"ready", "pending"}
            rows = [dict(row) for row in db.execute(statement + " ORDER BY id LIMIT ? OFFSET ?",
                                                    (*args, -1 if filtered else limit, 0 if filtered else offset))]
        if filtered:
            from .review_status import COMPLETE, NOT_APPLICABLE, ReviewPolicy, marking_review
            policy = ReviewPolicy(self)
            filtered_rows = []
            for row in rows:
                state = marking_review(row, applicable=policy.marking_applicable(row)).state
                matches = state == COMPLETE if marking == "ready" else state not in {COMPLETE, NOT_APPLICABLE}
                if matches:
                    filtered_rows.append(row)
            rows = filtered_rows
            rows = rows[offset:] if limit < 0 else rows[offset:offset+limit]
        return rows

    def stats(self):
        with self.db() as db:
            return [dict(row) for row in db.execute(
                """SELECT category,count(*) AS total,
                   coalesce(sum(label_error='' AND (length(label)>0 OR (category='good' AND label=''))),0) AS ready
                   FROM images WHERE deleted=0 GROUP BY category""")]

    def annotation_totals(self):
        from .review_status import ReviewPolicy

        policy = ReviewPolicy(self)
        return policy.counts((row, policy.assess(row)) for row in self.images())

    def update_images(self, ids, category, product, position, capture_group, image_tag="", product_id="",
                      defect_category=""):
        self.patch_images(ids, dict(category=category, product=product, position=position, capture_group=capture_group,
                                   image_tag=image_tag, product_id=product_id, defect_category=defect_category))

    def verify_background(self, ids):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            for image_id in ids:
                row = db.execute("SELECT * FROM images WHERE id=? AND deleted=0", (image_id,)).fetchone()
                if row is None:
                    raise StudioError("선택한 이미지가 변경되었습니다. 다시 선택해 주세요.")
                if row["category"] != "good":
                    raise StudioError(f"{row['name']} · 먼저 외관 품질을 양품으로 지정해 주세요.")
                conflicts = self._checked_normal_conflicts(db, row)
                db.execute("""UPDATE images SET label=coalesce(label,''),label_error='',category_source='manual',
                              metadata_conflicts=? WHERE id=?""", (conflicts, image_id))

    def _checked_normal_conflicts(self, db, row):
        from .annotation_recheck import validate_normal_appearance

        try:
            validate_normal_appearance(self, db, dict(row))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise StudioError(f"{row['name']} · 양품 확인 실패 · {exc}") from exc
        conflicts = json.loads(row["metadata_conflicts"])
        conflicts.pop("label", None)
        return json.dumps(conflicts, ensure_ascii=False)

    def patch_images(self, ids, changes, *, verify_normal=False):
        allowed = {"category", "product", "position", "capture_group", "image_tag", "product_id", "defect_category",
                   "mark_status", "mark_text", "mark_cases", "mark_expectation", "presence_status", "capture_id", "gripper_slot"}
        if (not changes.keys() <= allowed or ("category" in changes and changes["category"] not in CATEGORIES)
                or ("mark_status" in changes and changes["mark_status"] not in {"present", "absent", "unknown"})
                or ("mark_expectation" in changes and changes["mark_expectation"] not in MARK_EXPECTATIONS)
                or ("presence_status" in changes and changes["presence_status"] not in PRESENCE_STATUSES)):
            raise StudioError("변경할 이미지 정보를 확인해 주세요.")
        if not changes:
            return
        if verify_normal and changes.get("category") != "good":
            raise StudioError("양품으로 분류한 뒤 확인해 주세요.")
        changes = dict(changes)
        if "position" in changes:
            view, capture, slot = split_location(changes["position"])
            changes["position"] = view
            if capture:
                changes.setdefault("capture_id", capture)
            if slot is not None:
                changes.setdefault("gripper_slot", slot)
        slot = changes.get("gripper_slot")
        if slot is not None and (type(slot) is not int or slot not in (1, 2)):
            raise StudioError("그리퍼 슬롯은 1, 2 또는 미지정을 선택해 주세요.")
        clause = ", ".join(f"{name}=?" for name in changes)
        args = list(changes.values())
        if "category" in changes:
            if verify_normal:
                clause += ", label=coalesce(label,''), label_error='', metadata_conflicts=?"
            else:
                clause += ", label=CASE WHEN category<>? AND label='' THEN NULL ELSE label END"
                args.append(changes["category"])
            clause += ", category_source='manual'"
        status = changes.get("mark_status")
        if status == "absent":
            if "mark_text" in changes:
                args[list(changes).index("mark_text")] = ""
            clause += ", mark_label=CASE WHEN coalesce(mark_label,'')='' THEN '' ELSE mark_label END"
            if "mark_text" not in changes:
                clause += ", mark_text=''"
        elif status:
            clause += """, mark_label=CASE WHEN mark_status<>? AND mark_label='' THEN NULL ELSE mark_label END"""
            args.append(status)
        if status:
            clause += ", mark_source='manual'"
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            for image_id in ids:
                previous = db.execute("SELECT * FROM images WHERE id=? AND deleted=0", (image_id,)).fetchone()
                if not previous:
                    if verify_normal:
                        raise StudioError("선택한 이미지가 변경되었습니다. 다시 선택해 주세요.")
                    continue
                normal_args = list(args)
                if verify_normal:
                    # The conflict placeholder follows the requested metadata
                    # fields, before the optional marking-transition value.
                    normal_args.insert(len(changes), self._checked_normal_conflicts(db, previous))
                for field in ("category", "mark_status", "mark_expectation", "presence_status", "position", "capture_id", "gripper_slot"):
                    if field in changes and changes[field] != previous[field]:
                        db.execute("INSERT INTO metadata_history(image,field,previous,current,source,created) VALUES(?,?,?,?,?,?)",
                                   (image_id, field, str(previous[field] or ""), str(changes[field] or ""), "manual", now()))
                db.execute(f"UPDATE images SET {clause} WHERE id=? AND deleted=0", (*normal_args, image_id))

    def images_by_id(self, ids):
        ids = sorted(set(ids))
        result = []
        with self.db() as db:
            for start in range(0, len(ids), 500):
                batch = ids[start:start + 500]
                marks = ",".join("?" for _ in batch)
                result.extend(dict(row) for row in db.execute(
                    f"SELECT * FROM images WHERE deleted=0 AND id IN ({marks}) ORDER BY id", batch))
        return result

    def product_models(self):
        with self.db() as db:
            names = [row[0] for row in db.execute("SELECT DISTINCT product FROM images WHERE product<>''")]
        return sorted({*names, *self.setting("product_models", [])}, key=str.casefold)

    def image_tags(self):
        with self.db() as db:
            return [row["image_tag"] for row in db.execute(
                "SELECT DISTINCT image_tag FROM images WHERE image_tag<>'' AND deleted=0 ORDER BY image_tag")]

    def rename_image_tag(self, current, updated):
        with self.db() as db:
            db.execute("UPDATE images SET image_tag=? WHERE image_tag=? AND deleted=0", (updated.strip(), current))

    def delete_images(self, ids):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany("UPDATE images SET deleted=1 WHERE id=?", [(image_id,) for image_id in ids])
            rows = [db.execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone() for image_id in ids]
        for row in filter(None, rows):
            image = self.counterpart(row)
            files = [path for path in (image, image.with_suffix(".json")) if path.is_file()]
            if files:
                archive = self.root / "삭제 자료 보관" / f"{row['id']}-{uuid4().hex[:8]}"
                archive.mkdir(parents=True)
                for path in files:
                    path.replace(archive / path.name)

    def classes(self):
        return self.setting("classes", ["불량"])

    def class_records(self):
        entries = self.setting("class_registry")
        return entries if entries is not None else [legacy_record(i, name) for i, name in enumerate(self.classes())]

    def annotation_catalog(self):
        return self.class_records()

    def update_class(self, identity, *, name, english="", category="defect", active=True):
        entries = self.class_records()
        entry = next((row for row in entries if row["id"] == identity), None)
        if not entry:
            raise StudioError("등록된 클래스를 찾을 수 없습니다.")
        name = name.strip()
        aliases = list(dict.fromkeys([*entry["aliases"], entry["name"], entry["english"]]))
        entry.update(name=name, english=english.strip(), category=category, active=active,
                     aliases=[alias for alias in aliases if key(alias) and key(alias) not in {key(name),key(english)}])
        self.save_class_records(entries)

    def save_class_records(self, entries):
        validate_records(entries)
        with self.db() as db:
            db.executemany("INSERT OR REPLACE INTO settings VALUES (?,?)", [
                ("classes", json.dumps([entry["name"] for entry in entries], ensure_ascii=False)),
                ("class_registry", json.dumps(entries, ensure_ascii=False))])

    def annotation_classes(self):
        classes = self.classes()
        if any(map(is_mark, classes)):
            raise StudioError("기존 외관 클래스의 laser_mark 이름이 예약 클래스와 충돌합니다. 기존 라벨과 모델은 보존되었습니다.")
        return [*classes, MARK_CLASS]

    def set_classes(self, classes):
        classes = [name.strip() for name in classes if name.strip()]
        if not classes or len(classes) != len({key(name) for name in classes}) or any(map(is_mark, classes)):
            raise StudioError("중복 없는 클래스를 한 줄에 하나씩 입력해 주세요.")
        old = self.classes()
        if classes[:len(old)] != old:
            with self.db() as db:
                if db.execute("SELECT 1 FROM images WHERE label IS NOT NULL LIMIT 1").fetchone():
                    raise StudioError("저장된 라벨의 클래스 ID를 유지하려면 기존 목록 끝에만 추가할 수 있습니다.")
        records = self.class_records()
        if classes[:len(old)] != old:
            records = []
        self.save_class_records([*records, *(legacy_record(i, name) for i,name in enumerate(classes) if i >= len(records))])

    def set_labels(self, labels):
        with self.db() as db:
            db.executemany("UPDATE images SET label=?,label_error='' WHERE id=? AND deleted=0",
                           [(label, image_id) for image_id, label in labels.items()])

    def set_label_errors(self, errors):
        with self.db() as db:
            db.executemany("UPDATE images SET label_error=? WHERE id=? AND deleted=0",
                           [(error, i) for i, error in errors.items()])

    def datasets(self):
        with self.db() as db:
            return [dict(row) for row in db.execute("SELECT * FROM datasets ORDER BY rowid DESC")]

    def add_dataset(self, version, path, counts, images):
        with self.db() as db:
            db.execute("INSERT INTO datasets VALUES (?,?,?,?)", (version, str(path), now(), json.dumps(counts)))
            db.executemany("UPDATE images SET version=? WHERE id=?", [(version, row["id"]) for row in images])

    def register_model(self, path, name, arch, version=None, run=None, parameters=None, validation=None, *,
                       kind="appearance"):
        path = Path(path).resolve(strict=True)
        if path.suffix.lower() != ".pt":
            raise StudioError("모델 등록에는 PyTorch .pt 파일이 필요합니다.")
        if kind not in {"appearance", "marking"}:
            raise StudioError("모델 유형이 잘못되었습니다.")
        sha = digest(path)
        with self.db() as db:
            db.execute("""INSERT OR IGNORE INTO models
                (id,name,arch,version,created,path,sha,run,parameters,validation,kind)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                       (uuid4().hex[:12], name, arch, version, now(), str(path), sha, str(run) if run else None,
                        json.dumps(parameters or {}, ensure_ascii=False), json.dumps(validation or {}, ensure_ascii=False),
                        kind))
            entry = db.execute("SELECT id,kind FROM models WHERE path=? AND sha=?", (str(path), sha)).fetchone()
            if entry["kind"] != kind:
                raise StudioError("같은 파일이 다른 검사 유형의 모델로 등록되어 있습니다.")
            return entry["id"]

    def models(self):
        with self.db() as db:
            return [dict(row) for row in db.execute("SELECT * FROM models ORDER BY rowid DESC")]

    def model(self, model_id):
        with self.db() as db:
            row = db.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
        if row is None:
            raise StudioError("등록된 모델을 찾을 수 없습니다.")
        return dict(row)

    def remove_model(self, model_id):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM recipes WHERE appearance=? OR marking=?", (model_id, model_id)).fetchone():
                raise StudioError("운영 레시피 이력에서 사용하는 모델은 삭제할 수 없습니다.")
            if any(model_id in (capture.get("appearance_model"), capture.get("marking_model"))
                   for row in db.execute("SELECT config FROM view_recipes")
                   for capture in json.loads(row[0])["captures"]):
                raise StudioError("촬영별 검사 레시피에서 사용하는 모델은 삭제할 수 없습니다.")
            active = db.execute("SELECT value FROM settings WHERE key='production'").fetchone()
            if active and json.loads(active[0]) == model_id:
                raise StudioError("운영 모델을 다른 승인 모델로 전환한 후 삭제해 주세요.")
            db.execute("DELETE FROM models WHERE id=?", (model_id,))

    def inspection(self, model_id, status, payload):
        with self.db() as db:
            db.execute("INSERT INTO inspections(created,model,status,payload) VALUES (?,?,?,?)",
                       (now(), model_id, status, json.dumps(payload, ensure_ascii=False)))

    def update_evidence(self, model_id, kind, evidence):
        if kind not in {"validation", "test", "export"}:
            raise ValueError(kind)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if kind != "test" and db.execute("SELECT 1 FROM marking_freezes WHERE model=?", (model_id,)).fetchone():
                raise StudioError("독립 시험이 시작된 마킹 모델의 검증 기준과 ONNX는 고정됩니다.")
            if db.execute(f"UPDATE models SET {kind}=?,approved=0 WHERE id=? AND approved=0",
                          (json.dumps(evidence, ensure_ascii=False), model_id)).rowcount != 1:
                raise StudioError("승인 모델의 증거는 고정됩니다. 새 모델 버전으로 검증해 주세요.")
