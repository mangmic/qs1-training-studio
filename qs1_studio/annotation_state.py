"""Per-image annotation generations and validation source receipts."""
import json


def epoch_key(image_id):
    return f"annotation_epoch:{image_id}"


def current_epoch(db, image_id):
    row = db.execute("SELECT value FROM settings WHERE key=?", (epoch_key(image_id),)).fetchone()
    return int(row[0]) if row else 0


def epochs(catalog):
    with catalog.db() as db:
        return {int(row["key"].split(":")[1]): int(row["value"])
                for row in db.execute("SELECT key,value FROM settings WHERE key GLOB 'annotation_epoch:*'")}


def source_key(image_id, column):
    return f"annotation_source:{image_id}:{column}"


def record_source(db, row, column, reference):
    db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES (?,?)",
               (source_key(row["id"], column), json.dumps(reference, ensure_ascii=False)))


def reference(path, row, *, workspace_image=None, workspace_sha=None):
    return {"path": str(path.resolve()), "sha": row["sha"], "workspace_image": str(workspace_image) if workspace_image else None,
            "workspace_sha": workspace_sha, "epoch": row.get("annotation_epoch", 0)}
