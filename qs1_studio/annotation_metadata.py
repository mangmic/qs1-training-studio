"""Derive metadata from verified annotation content and retain conflicts for review."""
import json

from .store import now


def source(row, domain):
    if domain == "label":
        return row["category_source"] or ("manual" if row["category"] == "good" and row["label"] == "" else "")
    return row["mark_source"] or ("manual" if row["mark_status"] == "absent" else "")


def update_metadata(db, row, domain, label, geometry, *, confirm=False):
    conflicts = json.loads(row["metadata_conflicts"])
    current = source(row, domain)
    field, provenance = ("category", "category_source") if domain == "label" else ("mark_status", "mark_source")
    desired = ("bad" if label and (not geometry or any(item["category"] == "defect" for item in geometry)) else "unknown"
               ) if domain == "label" else ("present" if label else "unknown")
    names = list(dict.fromkeys(item["name"] for item in geometry if item["category"] == "defect"))
    if desired != "unknown" and current == "manual" and row[field] not in (desired, "unknown") and not confirm:
        conflicts[domain] = {"field": field, "value": desired}
    else:
        conflicts.pop(domain, None)
        if desired != "unknown" and (current != "manual" or row[field] != desired) or desired == "unknown" and current == "annotation":
            if row[field] != desired:
                db.execute("INSERT INTO metadata_history(image,field,previous,current,source,created) VALUES(?,?,?,?,?,?)",
                           (row["id"], field, row[field], desired, "confirmed" if confirm else "annotation", now()))
            db.execute(f"UPDATE images SET {field}=?, {provenance}=? WHERE id=?",
                       (desired, "annotation" if desired != "unknown" else "", row["id"]))
        if domain == "label" and names:
            db.execute("UPDATE images SET defect_category=? WHERE id=?", (", ".join(names), row["id"]))
        elif domain == "label" and current == "annotation" and desired == "unknown":
            db.execute("UPDATE images SET defect_category='' WHERE id=?", (row["id"],))
    db.execute("UPDATE images SET metadata_conflicts=? WHERE id=?",
               (json.dumps(conflicts, ensure_ascii=False), row["id"]))
    return conflicts.get(domain)


def synchronize(catalog, rows, *, confirm=False):
    from .datasets import parse_yolo
    from .core import StudioError
    from .marking import case_keys, configured_mark_policy, mark_box_in_roi

    records = catalog.class_records()
    active_marks = {}
    from .view_recipes import assignments

    for binding in assignments(catalog, {row["id"] for row in rows}):
        active_marks.setdefault(binding["image"], []).append(binding)
    updated, conflicts = set(), []
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        for row in rows:
            for domain, geometry_field, error_field in (("label", "geometry", "label_error"),
                                                        ("mark_label", "mark_geometry", "mark_error")):
                row = db.execute("SELECT * FROM images WHERE id=? AND deleted=0", (row["id"],)).fetchone()
                if not row or (row[error_field] and domain not in json.loads(row["metadata_conflicts"])):
                    continue
                try:
                    boxes = parse_yolo(row[domain] or "", len(records) if domain == "label" else 1)
                    if domain == "mark_label":
                        applicable = active_marks.get(row["id"], [])
                        if applicable and not any(binding["marking"] for binding in applicable):
                            continue
                        policy = configured_mark_policy(catalog, row["product"])
                        if boxes and policy and policy.enabled and "wrong_position" not in case_keys(dict(row)) and not all(
                                mark_box_in_roi(box, dict(row), policy.roi) for box in boxes):
                            continue
                except StudioError:
                    continue
                geometry = json.loads(row[geometry_field])
                if not geometry and domain == "label":
                    geometry = [records[box[0]] for box in boxes]
                if update_metadata(db, row, domain, row[domain], geometry, confirm=confirm):
                    conflicts.append(f"{row['name']} · {'외관 품질' if domain == 'label' else '레이저 마킹'}")
                elif domain in json.loads(row["metadata_conflicts"]) and confirm:
                    db.execute(f"UPDATE images SET {error_field}='' WHERE id=?", (row["id"],))
                saved = db.execute("SELECT category,mark_status,category_source,mark_source,defect_category,metadata_conflicts "
                                   "FROM images WHERE id=?", (row["id"],)).fetchone()
                if any(row[field] != saved[field] for field in saved.keys()):
                    updated.add(row["id"])
    return {"updated": len(updated), "conflicts": conflicts}
