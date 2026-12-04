"""Separate product views from capture identifiers in legacy and current metadata."""

from collections import defaultdict
import json
import re

VIEWS = ("정면", "후면", "상면", "하면", "측면", "기타")
SLOT_SUFFIX = re.compile(r"\s*/\s*슬롯\s*([12])\s*$")


def identity(value):
    return value.strip().casefold()


def physical_view(view):
    for value in (view.get("direction"), view.get("name"), view.get("id")):
        if value in VIEWS:
            return value
    if view.get("name") in {"좌측면", "우측면"} or view.get("id") in {"좌측면", "우측면"}:
        return "측면"
    return ""


def split_location(position, capture_id="", gripper_slot=None):
    raw = position.strip()
    suffix = SLOT_SUFFIX.search(raw)
    text = raw[:suffix.start()].strip() if suffix else raw
    view = text if text in VIEWS else "측면" if text in {"좌측면", "우측면"} else ""
    capture = capture_id.strip() or (text if not view and text != "미지정" else "")
    slot = gripper_slot if gripper_slot is not None else int(suffix[1]) if suffix else None
    return view, capture, slot


def image_location(row):
    return split_location(row.get("position", ""), row.get("capture_id", ""), row.get("gripper_slot"))


def capture_options(db, *, include_archived=False):
    """Extract matching evidence from recipe records without changing their format."""
    options = []
    archived = set() if include_archived else {row[0].removeprefix("roi_deleted:") for row in
                                              db.execute("SELECT key FROM settings WHERE key GLOB 'roi_deleted:*'")}
    for recipe, raw in db.execute("SELECT id,config FROM view_recipes ORDER BY rowid DESC"):
        if recipe in archived:
            continue
        try:
            config = json.loads(raw)
            views = {view["id"]: view for view in config["views"] if view["enabled"]}
            locations = []
            for entry in config["captures"]:
                view = views.get(entry["view"])
                if not view or entry["slot"] not in (1, 2):
                    continue
                if "regions" in entry:
                    if not entry["regions"]:
                        continue
                    location = next((item for item in (view, *view.get("positions", []))
                                     if item.get("position_id") == entry.get("position")), None)
                    if location is None:
                        continue
                else:
                    location = entry
                locations.append({"recipe": recipe, "product": config["product"], "view": physical_view(view),
                                  "capture": location["capture"], "slot": entry["slot"], "size": tuple(location["size"]),
                                  "name": config.get("name") or "이전 촬영 레시피", "version": config.get("version")})
            options.extend(locations)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return options


def migrate_capture_metadata(db, now):
    columns = {row["name"] for row in db.execute("PRAGMA table_info(images)")}
    if "position" not in columns:
        return
    options = defaultdict(list)
    by_assignment = {}
    for option in capture_options(db, include_archived=True):
        options[identity(option["product"]), identity(option["capture"])].append(option)
        by_assignment[option["recipe"], option["capture"], option["slot"]] = option
    assignments = defaultdict(list)
    for image, recipe, capture, slot in db.execute("SELECT image,recipe,capture,slot FROM view_assignments WHERE active=1"):
        option = by_assignment.get((recipe, capture, slot))
        if option:
            assignments[image].append(option)
    optional = [name if name in columns else f"NULL AS {name}" for name in ("product", "width", "height")]
    query = "SELECT id,position,capture_id,gripper_slot," + ",".join(optional) + " FROM images"
    for row in db.execute(query).fetchall():
        view, capture, slot = image_location(dict(row))
        product = identity(row["product"] or "")
        size = (row["width"], row["height"])
        assigned = [option for option in assignments[row["id"]]
                    if option["size"] == size and (not product or identity(option["product"]) == product)
                    and (not capture or identity(option["capture"]) == identity(capture))
                    and (not view or not option["view"] or option["view"] == view)
                    and (slot is None or option["slot"] == slot)]
        if not capture and len({identity(option["capture"]) for option in assigned}) == 1:
            capture = assigned[0]["capture"]
        candidates = assigned or [option for option in options[product, identity(capture)]
                                  if option["size"] == size and (not view or not option["view"] or option["view"] == view)
                                  and (slot is None or option["slot"] == slot)]
        directions = {option["view"] for option in candidates}
        slots = {option["slot"] for option in candidates}
        if not view and len(directions) == 1:
            view = directions.pop()
        if slot is None and len(slots) == 1:
            slot = slots.pop()
        if (view, capture, slot) != (row["position"], row["capture_id"], row["gripper_slot"]):
            db.execute("UPDATE images SET position=?,capture_id=?,gripper_slot=? WHERE id=?", (view, capture, slot, row["id"]))
            for field, value in zip(("position", "capture_id", "gripper_slot"), (view, capture, slot)):
                if value != row[field]:
                    db.execute("INSERT INTO metadata_history(image,field,previous,current,source,created) VALUES(?,?,?,?,?,?)",
                               (row["id"], field, str(row[field] or ""), str(value or ""), "capture-migration", now))
