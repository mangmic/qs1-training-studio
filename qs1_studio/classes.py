"""Stable catalog class identities, labels and snapshot-specific YOLO indices."""
import re
import unicodedata

from .core import StudioError

MARK_CLASS = "laser_mark"
MARK_ALIASES = (MARK_CLASS, "레이저 마킹")
DOMAINS = ("defect", "target")


def key(name):
    return " ".join(unicodedata.normalize("NFC", name).split()).casefold() if isinstance(name, str) else ""


def is_mark(name):
    return key(name) in MARK_ALIASES


def legacy_record(index, name):
    return {"id": f"appearance-{index}", "name": name, "english": "", "aliases": [], "active": True,
            "category": "defect", "index": index}


def marking_record(index=0):
    return {"id": MARK_CLASS, "name": MARK_CLASS, "display": MARK_ALIASES[1], "english": MARK_CLASS,
            "aliases": [MARK_ALIASES[1]], "active": True, "category": "marking", "index": index}


def resolve(label, records):
    if is_mark(label):
        return marking_record(len(records))
    direct = next((entry for entry in records if entry["name"] == label), None)
    if direct:
        return direct
    normalized = key(label)
    matches = [entry for entry in records if normalized and normalized in
               {key(name) for name in (entry["name"], entry["english"], *entry["aliases"])}]
    return matches[0] if len(matches) == 1 else None


def validate_records(records):
    keys = set(MARK_ALIASES)
    for row in records:
        current = {key(name) for name in (row["name"], row["english"], *row["aliases"]) if key(name)}
        if (not key(row["name"]) or keys.intersection(current) or row["category"] not in DOMAINS
                or row["english"] and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", row["english"])):
            raise StudioError("클래스 이름이나 별칭이 중복되거나 영문 식별자 형식이 잘못되었습니다.")
        keys.update(current)
