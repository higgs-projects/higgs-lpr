"""Read-only upstream archives, per-source protocols and independent mixed training splits."""

import json

ARCHIVES = {
    "ccpd2019": "CCPD_2019.zip",
    "ccpd2020": "CCPD2020.zip",
    "crpd": "CRPD_all.zip",
    "cblprd": "CBLPRD-330k_v1.zip",
}


REAL_SOURCES = tuple(k for k in ARCHIVES if k != "cblprd")


def is_public_holdout(row):
    """Keep every upstream validation/test identity, even outside the mixed task manifests."""
    return row["origin_split"] in ("val", "test", "holdout") or row["subset"] in ("weather", "np")


def official_index(root, key):
    """Use the pinned upstream labels for public scores, even after local corrections."""
    if key not in ARCHIVES:
        raise ValueError(f"Unknown public source: {key}")
    folder = root / "datasets" / key
    original = folder / "official.jsonl"
    return original if original.exists() else folder / "index.jsonl"


def periods(folder):
    path = folder / "time_of_day.jsonl"
    result = {}
    if path.exists():
        with path.open() as rows:
            for row in map(json.loads, rows):
                key = row["sha256"]
                if key in result or row["time_of_day"] not in {"day", "night", "unknown"}:
                    raise ValueError(f"Invalid time of day: {path}")
                result[key] = row["time_of_day"]
    return result
