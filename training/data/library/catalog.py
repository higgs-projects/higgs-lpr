"""Retain every upstream member, including ambiguous, unassigned and malformed examples."""

import json
import shutil
from collections import Counter
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from training import file_sha256

from .. import cblprd
from ..manifest import check_corners, check_plate, record, write_line
from . import ARCHIVES, ccpd
from .storage import archive

REVISION = "02aaea15137c4d2fe662e57d257c6822356e9304"
SPLIT_HASHES = {
    "train": "518fa66ff9f36d6670d6ce4d1140f63a1caf0d785cebb993ca47e215ba6ba7a7",
    "val": "e29e541321b5a60faf9818832a75f945b3d4dae8cf6863e060be6d5a43c0b0ef",
    "test": "f525d35f98d51c3a8783b048dd656f201bf9489729490114da043bb5d7714226",
}


def crop_manifests(root, index):
    """Preserve train.txt and val.txt order so an unpacked library gives the same seeded draws."""
    destination = index.parent
    missing = [split for split in ("train", "val") if not (destination / split / "labels.jsonl").exists()]
    if not missing:
        return
    with index.open(encoding="utf-8") as stream:
        images = {r["member"]: r for r in map(json.loads, stream) if r["origin_split"] in missing}
    original = archive(root / "originals", "cblprd")
    for split in missing:
        folder = destination / split
        folder.mkdir(parents=True, exist_ok=True)
        count = sum(r["origin_split"] == split for r in images.values())
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder) as temp:
            for line in original.read(split + ".txt").decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                name, number, kind = line.rsplit(None, 2)
                row = images.pop(name)
                if (row["origin_split"], row["plates"][0]["number"], row["subset"]) != (
                    split,
                    number.upper(),
                    kind,
                ):
                    raise ValueError("CBLPRD split or label mismatch")
                digest = row["sha256"]
                write_line(
                    temp,
                    record(
                        f"images/{digest[:2]}/{digest}.jpg",
                        digest,
                        row["width"],
                        row["height"],
                        row["plates"],
                        split=split,
                        source="cblprd",
                        kind="crop",
                    ),
                )
                count -= 1
            if count:
                raise ValueError("Incomplete CBLPRD split")
            temp.flush()
            (folder / "labels.jsonl").hardlink_to(temp.name)


def split_files(folder, target):
    target.mkdir(parents=True)
    lookup = {}
    for split, digest in SPLIT_HASHES.items():
        path = folder / (split + ".txt")
        if file_sha256(path) != digest:
            raise ValueError(f"CCPD {split} list differs from revision {REVISION}")
        shutil.copyfile(path, target / path.name)
        for name in path.read_text().splitlines():
            if name in lookup:
                raise ValueError("Ambiguous official CCPD path")
            lookup[name] = split
    return lookup


def road_labels(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("gb18030")
    plates = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) not in (9, 10):
            raise ValueError("Unexpected CRPD fields")
        q = list(map(int, fields[:8]))
        kind = int(fields[8])
        plates.append(
            dict(
                number=fields[9] if len(fields) == 10 else None,
                color={0: "蓝", 1: "黄", 2: "黄", 3: "白"}[kind],
                double_row=kind == 2,
                corners=[q[i : i + 2] for i in range(0, 8, 2)],
            )
        )
    return plates


def annotations(archive, key):
    if key == "cblprd":
        labels = {}
        for split in ("train", "val"):
            lines = archive.read(split + ".txt").decode("utf-8-sig").splitlines()
            for line in lines:
                if not line.strip():
                    continue
                name, label, kind = line.rsplit(None, 2)
                if name in labels:
                    raise ValueError("Repeated CBLPRD file")
                labels[name] = (split, label.upper(), kind)
        return labels
    if key == "crpd":
        return {
            name.replace("/labels/", "/images/")[:-4] + ".jpg": road_labels(archive.read(name))
            for name in archive.namelist()
            if name.endswith(".txt") and "/labels/" in name
        }
    return {}


def sample(key, name, labels, official):
    if key == "crpd":
        prefix, split, _, _ = name.split("/")
        return prefix.removeprefix("CRPD_"), split, labels.pop(name)
    if key == "cblprd":
        split, number, kind = labels.pop(name)
        return kind, split, [cblprd.annotation(number, kind)]
    if key == "ccpd2020":
        return "green", name.split("/")[2], [ccpd.annotation(name)]
    relative = name.removeprefix("CCPD2019/")
    subset = relative.split("/")[0].removeprefix("ccpd_")
    split = official.pop(relative, "unassigned")
    if subset == "np":
        return subset, split, []
    return subset, split, [ccpd.annotation(name)]


def normalize_corners(plate, w, h):
    """Some CRPD annotations start at TL and then go down instead of right."""
    q = plate["corners"]
    reverse = [q[0], q[3], q[2], q[1]]
    try:
        check_corners(q, w, h)
    except ValueError:
        try:
            check_corners(reverse, w, h)
        except ValueError:
            return
        plate["original_corners"] = q
        plate["corners"] = reverse


def issues(key, subset, plates, w, h):
    problems = set()
    if min(w, h) < 10:
        problems.add("unreadable_header")
    if not plates and subset != "np":
        problems.add("no_annotation")
    for plate in plates:
        try:
            check_plate(plate, w, h, crop=key == "cblprd")
        except ValueError as e:
            problems.add(str(e))
    return sorted(problems)


def catalog(cache, originals, dest, key, lists):
    index = cache / (key + ".jsonl")
    info = json.loads(index.with_suffix(".json").read_bytes())
    if info["archive"] != ARCHIVES[key] or file_sha256(index) != info["index_sha256"]:
        raise ValueError("Invalid member cache")
    official = split_files(lists, dest / "metadata/ccpd-split") if key == "ccpd2019" else {}
    folder = dest / "datasets" / key
    folder.mkdir(parents=True)
    counts, problems, plates_per_split = Counter(), Counter(), Counter()
    with ZipFile(originals / ARCHIVES[key]) as archive:
        labels = annotations(archive, key)
    path = folder / "index.jsonl"
    with index.open() as source, path.open("x", encoding="utf-8") as out:
        for name, digest, w, h in map(json.loads, source):
            subset, split, plates = sample(key, name, labels, official)
            if key == "crpd":
                for plate in plates:
                    normalize_corners(plate, w, h)
            errors = issues(key, subset, plates, w, h)
            counts[split + "/" + subset] += 1
            plates_per_split[split] += len(plates)
            problems.update(errors)
            item = dict(
                source=key,
                subset=subset,
                origin_split=split,
                member=name,
                sha256=digest,
                width=w,
                height=h,
                plates=plates,
            )
            if errors:
                item["issues"] = errors
            write_line(out, item)
    if labels:
        raise ValueError(f"Unmatched annotations in {key}")
    if key == "ccpd2019":
        if "test" in official.values():
            raise ValueError("Incomplete CCPD test split in archive")
        info.update(
            split_revision=REVISION,
            split_files=SPLIT_HASHES,
            unmatched_list_entries=Counter(official.values()),
        )
    info.pop("index_sha256")
    info.update(
        index_sha256=file_sha256(path),
        images=counts.total(),
        groups=counts,
        plates=plates_per_split,
        issues=problems,
    )
    (folder / "dataset.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(key, counts, problems, flush=True)
    return info
