"""Materialize source JPEGs by digest from task manifests or complete source indexes. Safe to resume."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from shutil import disk_usage
from tempfile import NamedTemporaryFile

from training import file_sha256

from .library import ARCHIVES
from .library.storage import ArchiveImage, archive
from .manifest import record, records, write_line
from .paths import SPLITS, settings


def materialize(image):
    path = image.local_path()
    if path.resolve() != path:
        raise ValueError(f"Indirect image destination: {path}")
    if path.exists():
        if file_sha256(path) != image.digest:
            raise ValueError(f"Incorrect local image: {path}")
        return 0
    with image.open() as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != image.digest:
        raise ValueError(f"Scene does not match manifest: {image.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(raw)
        temp.flush()
        path.hardlink_to(temp.name)
    return len(raw)


def crop_manifests(root, index, destination):
    """Preserve train.txt and val.txt order so an unpacked library gives the same seeded draws."""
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


def unpack_index(root, key, reserve_gib):
    """Use only verified indexes. Include public holdouts and unassigned scenes."""
    index = root / "datasets" / key / "index.jsonl"
    info = json.loads((root / "metadata/release.json").read_bytes())["datasets"][key]
    if file_sha256(index) != info["index_sha256"]:
        raise ValueError(f"Changed index for {key}")
    seen = set()
    unreadable = count = written = 0

    def unique(stream):
        nonlocal count, unreadable
        for row in map(json.loads, stream):
            count += 1
            if row["source"] != key:
                raise ValueError("Source mismatch")
            unreadable += not row["width"]
            identity = (row["origin_split"] if key == "cblprd" else "", row["sha256"])
            if identity not in seen:
                seen.add(identity)
                yield ArchiveImage.from_index(root, row)

    with index.open() as stream, ThreadPoolExecutor(4) as pool:
        for batch in batched(unique(stream), 128):
            if disk_usage(root).free < reserve_gib * 1024**3:
                raise OSError("Low disk space. Free space and repeat to resume.")
            written += sum(size > 0 for size in pool.map(materialize, batch))
            if len(seen) % 25600 == 0:
                print(key, len(seen), "checked", flush=True)
    if count != info["images"]:
        raise ValueError("Unexpected index size")
    if key == "cblprd":
        crop_manifests(root, index, index.parent / "crops")
    print(key, dict(records=count, unique=len(seen), new=written, bad_headers=unreadable), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=ARCHIVES, action="append")
    parser.add_argument(
        "--all-sources",
        "--all-scenes",
        dest="all_sources",
        action="store_true",
        help="include complete indexed archives",
    )
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--reserve-gib", type=int, default=20)
    args = parser.parse_args()
    if args.reserve_gib < 0:
        parser.error("Expected a nonnegative disk reserve")
    if args.all_sources:
        if args.split:
            parser.error("--all-sources uses source indexes, not task splits")
        for key in args.source or ARCHIVES:
            unpack_index(settings().root, key, args.reserve_gib)
        return
    if "cblprd" in (args.source or []):
        parser.error("Use --all-sources --source cblprd for indexed crops")
    root = settings().tasks["detector"]
    sources = args.source or ["ccpd2019", "ccpd2020"]
    for split in args.split or ("train", "val"):
        count = written = size = 0
        for image, row in records(root, split):
            if row["source"] not in sources:
                continue
            if not isinstance(image, ArchiveImage):
                raise ValueError("Expected an archive-backed scene manifest")
            if count % 256 == 0 and disk_usage(root).free < args.reserve_gib * 1024**3:
                raise OSError("Low disk space. Free space and repeat to resume.")
            n = materialize(image)
            size += n
            written += int(n > 0)
            count += 1
            if count % 5000 == 0:
                print(split, count, "checked", flush=True)
        print(split, count, "checked", written, "new images", size, "new bytes", flush=True)


if __name__ == "__main__":
    main()
