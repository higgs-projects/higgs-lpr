"""Read independent scene reports separately from formal release checks."""

import re

from training.evaluation import SOURCES

from . import SOURCE_NAMES, modified, read


def _counts(item):
    if isinstance(item, dict):
        n, exact = item.get("plates"), item.get("exact")
        if type(n) is int and type(exact) is int and 0 <= exact <= n and n > 0:
            return dict(plates=n, exact=exact)


def scene_scores(folder, meta, selected):
    """Match one complete independent evaluation to the selected checkpoint, never by run name."""
    digest = (meta.get("checkpoints") or {}).get("recognition")
    model = meta["args"]["recognizer"]
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        return [], 0
    if type(selected) is not int or selected <= 0 or model not in ("svtr", "clearlpr", "cnn_ctc"):
        return [], 0
    tag = model + "_plate"
    markers = folder.parent.glob("scene-ocr-*/plate.done")
    for marker in sorted(markers, key=modified, reverse=True):
        if marker.parent.is_symlink() or marker.is_symlink() or not marker.is_file():
            continue
        rows = []
        for key in (*SOURCE_NAMES, "weather", "custom", "base"):
            path = marker.parent / f"{key}.{tag}.json"
            if path.is_symlink() or not path.is_file():
                break
            data = read(path)
            total = _counts(data.get("total"))
            protocol = data.get("evaluation")
            if (
                not total
                or data.get("checkpoint_sha256") != digest
                or data.get("selected_epoch") != selected
                or data.get("recognizer") != tag
                or data.get("partition") != key
                or data.get("source") != ("ccpd2019" if key in ("base", "weather") else key)
                or data.get("limited")
                or not isinstance(protocol, dict)
                or protocol.get("version") != "ocr/v2"
                or protocol.get("layout") != "annotated"
            ):
                break
            row = dict(source=key, diagnostic=key in ("custom", "base"), **total)
            subsets = data.get("subsets")
            if isinstance(subsets, dict) and len(subsets) > 1:
                row["subsets"] = {k: count for k, v in subsets.items() if (count := _counts(v))}
            rows.append(row)
        else:
            return rows, modified(marker)
    return [], 0


def evaluation(folder, meta, tested):
    if not meta["args"].get("formal"):
        return None
    directory = folder / "benchmarks/v2"
    order = ["internal", *SOURCES]
    done = {t["source"] for t in tested}
    ref = read(directory / "reference.json").get("counts", {})
    acceptance = read(folder / "acceptance.json").get("status")
    stage = next((s for s in order if s not in done), "reference" if not ref else "acceptance")
    if acceptance in ("ready", "awaiting_review", "failed") and stage == "acceptance":
        stage = "done"
    else:
        acceptance = None
    data = meta.get("data") or {}
    n = data.get("recognition", data).get("test", {}).get("plates")
    budget = n if stage in ("internal", "reference") else None
    result = dict(order=order, stage=stage, budget=budget, acceptance=acceptance)
    if ref:
        result["reference"] = dict(
            plates=ref["plates"], exact=ref.get("repeat_exact", 0) + ref.get("no_repeat_exact", 0)
        )
    live = read(folder / "evaluation-progress.json")
    if live.get("source") == stage:
        seen, exact, total = (live.get(k) for k in ("seen", "exact", "budget"))
        if all(type(k) is int for k in (seen, exact, total)) and 0 <= exact <= seen <= total and total:
            result.update(seen=seen, exact=exact, budget=total)
    return result
