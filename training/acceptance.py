"""Verify complete, model-bound evidence. A successful assessment never changes the library."""

import hashlib
import json
import math
from pathlib import Path

from training.data.library import official_index

from . import MODELS, PROVINCES, file_sha256
from .artifacts import read, verify, write_json
from .bundle import POSE, recognition_path
from .data.paths import task_keys, task_name
from .data.versions import identity
from .evaluation import SOURCES as SOURCES
from .evaluation import protocol as evaluation_protocol
from .evaluation import required as required_count
from .evaluation import review as audit_review
from .evaluation.release import MINIMUM, observations, runtime
from .recognition import CHECKPOINT_FILES, INPUTS, ONNX_FILES

DEVICES = ("android", "ios", "macos")


def targets(meta, target):
    target = target or task_name(meta["args"]["target"])
    if target not in ("detector", "recognition", "both"):
        raise ValueError("Unknown release target")
    roles = ["detector", "recognition"] if target == "both" else [target]
    if not set(roles) <= task_keys(meta.get("checkpoints", {})).keys():
        raise ValueError(f"Missing {target} export")
    return roles


def reference_for(net):
    name = "cnn_ctc_ref" if net in ("cnn_ctc", "svtr") else "clearlpr_ref"
    return recognition_path(MODELS, name)


def count(n, maximum=None):
    if type(n) is not int or n < 0 or (maximum is not None and n > maximum):
        raise ValueError(f"Invalid evaluation count: {n}")
    return n


def result(n, correct):
    if not count(n):
        raise ValueError("Empty evaluation")
    required = required_count(n)
    return dict(
        plates=n,
        exact=count(correct, n),
        accuracy=correct / n,
        required=required,
        missing=max(0, required - correct),
    )


def public_result(key, row, protocol, net, digest, score_set):
    audit = audit_review(key, protocol)
    expected = dict(
        task="annotated_crop_ocr",
        evaluation=evaluation_protocol(audit),
        source=key,
        split=protocol["origin_split"],
        index_sha256=protocol["index_sha256"],
        recognizer=net,
        recognition_sha256=digest,
        geometry="original_crop" if key == "cblprd" else "corners",
        runtime="onnx-cpu",
    )
    if any(row.get(k) != v for k, v in expected.items()) or row.get("limited") is not False:
        raise ValueError(f"{key}: wrong model, split, geometry or partial evaluation")
    groups, total = row["subsets"], row["total"]
    if (
        total["plates"] != protocol["plates"]
        or total["images"] != protocol["images"]
        or {k: v["images"] for k, v in groups.items()} != protocol["groups"]
        or any(sum(count(g[field]) for g in groups.values()) != total[field] for field in ("plates", "exact"))
    ):
        raise ValueError(f"{key}: incomplete public benchmark")
    count(total["exact"], count(total["evaluated"], total["plates"]))
    if total.get("unresolved", 0) != len(audit) or total.get("unresolved_exact", 0):
        raise ValueError(f"{key}: unexpected unresolved annotations")
    official = result(total["plates"], total["exact"])
    reviewed = result(total["plates"] - len(audit), total["exact"])
    scores = dict(reviewed if score_set == "reviewed" else official)
    scores.update(official=official, reviewed=reviewed, excluded=len(audit), evaluation=row["evaluation"])
    provinces = row["provinces"]
    if not provinces or not set(provinces) <= set(PROVINCES):
        raise ValueError(f"{key}: missing province breakdown")
    for p in provinces.values():
        count(p["prefix_correct"], count(p["plates"]))
        count(p["exact"], p["prefix_correct"])
    if sum(p["plates"] for p in provinces.values()) > total["plates"]:
        raise ValueError(f"{key}: inconsistent province counts")
    scores["prefix"] = {
        p: dict(correct=v["prefix_correct"], plates=v["plates"], accuracy=v["prefix_correct"] / v["plates"])
        for p, v in provinces.items()
        if v["plates"]
    }
    if not scores["prefix"]:
        raise ValueError(f"{key}: empty province breakdown")
    return scores


def recognition_checks(report, run, meta, test, split, root, load):
    args = meta["args"]
    net = args["recognizer"]
    if net not in INPUTS or args.get("color_only"):
        raise ValueError("Expected a trained mobile recognizer")
    verify(run / "recognition" / CHECKPOINT_FILES[net], task_keys(meta["checkpoints"])["recognition"])
    name, path = recognition_path(run / "models", net)
    digest = meta["artifacts"][ONNX_FILES[net]]
    verify(path, digest)
    verify(run / "models/interface.json", meta["artifacts"]["interface.json"])
    if (
        test.get("recognizer") != name
        or not meta.get("rectification")
        or test.get("rectification") != meta["rectification"]
    ):
        raise ValueError("Internal OCR model or rectification mismatch")
    validation = load("recognition/validation.json")
    if validation.get("stage") == "ocr":
        if not args.get("color"):
            raise ValueError("OCR-only experiment: complete the colour stage before release")
        color = load("recognition/color.json")
        if (
            color.get("ocr_unchanged") is not True
            or color.get("recognizer") != net
            or len(color["epochs"]) != args["color_epochs"] + 1
            or not 0 <= color["selected"] <= args["color_epochs"]
        ):
            raise ValueError("Incomplete colour stage or changed OCR checkpoint")
    epochs = len(validation["epochs"])
    if epochs != args["recognition_epochs"] or not count(validation["selected"], epochs):
        raise ValueError("Training or validation selection is incomplete")
    report.update(recognizer=net, selected=validation["selected"], recognition_sha256=digest)
    c = test["counts"]
    n = count(c.get("rectified", 0)) + count(c.get("crops", 0))
    if n != split["plates"]:
        raise ValueError("Internal test denominator differs from the training manifest")
    correct = count(c.get("recognition_exact", 0), c.get("rectified", 0)) + count(
        c.get("crop_exact", 0), c.get("crops", 0)
    )
    scores = {"internal": result(n, correct)}
    labels = count(c.get("color_labels", 0), n)
    report["color"] = dict(correct=count(c.get("color_correct", 0), labels), labels=labels)
    release = read(root / "metadata/release.json")["benchmarks"]
    for key in SOURCES:
        protocol = read(root / f"benchmarks/{key}.json")
        if protocol != release[key] or protocol["source"] != key:
            raise ValueError(f"{key}: dataset release changed")
        verify(official_index(root, key), protocol["index_sha256"])
        if "audit" in args.get("formal", {}):
            original = args["formal"]["audit"][key]
            if original["index_sha256"] != protocol["index_sha256"] or original[
                "evaluation"
            ] != evaluation_protocol(audit_review(key, protocol)):
                raise ValueError(f"{key}: protocol changed since formal preflight")
        scores[key] = public_result(
            key, load(f"benchmarks/v2/{key}.province.json"), protocol, net, digest, report["score_set"]
        )
    report["scores"] = scores
    failed = report["failures"]
    failed.extend(f"{key}: short by {s['missing']} plates" for key, s in scores.items() if s["missing"])
    reference = "benchmarks/v2/reference.json"
    if not (run / reference).is_file():
        failed.append("Missing internal reference. Run accept --measure.")
        return
    base = load(reference)
    original, weights = reference_for(net)
    if (
        base.get("evaluation") != evaluation_protocol({})
        or base["test"] != split
        or base["recognizer"] != original
        or base["sha256"] != file_sha256(weights)
        or base["counts"]["plates"] != n
        or base["mode"] != meta["rectification"]["mode"]
    ):
        raise ValueError("Wrong internal reference model or split")
    report.update(reference=original, groups={})
    for group, field in (("repeat", "repeat_exact"), ("length_7", "exact_7"), ("length_8", "exact_8")):
        size = count(base["counts"].get(group, 0), n)
        if count(c.get(group, 0), n) != size:
            raise ValueError(f"Inconsistent internal subgroup: {group}")
        if not size:
            continue
        actual = count(c[field], size)
        before = count(base["counts"][field], size)
        report["groups"][group] = dict(plates=size, exact=actual, original=before)
        if actual < before:
            failed.append(f"{group}: {before - actual} fewer correct than {original}")


def assess(run, roles, root, *, score_set="official"):
    """Recompute the decision from the current files, including when publishing."""
    if score_set not in ("official", "reviewed"):
        raise ValueError("Unknown evaluation denominator")
    evidence = {}

    def load(name):
        raw = (run / name).read_bytes()
        evidence[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    meta = load("run.json")
    args = meta["args"]
    if args["run"] != run.name or args["action"] != "train" or not meta.get("data"):
        raise ValueError("Expected a trained candidate with pinned data")
    if "formal" in args:
        verify(run / "formal.toml", args["formal"]["sha256"])
        if args["formal"].get("score_set", "official") != score_set:
            raise ValueError("Score set differs from the formal run")
    if "custom_version" in meta:
        version = load("dataset/version.json")
        if version["sha256"] != meta["custom_version"] or identity(run / "dataset/custom") != version:
            raise ValueError("Custom data version changed")
    test = load("test.json")
    data = task_keys(meta["data"])
    splits = {k: v["test"] for k, v in data.items()} if "train" not in data else {"shared": data["test"]}
    if (
        test.get("artifacts") != meta["artifacts"]
        or test["test"] != (splits if "shared" not in splits else splits["shared"])
        or test.get("limited", False) is not False
    ):
        raise ValueError("Different export, partial evaluation or changed internal split")
    report = dict(
        version=2,
        run=run.name,
        score_set=score_set,
        runtime=runtime(run, roles),
        minimum=MINIMUM,
        targets=roles,
        root=str(root),
        evidence=evidence,
        failures=[],
    )
    if "detector" in roles:
        verify(run / "models" / POSE, meta["artifacts"][POSE])
        verify(run / "detector/best.pt", task_keys(meta["checkpoints"])["detector"])
        c = test["counts"]
        n = count(c["plates"])
        if n != splits.get("detector", splits.get("shared"))["plates"] or not n:
            raise ValueError("Incomplete detector test")
        matches = count(c.get("matched", 0), min(n, count(c.get("predictions", 0))))
        if not matches:
            report["failures"].append("No correct detections")
        report["detection"] = dict(
            plates=n,
            matched=matches,
            predictions=c.get("predictions", 0),
            recall=matches / n,
            precision=matches / c["predictions"] if c.get("predictions") else None,
        )
        if "recognition" in roles:
            report["cascade"] = dict(exact=count(c.get("cascade_exact", 0), matches), plates=n)
    if "recognition" in roles:
        recognition_checks(
            report, run, meta, test, splits.get("recognition", splits.get("shared")), root, load
        )
    report["status"] = "failed" if report["failures"] else "awaiting_review"
    return report


def review_template(report):
    identity = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    device = dict(p95_ms=None, peak_mb=None, thermal_ok=False, parity_ok=False)
    review = dict(candidate=identity, reviewer="", devices={key: device.copy() for key in DEVICES})
    if "recognition" in report["targets"]:
        review["blind"] = dict(dataset="", independent=False)
    review["end_to_end"] = dict(dataset="", independent=False)
    return review


def reviewed(report, review, run):
    if (
        review.get("candidate") != review_template(report)["candidate"]
        or not isinstance(review.get("reviewer"), str)
        or not review["reviewer"].strip()
    ):
        raise ValueError("Review does not identify this candidate and reviewer")
    for key in DEVICES:
        device = review["devices"][key]
        for name in ("p95_ms", "peak_mb"):
            value = device[name]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Missing device measurement: {key}/{name}")
        if device["thermal_ok"] is not True or device["parity_ok"] is not True:
            raise ValueError(f"Device review incomplete: {key}")
    results = {}
    for key in ("blind", "end_to_end") if "recognition" in report["targets"] else ("end_to_end",):
        item = review[key]
        if (
            not isinstance(item.get("dataset"), str)
            or not item["dataset"].strip()
            or item.get("independent") is not True
        ):
            raise ValueError(f"Independent dataset required for {key}")
        data = observations(run, key)
        if any(k in item and item[k] != v for k, v in data.items()):
            raise ValueError(f"Inconsistent {key} evidence")
        if key == "blind" and result(data["plates"], data["exact"])["missing"]:
            raise ValueError("Blind OCR below 99.5%")
        results[key] = data
    report["observations"] = results
    report.update(status="ready", review=review)


def accept(run, roles, root, *, score_set="official"):
    path = run / "acceptance.json"
    try:
        report = assess(run, roles, root, score_set=score_set)
        if report["status"] == "awaiting_review":
            write_json(run / "review.template.json", review_template(report))
            if (run / "review.json").is_file():
                reviewed(report, read(run / "review.json"), run)
    except (KeyError, TypeError, ValueError, FileNotFoundError) as error:
        # An incomplete re-check must not leave a previous "ready" decision visible.
        write_json(path, dict(status="failed", run=run.name, targets=roles, failures=[str(error)]))
        raise ValueError(f"Invalid acceptance evidence: {error}") from error
    write_json(path, report)
    print("Release score set", score_set)
    for key, s in report.get("scores", {}).items():
        print(key, f"{s['exact']}/{s['plates']} ({s['accuracy']:.4%})", f"missing={s['missing']}")
    print(path, report["status"], *report["failures"], sep="\n")
    if report["status"] == "ready":
        print("Review before publishing. Confirmation SHA-256:", file_sha256(path))
    elif report["status"] == "awaiting_review":
        print("Complete review.json from review.template.json, then repeat accept.")
    return report


def approval(run, roles, confirm):
    path = run / "acceptance.json"
    if not confirm or not path.is_file():
        raise ValueError("Run accept and confirm the reviewed acceptance.json SHA-256 first")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != confirm:
        raise ValueError("Confirmation differs from acceptance.json")
    saved = json.loads(raw)
    if saved.get("status") != "ready" or saved.get("targets") != roles:
        raise ValueError("Acceptance is incomplete or covers a different target")
    report = assess(run, roles, Path(saved["root"]), score_set=saved["score_set"])
    if report["failures"]:
        raise ValueError("Candidate no longer passes acceptance")
    reviewed(report, read(run / "review.json"), run)
    if report != saved:
        raise ValueError("Acceptance is stale. Repeat accept and review the new report.")
    return report
