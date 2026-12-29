"""Schedule source-by-source evaluation and validate baseline identities."""

from training import MODELS, OUTPUT, file_sha256
from training.artifacts import read, write_json
from training.inference import RecognitionModel

from . import ARMS, SOURCES
from .scoring import protocol, score


def run_dir(root, net, arm):
    return root.with_name(f"{root.name}-{net.replace('_', '-')}-{arm.lower()}")


def file_for(run, source, reference=False):
    if source == "internal":
        return run / "test.json"
    return (run if reference else run / "benchmarks") / f"{source}.province.json"


def destination(root, net, arm, source):
    if arm in ARMS:
        return file_for(run_dir(root, net, arm), source)
    return root / "baselines" / net / arm / f"{source}.json"


def references(cfg):
    ref = OUTPUT / cfg["training"]["reference"]
    models = cfg["models"]
    return {
        "cnn_ctc": {
            "A": (ref / "cnn_ctc_ref", "cnn_ctc_ref"),
            "mixed-01": (OUTPUT / models["cnn_ctc"]["previous_run"], "cnn_ctc"),
        },
        "spatial_attention": {
            "A": (ref / "clearlpr", "clearlpr"),
            "mixed-01": (OUTPUT / models["spatial_attention"]["previous_run"], "spatial_attention"),
        },
        "svtr": {"A": (OUTPUT / models["svtr"]["previous_run"], "svtr")},
    }


def recognizer(run, key):
    folder = MODELS if key in ("cnn_ctc_ref", "clearlpr") else run / "models"
    return RecognitionModel(folder, recognizer=key, threads=1)


def historical(args, cfg, metas):
    """Require matching test identities across models, allowing their different resolutions."""
    result = {}
    common = {}
    for net, refs in references(cfg).items():
        result[net] = {}
        for name, (run, key) in refs.items():
            digest = file_sha256(recognizer(run, key).path)
            result[net][name] = {}
            for source in SOURCES:
                spec = protocol(args, source, metas[net])
                row = read(file_for(run, source, key in ("cnn_ctc_ref", "clearlpr")))
                if (
                    row.get("limited")
                    or row["recognizer"] != key
                    or any(row[k] != v for k, v in spec.items())
                ):
                    raise ValueError(f"Changed test protocol: {net}/{name}/{source}")
                if "total" in row:
                    actual = row["recognition_sha256"]
                    n, correct = row["total"]["plates"], row["total"]["exact"]
                else:
                    actual = row["artifacts"][f"recog_{key}.onnx"]
                    n, correct = row["counts"]["rectified"], row["counts"]["recognition_exact"]
                expected = (
                    spec["test"]["recognition"]
                    if source == "internal"
                    else read(args.library_root / "benchmarks" / f"{source}.json")
                )["plates"]
                if actual != digest or n != expected or common.setdefault(source, n) != n:
                    raise ValueError(f"Stale baseline: {net}/{name}/{source}")
                result[net][name][source] = dict(spec=spec, sha256=digest, plates=n, exact=correct)
    return result


def checked(row, base, digest, *, historical_run):
    # Older controls passed crops without layout. Compare their raw counts only.
    correct = row["total"].get("raw_crop", row["total"])["exact"]
    if (
        row["limited"]
        or row["recognition_sha256"] != digest
        or row["total"]["plates"] != base["plates"]
        or any(row.get(k) != v for k, v in base["spec"].items())
        or historical_run
        and (correct != base["exact"] or digest != base["sha256"])
    ):
        raise ValueError("Unmatched evaluation protocol, model or historical counts")


def evaluate(root, args, net, entries, history, status):
    from .report import render

    models = {name: recognizer(*pair) for name, pair in entries.items()}
    digests = {name: file_sha256(m.path) for name, m in models.items()}
    for source in SOURCES:
        status(root, "evaluating", network=net, arms=list(entries), source=source)
        files = {name: destination(root, net, name, source) for name in entries}
        missing = {name: m for name, m in models.items() if not files[name].exists()}
        spec = history["A"][source]["spec"]
        fresh = score(args, net, source, spec, missing) if missing else {}
        for name, path in files.items():
            row = fresh[name] if name in missing else read(path)
            checked(
                row, history.get(name, history["A"])[source], digests[name], historical_run=name not in ARMS
            )
            if name in missing:
                if source == "internal" and name in ARMS:
                    row["artifacts"] = read(entries[name][0] / "run.json")["artifacts"]
                path.parent.mkdir(exist_ok=True, parents=True)
                write_json(path, row)
        render(root)
