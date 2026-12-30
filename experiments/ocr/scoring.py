"""Score annotated crops at the recognizer's native size, including failed inputs."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, islice

from training import COLORS, PROVINCES, file_sha256
from training.artifacts import read
from training.benchmark import load_image
from training.data.manifest import samples
from training.data.quality import quality_index, tagged_rows
from training.evaluate import metrics as internal_metrics
from training.evaluation import predict, review
from training.evaluation import protocol as evaluation_protocol
from training.evaluation.metrics import COLUMNS as COLUMNS
from training.evaluation.metrics import PrefixMetrics
from training.evaluation.quality import QualityMetrics
from training.evaluation.scoring import metrics, record, targets
from training.inference import rectify
from training.recognition import INPUTS


def protocol(args, source, previous):
    """Check the exact input split, geometry and denominator used by the control."""
    if source == "internal":
        return dict(
            test={"recognition": previous["data"]["recognition"]["test"]},
            rectification=previous["rectification"],
        )
    library = args.library_root
    spec = read(library / "benchmarks" / f"{source}.json")
    index = library / "datasets" / source / "index.jsonl"
    if (
        spec != read(library / "metadata/release.json")["benchmarks"][source]
        or file_sha256(index) != spec["index_sha256"]
    ):
        raise ValueError("Changed benchmark index or split")
    return dict(
        source=source,
        split=spec["origin_split"],
        index_sha256=spec["index_sha256"],
        geometry="original_crop" if source == "cblprd" else "corners",
        ptn_sha256=None,
    )


def examples(args, source, spec, size, limit, audit, quality):
    if source == "internal":
        rows = samples(
            args.tasks["recognition"], "test", scenes=args.scenes, rectification=args.rectification
        )
        for item in islice(rows, limit):
            yield (
                "test",
                Counter(plates=1, evaluated=0, exact=0),
                [item.number],
                [(item.number, item.read(size), item.color, item.double_row, False, 0)],
                (),
            )
        return
    index = args.library_root / "datasets" / source / "index.jsonl"
    for row, tags in islice(tagged_rows(index, spec["split"], quality), limit):
        image = load_image(args.library_root, source, row)
        counts, valid = targets(row, image, details=True, audit=audit)
        crops = [
            (n, image if pts is None else rectify(image, pts, size), -1, double, omit, j)
            for n, pts, double, omit, j in valid
        ]
        yield row["subset"], counts, [p["number"] for p in row["plates"]], crops, tags


def score(args, net, source, spec, models, *, limit=None):
    size = INPUTS[net].size
    if not models or any(m.size != size for m in models.values()):
        raise ValueError("Mixed input sizes")
    groups = {name: defaultdict(Counter) for name in models}
    meters = {name: PrefixMetrics() for name in models}

    audit = review(source, spec)
    quality = quality_index(args.library_root, source, spec) if source != "internal" else None
    breakdowns = {name: QualityMetrics(quality) for name in models}

    def infer(row):
        subset, base, numbers, crops, tags = row
        return (
            subset,
            base,
            numbers,
            tags,
            {
                name: [(n, predict(m, im, double), label, omit, j) for n, im, label, double, omit, j in crops]
                for name, m in models.items()
            },
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        for batch in batched(examples(args, source, spec, size, limit, audit, quality), 32):
            for subset, base, numbers, tags, outputs in pool.map(infer, batch):
                for name, guesses in outputs.items():
                    meter = meters[name]
                    meter.plates.update(n[0] for n in numbers if n and n[0] in PROVINCES)
                    counts = groups[name][subset]
                    counts.update(base)
                    hits = set()
                    for number, ((guess, color, _), raw), label, omit, j in guesses:
                        if record(counts, number, guess, models[name].alphabet, meter, raw=raw, omit=omit):
                            hits.add(j)
                        if color is not None and label >= 0:
                            counts["color_labels"] += 1
                            counts["color_correct"] += int(color == COLORS[label])
                    breakdowns[name].add(tags, hits)
    results = {}
    for name, model in models.items():
        total = Counter()
        for group in groups[name].values():
            total.update(group)
        row = dict(
            **spec,
            task="annotated_crop_ocr",
            evaluation=evaluation_protocol(audit),
            recognizer=model.recognizer,
            recognition_sha256=file_sha256(model.path),
            runtime="onnx-cpu",
            limited=limit is not None,
            total=metrics(total),
            **breakdowns[name].report(total),
            **meters[name].report(),
        )
        if source == "internal":
            expected = spec["test"]["recognition"]["plates"]
            counts = dict(total, rectified=total["plates"], recognition_exact=total["exact"])
            row.update(counts=counts, metrics=internal_metrics(Counter(counts), None, True))
        else:
            dataset = read(args.library_root / "benchmarks" / f"{source}.json")
            expected = dataset["plates"]
            if limit is None and {k: c["images"] for k, c in groups[name].items()} != dataset["groups"]:
                raise ValueError(f"Incomplete {source} subsets")
            row["subsets"] = {k: metrics(c) for k, c in groups[name].items()}
        if not total["plates"] or (
            limit is None and (total["plates"] != expected or total["unresolved"] != len(audit))
        ):
            raise ValueError(f"{source} incomplete evaluation")
        results[name] = row
    return results
