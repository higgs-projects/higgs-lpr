"""Offline, CPU-only diagnosis of 皖/川 on the official CCPD2019 test split."""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from training import ALPHABET, file_sha256
from training.artifacts import read, verify, write_json
from training.benchmark import load_image, official_rows
from training.data.library import official_index
from training.data.paths import settings
from training.inference import rectify
from training.recognition import SPATIAL_ATTENTION_WEIGHTS
from training.recognition.spatial_attention.net import SpatialAttention

SOURCE = "ccpd2019"
WAN, CHUAN = (ALPHABET.index(c) for c in "皖川")


def instrument(path):
    # Expose the attention probabilities and the eight pooled slots in memory only.
    graph = onnx.load(path, load_external_data=False)
    softmax = {n.output[0] for n in graph.graph.node if n.op_type == "Softmax"}
    (pool,) = [n for n in graph.graph.node if n.op_type == "MatMul" and n.input[0] in softmax]
    names = [pool.input[0], pool.output[0]]
    for name, size in zip(names, (320, 128), strict=True):
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 8, size])
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session, ["characters", *names]


def records(root):
    spec = read(root / "benchmarks" / f"{SOURCE}.json")
    index = official_index(root, SOURCE)
    verify(index, spec["index_sha256"])
    unique = {}
    for row in official_rows(index, spec["origin_split"]):
        (plate,) = row["plates"]
        if not (plate["number"] or "").startswith(("皖", "川")):
            continue
        key = row["subset"], row["sha256"], tuple(map(tuple, plate.get("corners") or ()))
        if key in unique:
            item = unique[key]
            if item[0]["plates"] != row["plates"]:
                raise ValueError("Duplicate crop has incompatible annotations")
            item[2] += 1
        else:
            unique[key] = [row, row["subset"], 1]
    return list(unique.values()), spec["index_sha256"]


def decode(ids):
    return "".join(ALPHABET[i] for i in ids if i)


def extract(root, run, work):
    from training.data.manifest import check_corners

    cv2.setNumThreads(1)
    meta = read(run / "run.json")
    path = run / "models/recog_spatial_attention.onnx"
    verify(path, meta["artifacts"][path.name])
    session, outputs = instrument(path)
    samples, index_sha256 = records(root)
    print("Distinct crops before checking corners", len(samples), flush=True)

    def one(item):
        row, subset, repeats = item
        plate = row["plates"][0]
        try:
            check_corners(plate["corners"], row["width"], row["height"])
        except ValueError:
            return None
        image = load_image(root, SOURCE, row)
        crop = rectify(image, plate["corners"])
        x = crop[:, :, ::-1].transpose(2, 0, 1)[None].astype("f") / 127.5 - 1
        logits, attn, slots = session.run(outputs, {"image": x})
        return plate["number"], decode(logits[0].argmax(1)), subset, repeats, slots[0], attn[0], crop

    # Keep all pooled features in local scratch space. Only sampled views go to the dashboard.
    slots = np.lib.format.open_memmap(work / "slots.npy", "w+", np.float32, (len(samples), 8, 128))
    rng = np.random.default_rng(3912)
    selected, counts, rows = {}, {}, []
    invalid = 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        for chunk in batched(samples, 256):
            for result in pool.map(one, chunk):
                if result is None:
                    invalid += 1
                    continue
                truth, pred, subset, repeats, features, attn, crop = result
                i = len(rows)
                slots[i] = features
                rows.append([truth, pred, subset, repeats])
                label = truth[0] + pred[:1]
                if label not in ("皖川", "川川", "皖皖"):
                    continue
                counts[label] = count = counts.get(label, 0) + 1
                pos = count - 1 if count <= 160 else rng.integers(count)
                if pos < 160:
                    selected[label, pos] = (i, attn.copy(), crop)
            if len(rows) % 5000 < 256:
                print(len(rows), flush=True)
    slots.flush()
    np.savez(
        work / "sample.npz",
        ids=[x[0] for x in selected.values()],
        attention=[x[1] for x in selected.values()],
        crops=[x[2] for x in selected.values()],
    )
    (work / "records.json").write_text(
        json.dumps(
            dict(rows=rows, index_sha256=index_sha256, invalid=invalid, model=file_sha256(path)), ensure_ascii=False
        )
    )


def projection(vectors):
    # Shared axes for both context variants. Fit on the displayed balanced sample only.
    x = torch.nn.functional.normalize(vectors, dim=-1).numpy().astype("float64")
    x -= x.mean(axis=0)
    _, singular, axes = np.linalg.svd(x, full_matrices=False)
    variance = (singular[:2] ** 2).sum() / (singular**2).sum()
    return (x @ axes[:2].T).round(5).tolist(), round(float(variance), 4)


def encode(data):
    return base64.b64encode(data).decode("ascii")


@torch.inference_mode()
def analyze(run, work):
    meta = read(run / "run.json")
    data = read(work / "records.json")
    if meta["artifacts"]["recog_spatial_attention.onnx"] != data["model"]:
        raise ValueError("Wrong export")
    checkpoint = run / "recognition" / SPATIAL_ATTENTION_WEIGHTS.name
    verify(SPATIAL_ATTENTION_WEIGHTS, meta["initial"]["recognition"])
    verify(checkpoint, meta["checkpoints"]["recognition"])
    ref = SpatialAttention.restore(SPATIAL_ATTENTION_WEIGHTS)
    net = SpatialAttention.restore(checkpoint, require_color=True)
    # Reusing a common input to all four heads is valid only if these tensors are identical.
    for key, tensor in ref.state_dict().items():
        if not key.startswith(("spatial.slot_context.", "spatial.classifier.", "color.")):
            if not torch.equal(tensor, net.state_dict()[key]):
                raise ValueError("This paired diagnostic requires a frozen backbone and attention")
    rows = data["rows"]
    pooled = torch.from_numpy(np.load(work / "slots.npy", mmap_mode="c")[: len(rows)])
    sample = np.load(work / "sample.npz")
    ids = sample["ids"]
    scores = []
    features = []
    for model in (net, ref):
        x = torch.cat([model.spatial.slot_context(b) for b in pooled.split(512)])
        features.append(x[ids, 0].clone())
        for head in (net, ref):
            scores.append(head.spatial.classifier(x[:, 0]))
    # NN, NO, ON, OO. The first letter denotes context, the second the classifier.
    logits = torch.stack(scores, 1)
    ids4 = logits.argmax(-1).numpy()
    expected = np.array([ALPHABET.index(r[0][0]) for r in rows])
    is_error = np.array([r[0][0] == "皖" and r[1].startswith("川") for r in rows])
    disagreements = sum(ALPHABET[i] != r[1][:1] for i, r in zip(ids4[:, 0], rows) if r[1])
    if disagreements:
        # A leading blank may compress later slots to the first position in production.
        print("Slot 0 differs from decoded first character", disagreements)
    # Use the deployed decoder for counterfactuals too, including leading blank(s).
    for j in range(4):
        blank = np.flatnonzero(ids4[:, j] == 0)
        if len(blank):
            context = (net, ref)[j // 2].spatial.slot_context
            classifier = (net, ref)[j % 2].spatial.classifier
            for batch in batched(blank, 512):
                predictions = classifier(context(pooled[list(batch)])).argmax(-1)
                ids4[list(batch), j] = [next((n for n in p if n), 0) for p in predictions.tolist()]
    mismatch = sum(ALPHABET[i].strip("#") != r[1][:1] for i, r in zip(ids4[:, 0], rows))
    if mismatch:
        raise ValueError("Checkpoint predictions disagree with export")
    if len(ids) < 2:
        raise ValueError("Insufficient examples for PCA")
    raw_xy, raw_var = projection(pooled[ids, 0])
    joint_xy, joint_var = projection(torch.cat(features))
    samples = []
    for j, (i, attention, image) in enumerate(zip(ids, sample["attention"], sample["crops"], strict=True)):
        truth, pred, subset, repeats = rows[i]
        # Only the province and its immediate context are needed by the browser.
        ok, png = cv2.imencode(".png", image[:, :60])
        if not ok:
            raise ValueError("Preview encoding failed")
        probs = logits[i, 0].softmax(-1)
        samples.append(
            dict(
                truth=truth[0],
                predicted=pred[0],
                subset=subset,
                repeats=repeats,
                leftMass=round(float(attention[0].reshape(8, 40)[:, :8].sum()), 6),
                xy=[raw_xy[j], joint_xy[j], joint_xy[j + len(ids)]],
                heads=[ALPHABET[k] for k in ids4[i]],
                margin=[round(float(v), 3) for v in logits[i, :, WAN] - logits[i, :, CHUAN]],
                scores=[round(float(probs[k]), 5) for k in (WAN, CHUAN)],
                crop=encode(png),
                attention=encode((attention[0] / attention[0].max() * 255).round().astype("uint8")),
            )
        )

    def summary(mask):
        preds = ids4[mask]
        return dict(
            n=int(mask.sum()), wan=(preds == WAN).sum(0).tolist(), chuan=(preds == CHUAN).sum(0).tolist()
        )

    return dict(
        schema=2,
        model=data["model"],
        source=SOURCE,
        index_sha256=data["index_sha256"],
        invalid=data["invalid"],
        mismatch=mismatch,
        rawErrors=sum(r[3] for i, r in enumerate(rows) if is_error[i]),
        errors=summary(is_error),
        wan=summary(expected == WAN),
        chuan=summary(expected == CHUAN),
        subsets={g: summary((expected == WAN) & (np.array([r[2] for r in rows]) == g)) for g in sorted({r[2] for r in rows})},
        variance=[raw_var, joint_var, joint_var],
        samples=samples,
    )


def main():
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--root", type=Path, default=settings().root)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        extract(args.root.resolve(), args.run, Path(tmp))
        report = analyze(args.run, Path(tmp))
    write_json(args.output or args.run / "diagnostics.json", report)
    print(report["errors"])


if __name__ == "__main__":
    main()
