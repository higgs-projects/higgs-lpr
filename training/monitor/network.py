"""Inspect a recognition architecture on demand, outside the monitoring and training processes."""

import json
import os
import re
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path

from training import OUTPUT, file_sha256
from training.recognition import INPUTS, ONNX_FILES

_lock = threading.Lock()


def network(run, root=OUTPUT):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run):
        return None
    folder = root / run
    meta = folder / "run.json"
    if folder.is_symlink() or meta.is_symlink() or not meta.is_file():
        return None
    with _lock:
        return inspect_run(folder, meta.stat().st_mtime_ns)


@lru_cache(maxsize=12)
def inspect_run(folder, revision):
    # The export updates run.json. Keep torch and ONNX allocations out of the web server.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    child = subprocess.run(
        [sys.executable, "-B", "-m", __name__, str(folder)], env=env, timeout=40,
        check=True, capture_output=True,
    )
    return json.loads(child.stdout)


def stages(name):
    # Group source modules by the points where character and colour features diverge.
    if name == "svtr":
        return [
            ("卷积嵌入 + 位置编码", "stem position"),
            ("局部注意力 × 3", "stages.0"),
            ("局部 × 3 + 全局 × 3", "stages.1 stages.2"),
            ("全局注意力 × 3", "stages.3 stages.4"),
            ("高度平均 → CTC", "text"),
            ("全局平均 → 底色", "color"),
        ]
    if name == "spatial_attention":
        return [
            ("卷积下采样", "trunk.0 trunk.1"),
            ("残差特征", "trunk.2 trunk.3 trunk.4 trunk.5 trunk.6"),
            ("多尺度上下文", "trunk.7"),
            ("空间注意力", "spatial.attn_conv1 spatial.attn_conv2 spatial.attn_proj"),
            ("加权汇聚 → 槽位上下文", "spatial.slot_context"),
            ("余弦字符分类", "spatial.classifier"),
            ("视觉 + RGB 统计 → 底色", "color"),
        ]
    if name == "cnn_ctc":
        return [("卷积主干", "trunk"), ("最大池化 → CTC", "pool text"), ("卷积 → 底色", "color")]
    return [
        ("MobileViT 编码器", "encoder"),
        ("视觉适配器", "adapter"),
        ("自回归解码 × 8", "decoder"),
        ("全局平均 → 底色", "color"),
    ]


def architecture(name, args):
    import torch

    from training.recognition.export import RECOGNITION_MODELS

    torch.set_num_threads(1)
    if name == "spatial_attention":
        width = args.get("recognition_width", 128)
        if not isinstance(width, int) or not 1 <= width <= 4096:
            raise ValueError("Invalid width")
        net = RECOGNITION_MODELS[name](width)
        mode = (args.get("study_optimizer") or {}).get("prefix")
        if mode in ("isolated", "gated"):
            net.spatial.slot_context.configure_prefix(mode)
    else:
        net = RECOGNITION_MODELS[name]()
    # A single blank input captures actual tensor shapes, including residual and attention blocks.
    layers = {}
    def capture(key):
        def hook(module, inputs, output):
            layers[key] = dict(path=key, kind=type(module).__name__, input=list(inputs[0].shape),
                               output=list(output.shape), params=sum(p.numel() for p in module.parameters()))
        return hook

    for key, module in net.named_modules():
        if key:
            module.register_forward_hook(capture(key))
    w, h = INPUTS[name].size
    image = torch.zeros(1, 3, h, w)
    with torch.inference_mode():
        chars, colors = net.eval()(image)
    if name == "svtr":
        layers["position"] = dict(path="position", kind="Parameter", input=[], output=list(net.position.shape),
                                  params=net.position.numel())
    nodes = []
    for title, paths in stages(name):
        keys = paths.split()
        members = [v for k, v in layers.items() if any(k == p or k.startswith(p + ".") for p in keys)]
        nodes.append(dict(title=title, layers=members, params=sum(layers[k]["params"] for k in keys),
                          output=layers[keys[-1]]["output"]))
    nodes[-2]["output"] = list(chars.shape)
    nodes[-1]["output"] = list(colors.shape)
    nodes[-1]["branch"] = "color"
    text = {"svtr": 4, "cnn_ctc": 1, "spatial_attention": 3, "translprnet": 1}[name]
    for node in nodes[text:-1]:
        node["branch"] = "text"
    count = sum(p.numel() for p in net.parameters())
    if count != sum(n["params"] for n in nodes):
        raise ValueError("Unassigned parameters")
    return dict(input=list(image.shape), params=count, nodes=nodes)


def exported(path, digest):
    import onnx

    if path.is_symlink() or path.parent.is_symlink() or file_sha256(path) != digest:
        return None
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    # Return only operator types, edges and dimensions. Never return tensor values.
    def shape(item):
        return [dim.dim_value or None for dim in item.type.tensor_type.shape.dim]
    sources = {i.name: 0 for i in graph.input}
    ops = []
    for i, node in enumerate(graph.node, 1):
        inputs = sorted({sources[k] for k in node.input if k in sources})
        ops.append(dict(op=node.op_type, inputs=inputs))
        sources.update((output, i) for output in node.output)
    return dict(ops=ops, inputs=[shape(i) for i in graph.input],
                outputs=[dict(index=sources[o.name], shape=shape(o)) for o in graph.output])


def describe(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    args = meta["args"]
    name = args["recognizer"]
    if name not in INPUTS:
        return None
    result = architecture(name, args)
    filename = ONNX_FILES[name]
    digest = (meta.get("artifacts") or {}).get(filename)
    if digest:
        try:
            result["export"] = exported(folder / "models" / filename, digest)
        except (OSError, ValueError):
            result["export"] = None
    return result


if __name__ == "__main__":
    print(json.dumps(describe(Path(sys.argv[1]))))
