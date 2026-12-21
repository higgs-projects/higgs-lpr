"""Export one dynamic, fused YOLO26s Pose model for both mobile clients."""
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO


@torch.no_grad()
def export(checkpoint, models):
    model = YOLO(str(checkpoint), task="pose").model.float().eval()
    head = model.model[-1]
    if not model.end2end or list(head.kpt_shape) != [4, 2] or head.nc != 2:
        raise ValueError("Expected a two-class end-to-end four-corner detector")
    model.fuse(verbose=False)
    head.dynamic = head.export = True
    head.format = "onnx"
    path = models / "pose26.onnx"
    sample = torch.zeros(1, 3, 640, 640)
    model(sample)
    torch.onnx.export(model, sample, str(path), opset_version=17, dynamo=False,
                      input_names=["image"], output_names=["plates"],
                      dynamic_axes={"image": {2: "height", 3: "width"}})
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for h, w in [(384, 224), (384, 640)]:
        x = torch.full((1, 3, h, w), 114/255)
        result, = session.run(["plates"], {"image": x.numpy()})
        if result.shape != (1, 300, 14) or not torch.isfinite(torch.from_numpy(result)).all():
            raise ValueError("Unexpected detector output")
