"""Run the standalone PyTorch teacher on a local vehicle photo or an isolated plate."""

import argparse
from pathlib import Path

import torch

from training import COLORS, MODELS, OUTPUT
from training.data.manifest import load
from training.inference import Detector, session
from training.recognition import ONNX_FILES
from training.recognition.dual_scale_transformer.data import tensor, views
from training.recognition.dual_scale_transformer.evaluate import load_run
from training.recognition.dual_scale_transformer.layout import Layout
from training.recognition.labels import decode, truth


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path, nargs="?")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    p.add_argument("--crop", action="store_true")
    p.add_argument("--retry", action="store_true")
    p.add_argument("--joint", action="store_true", help="Give the prior edge reader 80 percent weight")
    p.add_argument("--layout", action="store_true", help="Use the training character-type distribution")
    args = p.parse_args()
    if args.image:
        frame = load(args.image)
    else:
        from training.data.synthetic import example

        frame = example(crop=args.crop)
    quad = None
    if not args.crop:
        detector = Detector(MODELS)
        boxes = detector.detect(frame)
        if not boxes and args.retry:
            boxes = detector.retry(frame)
        if not boxes:
            print("未检测到车牌")
            return
        quad = max(boxes, key=lambda b: b[1])[0]
    model, _ = load_run(args.folder, args.device)
    small, large = [tensor(view[None, :, :, ::-1].copy(), args.device) for view in views(frame, quad)]
    prediction = model(small, large)
    scores = prediction.characters.cpu().numpy()
    if args.joint:
        fusion = session(OUTPUT / "fusion/models" / ONNX_FILES["fusion"])
        (prior,) = fusion.run(["characters"], {"image": small.cpu().numpy()})
        scores = 0.8 * prior + 0.2 * scores
    if args.layout:
        labels = Layout.load(args.folder / "layout.json").read(scores)
        number = truth(labels)[0]
    else:
        number = decode(scores)[0]
    result = number or "空白"
    if prediction.colors is not None:
        result += f"  {COLORS[prediction.colors.argmax(-1).item()]}牌"
    print(result)


if __name__ == "__main__":
    main()
