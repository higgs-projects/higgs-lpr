"""CNN + CTC and SVTR image and sequence conventions, shared by PyTorch and ONNX inference."""

from training import ALPHABET

# Preserve all upstream IDs, including the blank and the three hazardous-goods characters.
ORIGINAL = "#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品"
SYMBOLS = ORIGINAL + "".join(c for c in ALPHABET if c not in ORIGINAL)
SIZE = (168, 48)
STEPS = 21
INPUT = "BGR float32 [1,3,48,168] (x/255-0.588)/0.193"


def normalize(image):
    import cv2
    import numpy as np

    if image.shape[:2] != SIZE[::-1]:
        image = cv2.resize(image, SIZE)
    return ((image.astype(np.float32) / 255 - 0.588) / 0.193).transpose(2, 0, 1)


def emissions(ids):
    """Collapse adjacent repeats before removing blanks, preserving A-blank-A as AA."""
    keep = ids != 0
    keep[1:] &= ids[1:] != ids[:-1]
    return keep


def decode(ids):
    return "".join(SYMBOLS[i] for i in ids[emissions(ids)])


def sequence_loss(logits, numbers):
    """CTC takes log probabilities ordered by time, then batch, then class."""
    import torch
    from torch.nn import functional as F

    lengths = [len(text) for text in numbers]
    ids = [SYMBOLS.index(c) for text in numbers for c in text]
    if not ids or 0 in ids or any(length not in (7, 8) for length in lengths):
        raise ValueError("Expected 7 or 8 nonblank symbols per plate")
    # Keep the convolutional network on MPS. The CPU CTC operation preserves autograd.
    if logits.device.type == "mps":
        logits = logits.cpu()
    log_probs = logits.log_softmax(-1).transpose(0, 1)
    return F.ctc_loss(
        log_probs,
        torch.tensor(ids, device=logits.device),
        torch.full((len(numbers),), logits.size(1), dtype=torch.long),
        torch.tensor(lengths),
        blank=0,
    )
