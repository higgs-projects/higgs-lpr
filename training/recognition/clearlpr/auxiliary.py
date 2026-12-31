"""ClearLPR training-only CTC and slot supervision, following SunlifeV/ClearLPR."""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from training import ALPHABET

from ..labels import targets
from .blocks import ConvNormAct
from .spatial import CosineClassifier


class AuxiliaryCTC(nn.Module):
    """Load the author's single-row branch separately so it cannot enter the inference graph."""

    def __init__(self, weights, samples):
        super().__init__()
        self.collapse = ConvNormAct(128, 128, kernel_size=(8, 1), padding=0)
        self.classifier = CosineClassifier(128, len(ALPHABET))
        source = torch.load(weights, map_location="cpu", weights_only=True)
        state = {
            k.removeprefix("aux_ctc."): v
            for k, v in source.get("model", {}).items()
            if k.startswith("aux_ctc.")
        }
        if not state or source.get("vocab_chars") != ["<blank>", *ALPHABET[1:]]:
            raise ValueError("ClearLPR auxiliary CTC requires the original training checkpoint and vocabulary")
        self.load_state_dict(state, strict=True)
        counts = Counter(c for row in samples for c in row.number)
        freq = torch.tensor([max(1, counts[c]) for c in ALPHABET[1:]], dtype=torch.float32)
        self.register_buffer("prior", F.pad((freq / freq.sum()).log(), (1, 0)))

    def forward(self, visual):
        seq = self.collapse(visual).squeeze(2).permute(2, 0, 1)
        return self.classifier(F.dropout(seq, 0.1, self.training))

    def loss(self, model, images, numbers, single, *, adjusted):
        visual = model.trunk(images)
        slots, attention = model.spatial.pool(visual)
        hidden = model.spatial.slot_context(slots)
        logits = model.spatial.classifier(F.dropout(hidden, 0.1, self.training))
        bias = self.prior * (0.30 if adjusted else 0.0)
        labels = targets(numbers)
        ce = F.cross_entropy(
            (logits + bias).flatten(0, 1), labels.flatten().to(images.device),
            reduction="none", label_smoothing=0.05,
        )
        if adjusted:
            ce = ce * (-torch.expm1(-ce)).clamp_min(1e-8).sqrt()
        overlap = attention @ attention.transpose(1, 2)
        off_diagonal = overlap * (1 - torch.eye(overlap.size(1), device=images.device))
        loss = ce.mean() + 0.05 * off_diagonal.square().mean()
        # Double rows have no single monotone alignment across the image width.
        if not single:
            return loss
        scores = (self(visual) + bias)[:, single]
        if scores.device.type == "mps":
            scores = scores.cpu()
        y = labels[single]
        lengths = (y != 0).sum(1)
        ctc = F.ctc_loss(
            scores.log_softmax(-1), y[y != 0].to(scores.device),
            torch.full_like(lengths, scores.size(0)), lengths, reduction="none", zero_infinity=True,
        )
        if adjusted:
            ct = ctc / lengths.to(scores.device)
            ctc = ctc * (-torch.expm1(-ct)).clamp_min(1e-8).sqrt()
        return loss + 0.30 * ctc.mean().to(images.device)
