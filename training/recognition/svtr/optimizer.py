"""PaddleOCR Chinese SVTR-Tiny AdamW settings, with epochs set by the fine-tuning profile."""

from math import cos, pi

import torch


def transfer_optimizer(model, epochs, *, completed=0):
    decay, exempt = [], []
    for name, p in model.named_parameters():
        if p.requires_grad and not name.startswith("color."):
            group = exempt if p.ndim == 1 or "norm" in name or name == "position" else decay
            group.append(p)
    lr = 0.0003
    optimizer = torch.optim.AdamW(
        [{"params": decay, "initial_lr": lr}, {"params": exempt, "initial_lr": lr, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.99), eps=8e-8, weight_decay=0.05,
    )
    warmup = min(5, epochs - 1)

    def multiplier(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        return (1.0 + cos(pi * (epoch - warmup) / (epochs - warmup))) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier, last_epoch=completed - 1)
