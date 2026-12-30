"""Bind the measured pixels to the current repair mask."""
import hashlib

import torch
from torch.nn import functional as F


def fingerprint(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def fractions(visible, mask):
    if (visible.shape != (1,1,512,512) or visible.dtype != torch.bool or not visible.any() or
            mask.shape != visible.shape or mask.dtype != torch.float32 or
            not ((mask == 0) | (mask == 1)).all()):
        raise ValueError('Invalid measured pixel support or PMC binary mask')
    repair = mask.bool() & ~visible
    return repair, F.avg_pool2d(repair.float(), 8), F.avg_pool2d(visible.float(), 8)
