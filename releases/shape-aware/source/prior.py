"""The fixed Shape-Aware foreground prior and eight-candidate selector."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from amodal_benchmark.dataset import sha256


SEED_SLOTS = (11, 22, 33, 44, 55, 66, 77, 88)


def visible_box(visible, padding=2.0):
    """Square input crop defined only by observable support, including outpaint."""
    yy, xx = np.where(visible)
    if not len(xx) or padding < 1:
        raise ValueError("Nonempty visible support and padding >=1 required")
    side = int(np.ceil(max(xx.max() - xx.min() + 1, yy.max() - yy.min() + 1) * padding))
    x0 = int(np.floor((xx.min() + xx.max() + 1 - side) / 2))
    y0 = int(np.floor((yy.min() + yy.max() + 1 - side) / 2))
    return x0, y0, x0 + side, y0 + side


def observation_tensor(rgb, visible, unknown=None, size=256):
    visible = np.asarray(visible, bool)
    unknown = ~visible if unknown is None else np.asarray(unknown, bool) & ~visible
    if rgb.shape != (*visible.shape, 3) or unknown.shape != visible.shape:
        raise ValueError("Shape observations must share one frame")
    neutral = np.full_like(rgb, 127)
    neutral[visible] = rgb[visible]
    rgb_small = np.asarray(Image.fromarray(neutral).resize((size, size), Image.Resampling.BILINEAR), np.float32)
    masks = [np.asarray(Image.fromarray(m.astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST))
             for m in (visible, unknown)]
    # Normalize only RGB using the pretrained encoder's fixed normalization.
    rgb_small = (rgb_small / 255 - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return np.concatenate([rgb_small.transpose(2, 0, 1), np.stack(masks)], axis=0).astype(np.float32)


def make_network(pretrained=False):
    import torch
    from torch import nn
    from torchvision.models import ResNet34_Weights, resnet34

    def block(inputs, outputs):
        return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.GroupNorm(8, outputs),
                             nn.SiLU(), nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
                             nn.GroupNorm(8, outputs), nn.SiLU())

    class AmodalUNet(nn.Module):
        def __init__(self):
            super().__init__()
            encoder = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            conv = nn.Conv2d(5, 64, 7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                conv.weight[:, :3].copy_(encoder.conv1.weight)
                conv.weight[:, 3:].zero_()
            self.stem = nn.Sequential(conv, encoder.bn1, encoder.relu)
            self.pool = encoder.maxpool
            self.layers = nn.ModuleList([encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4])
            self.decoders = nn.ModuleList([block(512+256, 256), block(256+128, 128),
                                          block(128+64, 64), block(64+64, 64)])
            self.output = nn.Sequential(block(64+5, 32), nn.Conv2d(32, 1, 1))

        def forward(self, inputs):
            skips = [self.stem(inputs)]
            x = self.pool(skips[0])
            for layer in self.layers:
                x = layer(x)
                skips.append(x)
            for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
                x = nn.functional.interpolate(x, skip.shape[-2:], mode="bilinear", align_corners=False)
                x = decoder(torch.cat([x, skip], 1))
            x = nn.functional.interpolate(x, inputs.shape[-2:], mode="bilinear", align_corners=False)
            return self.output(torch.cat([x, inputs], 1))

    return AmodalUNet()


def score_masks(probability, masks):
    """Expected intersection/union, preserving probability values."""
    probability = np.asarray(probability, np.float64)
    if probability.ndim != 2 or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Expected a finite 2D probability mask")
    scores = []
    for mask in masks:
        mask = np.asarray(mask, bool)
        if mask.shape != probability.shape:
            raise ValueError("Candidate and prior frames differ")
        scores.append(float(probability[mask].sum() / (mask.sum() + probability[~mask].sum())) if mask.any() else None)
    return scores


def project_crop(probability, box, support):
    x0, y0, x1, y1 = box
    if (probability.dtype != np.float64 or probability.shape != (y1-y0, x1-x0)
            or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1))):
        raise ValueError('Finite double-precision native crop required')
    height, width = support.shape
    left, top, right, bottom = max(0,x0), max(0,y0), min(width,x1), min(height,y1)
    if left >= right or top >= bottom:
        raise ValueError('Native crop must intersect the image')
    canvas = np.zeros(support.shape, np.float64)
    canvas[top:bottom,left:right] = probability[top-y0:bottom-y0,left-x0:right-x0]
    canvas[support] = 1
    return canvas


def mirror_prior(model, rgb, support):
    import torch
    rgb, support = np.asarray(rgb,np.uint8), np.asarray(support,bool)
    if rgb.shape != (*support.shape,3):
        raise ValueError('Visible observation frames differ')
    if not support.any():
        empty = np.zeros(support.shape,np.float64)
        return empty,empty.copy(),empty.copy(),None
    box = visible_box(support,2.)
    observed = np.array(Image.fromarray(rgb).crop(box))
    cropped = np.array(Image.fromarray(support).crop(box))
    observed[~cropped] = 127
    model = model.double().eval()
    device = next(model.parameters()).device
    fields = []
    with torch.inference_mode(),torch.autocast('cuda',enabled=False),torch.backends.cudnn.flags(
            enabled=False,benchmark=False,deterministic=True,allow_tf32=False):
        for flip in (False,True):
            image = np.ascontiguousarray(observed[:,::-1]) if flip else observed
            visible = np.ascontiguousarray(cropped[:,::-1]) if flip else cropped
            # Keep original observable preprocessing; promote before neural arithmetic.
            inputs = torch.from_numpy(observation_tensor(image,visible)).unsqueeze(0).to(device=device,dtype=torch.float64)
            logits = model(inputs)
            if logits.dtype != torch.float64:
                raise ValueError('The shape network must retain double arithmetic')
            native = torch.nn.functional.interpolate(logits,cropped.shape,mode='bilinear',align_corners=False)
            probability = (native-2.).sigmoid()[0,0].cpu().numpy()
            if flip:
                probability = probability[:,::-1].copy()
            fields.append(project_crop(probability,box,support))
    return fields[0],fields[1],(fields[0]+fields[1])*.5,box


def original_prior(model, rgb, support, bias=-2.):
    if bias != -2.:
        raise ValueError('The fixed mirror prior uses logit bias -2')
    _, _, probability, box = mirror_prior(model, rgb, support)
    if box is None:
        return probability, None, None, None
    observed = np.array(Image.fromarray(np.asarray(rgb, np.uint8)).crop(box))
    cropped = np.array(Image.fromarray(np.asarray(support, bool)).crop(box))
    observed[~cropped] = 127
    return probability, box, observed, cropped


def progressive_seed(target_seed, iteration, slot):
    payload = f"surface-progressive-v1:{target_seed}:{iteration}:{slot}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def choose(scores):
    eligible = [(index, value) for index, value in enumerate(scores) if value is not None]
    if not scores:
        raise ValueError("Shape-Aware requires a nonempty candidate pool")
    if any(not np.isfinite(value) or not 0 <= value <= 1 for _, value in eligible):
        raise ValueError("Shape-Aware candidate scores must be finite and bounded")
    return (max(eligible, key=lambda item: item[1])[0], False) if eligible else (0, True)


def project_prior(probability, visible, crop_rc, size):
    r0, r1, c0, c1 = crop_rc
    height, width = visible.shape
    if probability.shape != visible.shape or not (0 <= r0 < r1 <= height and 0 <= c0 < c1 <= width):
        raise ValueError("Original prior and progressive crop frames differ")
    region = np.s_[r0:r1, c0:c1]
    prior = np.array(Image.fromarray(probability[region]).resize(size, Image.Resampling.BILINEAR))
    support = np.array(Image.fromarray(visible[region]).resize(size, Image.Resampling.NEAREST))
    prior = np.clip(prior, 0, 1)
    prior[support] = 1
    return prior, support


def match_candidate(instances, visible):
    masks = [] if instances is None else [np.asarray(mask, bool) for mask in instances]
    if any(mask.shape != visible.shape for mask in masks):
        raise ValueError("Candidate segmentation and original visible frames differ")
    overlap = [float((mask & visible).sum() / max(1, (mask | visible).sum())) for mask in masks]
    if not overlap or max(overlap) <= 0:
        return np.zeros_like(visible)
    return masks[int(np.argmax(overlap))]


def read(path):
    return json.loads(Path(path).read_bytes())


def check_prior(package):
    """Require the exact external files recorded by the original run before loading."""
    pins = read(Path(__file__).with_name("prior-files.json"))
    for relative, expected in pins.items():
        if sha256(package / relative) != expected:
            raise ValueError(f"Shape-Aware prior file differs: {relative}")


def load_prior(package):
    import torch
    package = Path(package)
    check_prior(package)
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or "QUADRO RTX 6000" not in torch.cuda.get_device_name().upper()
            or not str(torch.__version__).startswith("1.13.1") or torch.version.cuda != "11.7"):
        raise RuntimeError("Use one visible validated Quadro per benchmark worker")
    training = read(package / "candidate/training.json")
    saved = torch.load(package / "candidate/best.pt", map_location="cpu", weights_only=False)
    expected = next(row["validation"] for row in training["history"] if row["epoch"] == 7)
    if saved.get("epoch") != 7 or saved.get("contract") != training["contract"] or saved.get("validation") != expected:
        raise ValueError("Shape-Aware checkpoint payload changed")
    model = make_network(pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    return model.double().cuda().eval()
