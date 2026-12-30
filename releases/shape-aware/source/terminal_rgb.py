"""One fixed visible-data inverse step sequence. Never sees scoring targets."""
import copy
import math
import numpy as np
import torch

from .observed_gate import fingerprint, fractions
from .observer import rng_record, scheduler_record, tensor_record


def finite(value):
    if not bool(torch.isfinite(value).all()):
        raise ValueError('Nonfinite terminal measurement')
    return value


class Decoder:
    def __init__(self, vae):
        self.scale = float(vae.config.scaling_factor)
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('Missing VAE scale')
        self.cast = {}
        for name in ('post_quant_conv','decoder'):
            source = getattr(vae, name)
            model = copy.deepcopy(source).eval().float().requires_grad_(False)
            values = model.state_dict()
            if source.training or values.keys() != source.state_dict().keys():
                raise ValueError('Frozen decoder inventory differs')
            for k, v in source.state_dict().items():
                if v.data_ptr() == values[k].data_ptr() or not torch.equal(v.float(), values[k]):
                    raise ValueError('Decoder copy is aliased or changed')
                self.cast[name+'.'+k] = fingerprint(values[k])
            setattr(self, name, model)

    def __call__(self, z):
        y = self.decoder(self.post_quant_conv(z/self.scale))
        if y.dtype != torch.float32 or y.shape != (1,3,512,512):
            raise ValueError('Surrogate decoder precision or shape differs')
        return (finite(y)*.5 + .5).clamp(0,1)


def energy(residual, mask):
    epsilon = residual.new_tensor(1/255.)
    error = (residual.square() + epsilon.square()).sqrt() - epsilon
    return (error * mask).sum()/(3*mask.sum().clamp_min(1))


def correct(latent, decode, visible, observed, repair, v):
    if (latent.shape != (1,4,64,64) or latent.dtype != torch.float16 or
            observed.shape != (1,3,512,512) or observed.dtype != torch.uint8 or
            repair.dtype != torch.bool or (visible & repair).any()):
        raise ValueError('Missing or invalid original measurement')
    _, _, expected = fractions(visible, repair.float())
    if not torch.equal(v, expected) or v.dtype != torch.float32 or v.requires_grad:
        raise ValueError('Visible fractions differ')
    ref = finite(latent.detach().float())
    y = observed.masked_fill(~visible, 0).float()/255.
    z, anchor, rows = ref.clone(), None, []
    with torch.enable_grad(), torch.autocast(device_type=z.device.type, enabled=False):
        for index in range(4):
            z = z.detach().requires_grad_(True)
            pixels = finite(decode(z))
            if anchor is None:
                anchor = pixels.detach().clone()
            primary = energy(pixels-y, visible)
            stability = energy(pixels-anchor, repair)
            objective = finite(primary + .25*stability)
            g, = torch.autograd.grad(objective, (z,))
            with torch.no_grad():
                q = finite(((v*finite(g).square()).sum()/(4*v.sum()) + 1e-16).sqrt())
                proposal = z - .03*v*g/q
                displacement = torch.clamp(finite(proposal)-ref, -.12*v, .12*v)
                z = finite(ref+displacement)
                rows.append(dict(index=index, visible=float(primary), stability=float(stability),
                    q=float(q), max_step=float(displacement.abs().max()),
                    clipped=float(((proposal-ref).abs() > .12*v).float().mean()),
                    gradient=fingerprint(g), latent=fingerprint(z)))
    result = finite(z.to(latent.dtype))
    if not torch.equal(result*(v == 0), latent*(v == 0)):
        raise ValueError('Unobserved coordinates changed')
    return result, dict(steps=rows, reference=tensor_record(latent), corrected=tensor_record(result),
                        stability_empty=not bool(repair.any()), anchor=fingerprint(anchor))


class Terminal:
    def __init__(self, pipe, decoder, generator, observed, visible, repair, v):
        self.pipe, self.decoder, self.generator = pipe, decoder, generator
        self.inputs = (visible, observed, repair, v)
        self.raw = self.final = None
        self.log = dict(mode='trained', executed=False)

    def snapshot(self):
        return (rng_record(), tensor_record(self.generator.get_state()), scheduler_record(self.pipe.scheduler))

    def apply(self, z):
        if self.raw is not None:
            raise ValueError('Repeated terminal update')
        self.raw = z.detach().clone()
        state = self.snapshot()
        self.final, data = correct(self.raw, self.decoder, *self.inputs)
        if state != self.snapshot():
            raise ValueError('Correction changed RNG or scheduler')
        self.log.update(data, executed=True)
        return self.final

    def paired_decode(self):
        if self.raw is None or not self.log['executed']:
            raise ValueError('Missing corrected terminal state')
        state = self.snapshot()
        z = self.raw
        with torch.no_grad():
            pipe = self.pipe
            generator = torch.Generator(device=z.device)
            generator.set_state(self.generator.get_state())
            rgb = finite(pipe.vae.decode(z/pipe.vae.config.scaling_factor, return_dict=False, generator=generator)[0])
            if rgb.dtype != torch.float16 or tuple(rgb.shape) != (1,3,512,512):
                raise ValueError('Noncanonical paired decode')
            self.log['auxiliary_decoder'] = tensor_record(rgb)
            image, flags = pipe.run_safety_checker(rgb, z.device, z.dtype)
            denorm = [True] if flags is None else [not flag for flag in flags]
            output = pipe.image_processor.postprocess(image, output_type='pil', do_denormalize=denorm)[0]
        if state != self.snapshot() or not torch.equal(generator.get_state(), self.generator.get_state()):
            raise ValueError('Diagnostic changed RNG or scheduler')
        self.log['isolation'] = True
        return output
