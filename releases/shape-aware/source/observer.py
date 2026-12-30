"""Observation of the pinned PMC transition without changing returned states."""
from contextlib import contextmanager
import hashlib
import inspect
import random
import numpy as np
import torch


@contextmanager
def preserve_rng():
    py, npstate, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(npstate)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def tensor_record(value):
    a = value.detach().cpu().contiguous()
    return dict(shape=list(a.shape), dtype=str(a.dtype),
                sha256=hashlib.sha256(a.numpy().tobytes()).hexdigest())


def tree_record(value):
    if isinstance(value, torch.Tensor):
        return tensor_record(value)
    if isinstance(value, dict):
        return {str(k): tree_record(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [tree_record(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(type(value))


def rng_record():
    npstate = np.random.get_state()
    return dict(python=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
                numpy=hashlib.sha256(repr(npstate[0:1]+npstate[2:]).encode()+npstate[1].tobytes()).hexdigest(),
                cpu=tensor_record(torch.get_rng_state()),
                cuda=[tensor_record(s) for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [])


def scheduler_record(s):
    return {k: tree_record(getattr(s, k)) for k in
            ('counter', 'ets', 'cur_model_output', 'cur_sample', 'timesteps') if hasattr(s, k)}


@contextmanager
def observe_pipeline(pipe, observe=False, terminal=None):
    """Only the one extra post-replacement prediction is observational."""
    record = dict(calls=[], steps=[], extra_calls=0, transition=None, decoded_rgb=[])
    original_decode = pipe.vae.decode
    own_decode = 'decode' in pipe.vae.__dict__
    # At t=301 the pinned pipeline decodes the background then the mixed
    # latent before scheduler.step. The final decode follows the last step.
    positions = (('background', 36, 35), ('mixed', 36, 35), ('final', 51, 51))

    def decode(*args, **kwargs):
        index = len(record['decoded_rgb'])
        if index >= len(positions):
            raise ValueError('Unexpected extra decoded RGB')
        phase, calls, steps = positions[index]
        if (len(record['calls']), len(record['steps'])) != (calls, steps):
            raise ValueError('Unexpected decoded RGB timing: '+phase)
        if phase == 'final' and terminal is not None:
            if terminal.final is None or not torch.equal(args[0], terminal.final/pipe.vae.config.scaling_factor):
                raise ValueError('Wrong final latent or decoder scaling')
        result = original_decode(*args, **kwargs)
        rgb = result[0]
        if (not isinstance(rgb, torch.Tensor) or rgb.dtype != torch.float16 or
                tuple(rgb.shape) != (1, 3, 512, 512)):
            raise ValueError('Unexpected decoded RGB layout: '+phase)
        pixels = rgb.detach().cpu().contiguous()
        if not np.isfinite(pixels.numpy()).all():
            raise ValueError('Nonfinite decoded RGB before postprocessing: '+phase)
        record['decoded_rgb'].append(dict(phase=phase, calls=calls, steps=steps,
                                          finite=True, tensor=tensor_record(pixels)))
        return result
    original_forward, original_step = pipe.unet.forward, pipe.scheduler.step
    own_forward, own_step = 'forward' in pipe.unet.__dict__, 'step' in pipe.scheduler.__dict__
    current = {}

    def forward(*args, **kwargs):
        out = original_forward(*args, **kwargs)
        sample = args[0] if args else kwargs['sample']
        t = args[1] if len(args)>1 else kwargs['timestep']
        current.update(args=args, kwargs=kwargs, sample=sample, timestep=t, out=out)
        record['calls'].append(dict(timestep=int(t), input=tensor_record(sample), output=tree_record(out)))
        return out

    def step(noise, t, sample, *args, **kwargs):
        before = scheduler_record(pipe.scheduler)
        if int(t) == 301 and observe:
            caller = inspect.currentframe().f_back.f_locals
            required = ('swap_interm_latent', 'interm_query_mask', 'noisy_object_removed_latents')
            if not all(k in caller for k in required):
                raise ValueError('Pinned transition frame locals are unavailable')
            raw = dict(original=current['sample'][:1, :4].detach().cpu().numpy(),
                       mixed=caller['swap_interm_latent'].detach().cpu().numpy(),
                       replacement=sample.detach().cpu().numpy(),
                       background=caller['noisy_object_removed_latents'].detach().cpu().numpy(),
                       cluster=np.asarray(caller['interm_query_mask']).copy(),
                       old_prediction=noise.detach().cpu().numpy())
            extra_sample = current['sample'].clone()
            extra_sample[:, :4] = pipe.scheduler.scale_model_input(sample.expand(2, -1, -1, -1), t)
            extra_args = list(current['args'])
            extra_kwargs = dict(current['kwargs'])
            if extra_args:
                extra_args[0] = extra_sample
            else:
                extra_kwargs['sample'] = extra_sample
            rng_before = rng_record()
            with preserve_rng():
                extra = original_forward(*extra_args, **extra_kwargs)[0]
            uncond, cond = extra.chunk(2)
            fresh = uncond + pipe.guidance_scale * (cond-uncond)
            raw['fresh_prediction'] = fresh.detach().cpu().numpy()
            if rng_record() != rng_before or scheduler_record(pipe.scheduler) != before:
                raise ValueError('Observational query changed RNG or scheduler')
            record.update(extra_calls=record['extra_calls']+1, transition=raw)
        result = original_step(noise, t, sample, *args, **kwargs)
        record['steps'].append(dict(timestep=int(t), before=before, after=scheduler_record(pipe.scheduler),
                                    output=tree_record(result)))
        if terminal is not None and len(record['steps']) == 51:
            if len(result) != 1 or int(t) != 1:
                raise ValueError('Unexpected terminal scheduler state')
            return (terminal.apply(result[0]),)
        return result

    pipe.unet.forward, pipe.scheduler.step = forward, step
    pipe.vae.decode = decode
    try:
        yield record
        if len(record['decoded_rgb']) != len(positions):
            raise ValueError('Incomplete decoded RGB coverage')
    finally:
        if own_decode:
            pipe.vae.decode = original_decode
        else:
            del pipe.vae.decode
        if own_forward:
            pipe.unet.forward = original_forward
        else:
            del pipe.unet.forward
        if own_step:
            pipe.scheduler.step = original_step
        else:
            del pipe.scheduler.step
