"""Scoped spatial edit at the output of the real PMC U-Net."""
from contextlib import contextmanager
import hashlib
import torch
from .spatial import TIMES, guided_pair, require, basis


def digest_tensor(a):
    return hashlib.sha256(a.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@contextmanager
def intervene(pipe, theta, q, keep=None):
    require(theta.shape==(3,) and theta.dtype==torch.float32 and ((theta>=0)&(theta<=.5)).all() and
            q.shape==(1,1,64,64) and q.dtype==torch.float32 and ((q>=0)&(q<=1)).all(), 'Control contract')
    stats = []
    own = 'forward' in pipe.unet.__dict__
    original = pipe.unet.forward

    def forward(*args,**kwargs):
        i = len(stats)
        t = int(torch.as_tensor(args[1] if len(args)>1 else kwargs['timestep']).flatten()[0])
        require(i<51 and t==TIMES[i], 'Denoising index')
        output = original(*args,**kwargs)
        require(isinstance(output,tuple) and len(output)>=1,'UNet return signature')
        raw = output[0]
        require(torch.isfinite(raw).all() and raw.shape==(2,4,64,64) and raw.dtype==torch.float16,'Denoiser output')
        edited = guided_pair(raw,q,theta,i)
        require(torch.isfinite(edited).all() and torch.equal(raw[:1].view(torch.int16),edited[:1].view(torch.int16)),
                'Unconditional branch changed')
        delta = edited[1:].float()-raw[1:].float()
        changes = edited[1:].view(torch.int16)!=raw[1:].view(torch.int16)
        require(not (changes&(q==0)).any(), 'Protected cells changed')
        active = i<36
        if not active:
            require(not changes.any(), 'Unexpected late edit')
        weight = float((theta*theta.new_tensor(basis(t))).sum()) if active else 0.
        direction = raw[1:].float()-raw[:1].float()
        stats.append(dict(index=i,t=t,k=weight,enabled=active,
             raw=digest_tensor(raw),edited=digest_tensor(edited),
             bit_changes=int(changes.sum()), changed=int((delta!=0).sum()),
             changed_cells=int((delta!=0).any(1).sum()),
             direction_energy=float(direction.square().sum()),
             weighted_energy=float((weight*q*direction).square().sum()),
             quantized_energy=float(delta.square().sum()),absolute=float(delta.abs().sum())))
        if keep is not None:
            keep.write(raw.detach().cpu().numpy().tobytes())
        return (edited,*output[1:]) if edited is not raw else output
    try:
        pipe.unet.forward = forward
        yield stats
        require(len(stats)==51, 'Incomplete call sequence')
    finally:
        if own:
            pipe.unet.forward = original
        else:
            del pipe.unet.forward
