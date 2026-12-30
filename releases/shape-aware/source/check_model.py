import gc, re, hashlib, json
from pathlib import Path
import torch


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


PROJECT = Path(__file__).resolve().parents[3]


def read(name):
    return json.loads(Path(name).read_bytes())

def check_extension():
    from groundingdino import _C
    value = torch.ones((1, 4, 1, 4), device='cuda')
    shapes = torch.tensor([[2, 2]], dtype=torch.long, device='cuda')
    starts = torch.zeros(1, dtype=torch.long, device='cuda')
    locations = torch.full((1, 2, 1, 1, 2, 2), .5, device='cuda')
    weights = torch.full((1, 2, 1, 1, 2), .5, device='cuda')
    check = _C.ms_deform_attn_forward(value, shapes, starts, locations, weights, 64)
    if tuple(check.shape) != (1, 2, 4) or not torch.equal(check, torch.ones_like(check)):
        raise ValueError('Allocated GroundingDINO extension forward failed')
    gradients = _C.ms_deform_attn_backward(value, shapes, starts, locations, weights, torch.ones_like(check), 64)
    if len(gradients) != 3 or any(not torch.allclose(g, torch.full_like(g, v)) for g,v in zip(gradients,(.5,0.,4.))):
        raise ValueError('Allocated GroundingDINO extension backward failed')
    torch.cuda.synchronize()


def verify_base_files(project, protocol):
    """Bind all model bytes to the independently frozen historical file pins."""
    revision = protocol.get('base_revision', '')
    files = protocol.get('base_files', {})
    components = {'unet': 'diffusion_pytorch_model.safetensors',
                  'vae': 'diffusion_pytorch_model.safetensors',
                  'text_encoder': 'model.safetensors'}
    if not re.fullmatch(r'[0-9a-f]{40}', revision) or set(files) != set(components):
        raise ValueError('Invalid checkpoint revision or incomplete checkpoint pins')
    root = Path(project).resolve()
    prefix = ('.amodal-cache/huggingface/hub/models--sd2-community--stable-diffusion-2-inpainting/'
              'snapshots/' + revision)
    evidence = {}
    for name, filename in components.items():
        item = files[name]
        relative = f'{prefix}/{name}/{filename}'
        expected = item.get('sha256', '')
        if item.get('path') != relative or not re.fullmatch(r'[0-9a-f]{64}', expected):
            raise ValueError('Invalid checkpoint path or hash: ' + name)
        target = (root/relative).resolve()
        if not target.is_relative_to(root) or not target.is_file() or digest(target) != expected:
            raise ValueError('Independent checkpoint hash mismatch: ' + name)
        evidence[name] = dict(path=relative, file_sha256=expected)
    return evidence


def verify_loaded_base(pipe, protocol):
    verified = verify_base_files(PROJECT, protocol)
    revision = protocol['base_revision']
    from safetensors.torch import load_file
    snapshot = PROJECT/'.amodal-cache/huggingface/hub/models--sd2-community--stable-diffusion-2-inpainting/snapshots'/revision
    evidence = {}
    for name in ('unet', 'vae', 'text_encoder'):
        path = snapshot/name/('model.safetensors' if name == 'text_encoder' else 'diffusion_pytorch_model.safetensors')
        raw = load_file(str(path), device='cpu')
        if name == 'vae':
            for side in ('encoder', 'decoder'):
                for old, new in (('query','to_q'),('key','to_k'),('value','to_v'),('proj_attn','to_out.0')):
                    for suffix in ('weight', 'bias'):
                        a, b = f'{side}.mid_block.attentions.0.{old}.{suffix}', f'{side}.mid_block.attentions.0.{new}.{suffix}'
                        raw[b] = raw.pop(a)
        state = getattr(pipe, name).state_dict()
        assert set(raw) == set(state), name
        h = hashlib.sha256()
        for key, value in state.items():
            cpu = value.detach().cpu()
            assert raw[key].shape == cpu.shape and torch.equal(raw[key].to(cpu.dtype), cpu), (name, key)
            h.update(key.encode())
            h.update(cpu.contiguous().numpy().tobytes())
        evidence[name] = dict(file_sha256=verified[name]['file_sha256'], runtime_tensor_sha256=h.hexdigest(),
                              tensors=len(state), exact_source_cast=True)
        del raw, state
        gc.collect()
    return evidence


def alpha_table(base):
    # Reconstruct the pinned PNDM FP32 coefficients used at every call.
    paths = [name for name in base['upstream_sources'] if name.endswith('/scheduler/scheduler_config.json')]
    if len(paths) != 1:
        raise ValueError('Missing unique pinned scheduler configuration')
    name = paths[0]
    if digest(PROJECT/name) != base['upstream_sources'][name]:
        raise ValueError('Scheduler configuration differs')
    config = read(PROJECT/name)
    n, low, high = (config[key] for key in ('num_train_timesteps', 'beta_start', 'beta_end'))
    if (n != 1000 or config.get('prediction_type', 'epsilon') != 'epsilon'
            or not config['skip_prk_steps'] or config.get('trained_betas') is not None):
        raise ValueError('Expected pinned PNDM configuration')
    if config['beta_schedule'] == 'scaled_linear':
        betas = torch.linspace(low**.5, high**.5, n, dtype=torch.float32)**2
    elif config['beta_schedule'] == 'linear':
        betas = torch.linspace(low, high, n, dtype=torch.float32)
    else:
        raise ValueError('Unrecognized beta schedule')
    return torch.cumprod(1.0 - betas, dim=0)
