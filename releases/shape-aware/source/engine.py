"""Scoped progressive controller. The caller owns all random seeds."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
import torch
from .frames import digest, register, validate_query
from .observed_gate import fractions
from .observer import observe_pipeline, rng_record, tensor_record
from .processor import intervene
from .spatial import project, sample_native, require
from .terminal_rgb import Decoder, Terminal
from .check_model import verify_loaded_base, check_extension, alpha_table

HERE = Path(__file__).resolve().parent
POLICY = json.loads((HERE / 'weights.json').read_bytes())
BASE = json.loads((HERE / 'base.json').read_bytes())


class Engine:
    def __init__(self, pipe):
        self.pipe = pipe
        pipe.set_progress_bar_config(disable=True)
        for module in (pipe.unet, pipe.vae, pipe.text_encoder):
            module.eval().requires_grad_(False)
        check_extension()
        casts = verify_loaded_base(pipe, BASE)
        require(casts == POLICY['exact_casts'], 'Model cast differs')
        self.alpha = alpha_table(BASE)
        require(torch.equal(self.alpha, pipe.scheduler.alphas_cumprod.cpu()), 'Alpha mismatch')
        self.decoder = Decoder(pipe.vae)
        state = dict(scale=self.decoder.scale, cast=self.decoder.cast, source=casts['vae'])
        require(hashlib.sha256(json.dumps(state, indent=2).encode()).hexdigest() == POLICY['decoder_sha256'],
                'Decoder cast mismatch')
        self.theta = torch.from_numpy(np.load(HERE / 'theta.npy', allow_pickle=False)).cuda()
        require(self.theta.tolist() == POLICY['selected']['theta'] and POLICY['selected']['selected_step'] == 1200,
                'Unexpected treatment')
        print('READY FFT, extension, exact SD2 casts, FP32 decoder, Shape-Aware', flush=True)

    def prepare(self, query, bound, arguments, canvas, visible, bounds, folder):
        current, dilated = validate_query(query, bound.arguments, bounds)
        require(np.array_equal(np.asarray(arguments['query_mask_image']) > 0, current > 0) and
                np.array_equal(np.asarray(arguments['mask_image']) > 0, dilated > 0), 'PMC inputs differ')
        require(arguments['mixed_context_timestep'] == 35 and arguments['mixed_context'], 'Wrong PMC')
        rgb = np.asarray(query.init_img_canvas, dtype=np.uint8)
        identity = [digest(rgb), digest(visible)]
        if query.iter_id == 0:
            query._spatial_identity = identity
        require(identity == query._spatial_identity, 'Original changed')
        y, v = register(rgb, visible, bounds)
        p = sample_native(canvas, visible, bounds, v)
        full = self.pipe.mask_processor.preprocess(arguments['mask_image'], height=512, width=512).float()
        original = torch.from_numpy(v)[None,None]
        repair, area, frac = fractions(original, full.cpu())
        q, a = project(p, v, full[0,0].cpu().numpy().astype(bool))
        require(np.array_equal(a, area[0,0].numpy()), 'Area differs')
        self.q = torch.from_numpy(q)[None,None].cuda()
        self.inputs = (torch.from_numpy(y).permute(2,0,1)[None].cuda(), original.cuda(), repair.cuda(), frac.cuda())
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=False)
        Image.fromarray(y).save(folder/'original.png')
        Image.fromarray(v).save(folder/'measured.png')
        arguments['query_mask_image'].save(folder/'query.png')
        arguments['mask_image'].save(folder/'dilated.png')
        np.savez_compressed(folder/'control.npz', p=p, repair=full[0,0].cpu().numpy().astype(bool), q=q)
        self.slots = []
        self.log = dict(original=identity, bounds=bounds, original_support=int(v.sum()), current=digest(current),
                        current_support=int(current.sum()), native_fp64=digest(p), q=digest(q), slots=self.slots)

    def render(self, arguments, seed, slot):
        pipe = self.pipe
        generator = torch.Generator(device='cuda').manual_seed(seed)
        terminal = Terminal(pipe, self.decoder, generator, *self.inputs)
        row = dict(slot=slot, seed=seed, rng_before=rng_record(), explicit_before=tensor_record(generator.get_state()))
        with torch.no_grad(), intervene(pipe, self.theta, self.q) as edits, observe_pipeline(pipe, terminal=terminal) as traj:
            result = pipe(**dict(arguments, generator=generator))
        raw = terminal.paired_decode()
        raw.save(self.folder/f'raw-{slot}.png')
        require(len(traj['steps']) == 51 and len(edits) == 51 and sum(x['enabled'] for x in edits) == 36 and
                terminal.log['executed'] and len(terminal.log['steps']) == 4 and
                torch.equal(self.alpha, pipe.scheduler.alphas_cumprod.cpu()), 'Trajectory differs')
        row.update(rng_after=rng_record(), explicit_after=tensor_record(generator.get_state()),
                   edits=edits, terminal=terminal.log, decoded=traj['decoded_rgb'])
        self.slots.append(row)
        print('Shape-Aware', self.folder.parent.parent.name, self.folder.name, slot, sum(x['changed'] for x in edits), flush=True)
        return result
