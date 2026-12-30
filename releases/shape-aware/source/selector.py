from functools import wraps
import inspect
import numpy as np
from pathlib import Path
from PIL import Image
from amodal_benchmark.dataset import sha256, write_json
from .prior import (load_prior, original_prior, SEED_SLOTS,
    progressive_seed, project_prior, match_candidate, score_masks, choose)
from .engine import Engine
METHOD = 'shape-aware'


def install_shape_aware(upstream, models, sam_path, package):
    """Select among the eight fixed Shape-Aware candidates."""
    import torch
    if any(getattr(upstream, name, False) for name in ("_shape_aware_installed", "_surface_installed", "_shape_installed")):
        raise ValueError("Install Shape-Aware on an unmodified PD-MC pipeline")
    model = load_prior(package)
    engine = Engine(models[1])
    original_iteration, original_crop = upstream.run_iteration, upstream.crop
    original_mixed, candidate_segment = upstream.run_mixed_context_diffusion, upstream.segment
    mixed_signature = inspect.signature(original_mixed)
    active = None

    @wraps(original_iteration)
    def iteration(query_obj, *args, **kwargs):
        nonlocal active
        if active is not None:
            raise ValueError("Nested Shape-Aware execution")
        active = dict(query=query_obj, crop_rc=None)
        try:
            return original_iteration(query_obj, *args, **kwargs)
        finally:
            active = None

    @wraps(original_crop)
    def crop(*args, **kwargs):
        result = original_crop(*args, **kwargs)
        if active is not None:
            active["crop_rc"] = tuple(int(value) for value in result[1:])
        return result

    @wraps(original_mixed)
    def mixed(*args, **kwargs):
        bound = mixed_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        query = bound.arguments["query_obj"]
        if active is None or active["query"] is not query or active["crop_rc"] is None:
            raise ValueError("Shape-Aware sampler has no matching progressive crop")
        crop_rc = active["crop_rc"]
        r0, r1, c0, c1 = crop_rc
        if (r1-r0, c1-c0) != bound.arguments["sd_occ_mask"].shape:
            raise ValueError("Shape prior and progressive crop frames differ")
        visible = np.asarray(query.init_query_mask_canvas, bool)
        canvas, box, observed, input_support = original_prior(model, query.init_img_canvas, visible)
        if observed is None:
            observed, input_support = np.full((1, 1, 3), 127, np.uint8), np.zeros((1, 1), bool)
        target_seed = torch.initial_seed()
        seeds = [progressive_seed(target_seed, query.iter_id, slot) for slot in SEED_SLOTS]
        pipeline, label = bound.arguments["sd_inpaint_model"], bound.arguments["sd_prompt"]

        @torch.no_grad()
        def sample_pool(**arguments):
            if pipeline is not engine.pipe:
                raise ValueError("Unexpected pipeline")
            folder = Path(query.output_img_dir) / METHOD / f"iteration-{query.iter_id:02d}"
            engine.prepare(query, bound, arguments, canvas, visible, crop_rc, folder)
            images, masks = [], []
            for index, seed in enumerate(seeds):
                result = engine.render(arguments, seed, index)
                if len(result.images) != 1:
                    raise ValueError("Shape-Aware expects one image per seed")
                image = result.images[0].convert("RGB")
                if index == 0:
                    first, size = result, image.size
                    prior, support = project_prior(canvas.astype(np.float32), visible, crop_rc, size)
                elif image.size != size:
                    raise ValueError("Candidate frames differ")
                _, instances, _, _ = candidate_segment(models[0], upstream.run_sam, str(sam_path), image,
                    upstream.transform_image(image), [label])
                images.append(np.array(image))
                masks.append(match_candidate(instances, support))
            scores = score_masks(prior, masks)
            index, fallback = choose(scores)
            folder = Path(query.output_img_dir) / METHOD / f"iteration-{query.iter_id:02d}"
            write_json(folder / "trajectory.json", engine.log)
            Image.fromarray(observed).save(folder / "observed-input.png")
            Image.fromarray(input_support.astype(np.uint8)*255).save(folder / "input-visible.png")
            np.save(folder / "prior.npy", prior, allow_pickle=False)
            Image.fromarray(np.rint(prior*255).astype(np.uint8)).save(folder / "prior.png")
            Image.fromarray(support.astype(np.uint8)*255).save(folder / "visible.png")
            for slot, (image, mask) in enumerate(zip(images, masks)):
                Image.fromarray(image).save(folder / f"candidate-{slot}.png")
                Image.fromarray(mask.astype(np.uint8)*255).save(folder / f"mask-{slot}.png")
            first.images[0] = Image.fromarray(images[index])
            first.images[0].save(folder / "selected.png")
            write_json(folder / "decision.json", dict(schema=2, method=METHOD, logit_bias=-2., iteration=int(query.iter_id),
                crop_rc=crop_rc, prior_box_xyxy=box, target_seed=target_seed, seed_slots=list(SEED_SLOTS),
                seeds=seeds, scores=scores, index=index, fallback=fallback, inference_truth_access=False,
                rgb_correction=True, trajectory=sha256(folder / "trajectory.json"), artifacts={p.name: sha256(p) for p in sorted(folder.iterdir())
                                                 if p.suffix in (".png", ".npy", ".npz")}))
            query.benchmark_diagnostics.setdefault("shape_aware_iterations", []).append(dict(
                index=index, fallback=fallback, decision_sha256=sha256(folder / "decision.json")))
            return first

        bound.arguments["sd_inpaint_model"] = sample_pool
        return original_mixed(*bound.args, **bound.kwargs)

    upstream.run_iteration, upstream.crop = iteration, crop
    upstream.run_mixed_context_diffusion = mixed
    upstream._shape_aware_installed = True
