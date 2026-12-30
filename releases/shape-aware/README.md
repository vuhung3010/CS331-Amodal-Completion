# Shape-Aware

Shape-Aware estimates the silhouette of a partly hidden object and uses
that estimate twice. It changes how the model fills missing pixels and
then chooses which of eight completions best fits the predicted shape.

## How an image is completed

1. The [foreground predictor](source/prior.py) uses a ResNet34 U-Net.
   For the original and reflected crops, it subtracts two from each logit
   before applying the sigmoid. It restores measured visible pixels to
   probability one and averages the two aligned probability maps in FP64.
2. The [crop registration](source/frames.py) holds the original RGB and
   visible support fixed. Only the query passed to PD-MC changes as the
   object grows beyond its original bounds.
3. [Spatial guidance](source/spatial.py) modifies the conditional prediction
   on the first 36 of 51 denoiser calls. Each 8 × 8 block receives the mean
   of the repair mask times predicted background probability. Any block
   touching a measured visible pixel receives zero weight.
4. The [decoder](source/terminal_rgb.py) takes four final latent updates
   to improve visible RGB agreement while penalizing drift in the repair area.
5. The [selector](source/selector.py) scores the eight masks using a separate
   FP32 projection of the prior. Expected IoU divides expected intersection
   by expected union. The highest eligible score wins. Ties keep the first
   maximum, and the first candidate is used if all masks are empty.

## Fitted guidance

For conditional prediction C, unconditional prediction U and spatial weight q,
the edited prediction is **C − k(t) q (C − U)**. With x = (981 − t) / 680,
the strength is k(t) = (1 − x)² θ₀ + 2x(1 − x) θ₁ + x² θ₂.

The fit used 356 training sources and 21 validation sources. The earliest
eligible minimum was **training step 1,200**. The [fit history](../../output/shape-aware/fit.csv) and [32 validation pairs](../../output/shape-aware/validation.csv)
record the selection and visible reconstruction check.
The [three coefficients](source/theta.npy)
and [schedule](source/weights.json) are the exact files used in the recorded
run. They define a single method. The fit did not change the base denoiser.

## Evidence and limits

[Benchmark results](../../results/README.md) cover all 2,565 targets.
The mechanism study failed eight checks. The subsequent full comparison
was exploratory. No appearance metric reached the required 3% gain.

The [manifest](current.json) binds the source files, fitted parameters and
evidence. Use the following command from the repository root to verify them.

```bash
python scripts/verify_published_results.py
```

## Reference source

Start at [install_shape_aware](source/selector.py). It wraps PD-MC's
iteration, cropping and sampling functions and uses the [engine](source/engine.py)
to render each seed. The [source](source/) contains only the fitted path,
with package-relative imports and a project-relative model cache.
The predictor loader checks hashes of the [external predictor files](source/prior-files.json)
in place of the study's full admission procedure. The loader retains the Quadro
worker checks. It does not include the separate batch runners for L4 and T4.
This extraction is for inspection. It has no standalone benchmark command.

The benchmark used a separately frozen runtime. Reproducing it also requires
the data, base models, predictor checkpoint, reference masks, native extensions
and original execution environment. The verification command checks file
integrity without generating images.
