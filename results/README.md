# Open-World benchmark results

## Shape-Aware compared with PD-MC

[Shape-Aware](../releases/shape-aware/README.md) saved 1,400 outputs and
PD-MC saved 1,394 across the same 2,565 targets. Both saved 1,387 of those
targets. Shape-Aware gained 13 completions and lost seven.

| Metric | PD-MC | Shape-Aware | Relative improvement | Nominal 95% interval |
| --- | ---: | ---: | ---: | ---: |
| CLIP ↑ | 28.159741 | 28.273424 | 0.4037% | 0.0965% to 0.7153% |
| LPIPS ↓ | 0.614408 | 0.605941 | 1.3781% | 0.9410% to 1.8357% |
| VGG feature similarity ↑ | 0.349608 | 0.358861 | 2.6464% | 1.9208% to 3.3919% |
| SSIM ↑ | 0.445624 | 0.452221 | 1.4805% | 0.8450% to 2.1522% |

**The study did not meet its goal.** CLIP coverage cleared the minimum of
1,394, but each appearance metric had to improve by at least 3%. This was
an exploratory comparison after a failed mechanism study. The combined
changes and mixed GPU hardware limit causal conclusions. The recorded
run covered 2,333 targets on Quadro, 116 on L4 and 116 on T4. The study
recorded 58.8086 allocated Slurm GPU-hours and 11.0609 Colab batch
device-hours. These account for different kinds of resource use.

CLIP uses each method's saved outputs. The other metrics count all targets.
Failures receive LPIPS 1, VGG 0 and SSIM 0. Lower LPIPS is better. Nominal
intervals use 5,000 paired bootstrap draws grouped by source image, stratified
by source, with seed 20261110. They are unadjusted for multiple comparisons.

The [2,017 historical unseen targets](../output/shape-aware/unseen.json)
belong to the full cohort. The [paired estimates](../output/shape-aware/comparison.json)
also cover all 321 annotated objects. Full IoU increased from 0.462682
to 0.484486. Hidden IoU increased from 0.259553 to 0.311954 across 230
objects with nonempty hidden truth. These geometry measures are auxiliary.

- [Shape-Aware scores](../output/shape-aware/per_target.csv) and [PD-MC scores](../output/shape-aware/original.csv)
- [Full summary](../output/shape-aware/summary.json), [metric settings](../output/shape-aware/metric_config.json) and [registration fields](../output/shape-aware/registration.json)

## Surface-PMC

In the separate annotated-vocabulary comparison, Surface-PMC saved 1,399
outputs. Its gains over PD-MC were CLIP 1.323%, LPIPS 1.191%, VGG 2.360%
and SSIM 1.384%. Surface-PMC used the same Quadro GPU type and matching references as its control.
Its LPIPS nominal 95% interval is [+0.749%, +1.641%], with +0.801% on the frozen
2,017-target unseen subset. CLIP covers 1,387 shared successes. The original
204-target primary result remains inconclusive. Allocated GPU-hours were
116.406 versus 24.597 (4.733 times the control).

- [Surface full report](../output/surface-annotated-full-review-20261114/REPORT.md)
  and [PDF](../output/surface-annotated-full-review-20261114/REPORT.pdf)
- [All 2,565 paired records](../output/surface-annotated-full-review-20261114/paired-records.csv),
  [audit](../output/surface-annotated-full-review-20261114/audit.json), and
  [study interpretation](../docs/SURFACE_ANNOTATED_FULL_RESULTS_20261114.md)

## Preference study

Among 1,381 targets with all three images, 1,376 could be assessed.
Each comparison contributed one vote, divided equally across tied winners.

| Method | Vote credit | Share |
| --- | ---: | ---: |
| Surface-PMC | 535 | 38.88% |
| Shape-Aware | 461 | 33.50% |
| PD-MC | 380 | 27.62% |

The project team reports that its members judged the images directly.
The [case table](../output/shape-aware/preferences.csv) lists the rater
as `Project team (self-reported)` for all 1,381 cases, including the five
that could not be assessed. The [aggregate record](../output/shape-aware/preference.json)
documents the team's December 30 clarification and the fixed automated
label that the recording software assigned to every row.
No separate ballot export was available to verify reviewer identity.
The team also helped develop the methods, so the comparison describes
internal preferences on shared successes only.

## Publication scope

The [inventory](published-files.json) lists the included evidence. The
Shape-Aware scores, PD-MC scores, unseen IDs, metric configuration and
summary retain their exact original bytes. The comparison includes only
the PD-MC control. Registration and preference records are extracts from
the original exports. All recorded counts and estimates are unchanged.
Model weights, datasets, full-resolution outputs and private study records
remain external. Some historical reports reference these materials.

Run `python scripts/verify_published_results.py` from the repository root
to check the evidence files against the inventory.
