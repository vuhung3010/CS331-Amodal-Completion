#!/usr/bin/env python3
"""Render the verified one-GPU speed measurements as a standalone HTML chart."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.study / "independent-verification-fast.json").read_bytes())
    if not result["verified"]:
        raise ValueError("Only render independently verified results")
    component, full = result["component"], result["end_to_end"]
    plots = []
    for label, values in (("Complete inference case", full), ("SAM segmentation test", component)):
        before, after = values["original_seconds"], values["cached_seconds"]
        plots.append(f'''<section class="plot" aria-label="{label}: {before:.1f} seconds originally, {after:.1f} seconds optimized">
          <div class="plot-title"><strong>{label}</strong><span>{before/after:.2f}× faster</span></div>
          <div class="row"><span>Original</span><div class="track"><div class="bar original" style="width:100%"></div></div><b>{before:.1f}s</b></div>
          <div class="row"><span>Optimized</span><div class="track"><div class="bar optimized" style="width:{100*after/before:.3f}%"></div></div><b>{after:.1f}s</b></div>
        </section>''')
    html = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Verified training-free inference speed</title><style>
body{margin:0;font-family:var(--font-sans,system-ui);color:var(--foreground);line-height:1.5}
.context{margin:0 0 14px;color:var(--muted-foreground)}
.plot{margin:0 0 22px}.plot-title{display:flex;justify-content:space-between;gap:12px;margin-bottom:10px}
.plot-title span{color:var(--primary);font-weight:650}
.row{display:grid;grid-template-columns:82px minmax(60px,1fr) 65px;gap:10px;align-items:center;margin:9px 0;font-size:14px}
.row b{text-align:right;font-variant-numeric:tabular-nums}.track{height:25px}.bar{height:25px;border-radius:4px}
.original{background:var(--chart-2)}.optimized{background:var(--chart-1)}
.proof{background:var(--secondary);padding:14px 16px;border-radius:var(--radius,8px);font-size:14px}
.note{font-size:12px;color:var(--muted-foreground);margin:12px 0 0}
@media(max-width:420px){.row{grid-template-columns:68px minmax(40px,1fr) 58px;gap:7px;font-size:13px}.plot-title{font-size:14px}}
</style></head><body>
<p class="context">One Quadro RTX 6000 · frozen weights · no training · lower times are better</p>
''' + "\n".join(plots) + f'''
<div class="proof"><strong>{full['percent_time_saved']:.1f}% less time for the complete case.</strong><br>
{full['candidates']} candidates across {full['iterations']} iterations; all {full['identical_artifacts']} saved target files match byte for byte.</div>
<p class="note">One predeclared timing target, one trial per version. Complete-case times include startup. This does not establish a sub-day runtime for all 2,565 targets or a quality improvement.</p>
</body></html>'''
    (args.study / "speed-comparison.html").write_text(html, encoding="utf8")
    print(args.study / "speed-comparison.html")


if __name__ == "__main__":
    main()
