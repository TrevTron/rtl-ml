# QEX Figure Editorial Policy

## Current package

The figure package is intentionally spectrogram-centric:

- Figures 1-8 are the original V2 spectrogram/waterfall evidence.
- Figure 9 is the complete V2 holdout confusion matrix.
- Figure 10 is one authorized CrowView receive-setup photograph showing the
  actual IndieDroid Nova, RTL-SDR Blog V4, antenna, cabling, and later prototype
  interface. Its caption explicitly says that the interface is not evidence for
  the V2 accuracy result.

The hardware-chain diagram remains under `figures/optional/` as an alternate,
not an eleventh primary figure. No unrelated CrowView photographs are included.

## Scientific-image boundary

Do not use generative image editing on spectrograms, confusion matrices, plots,
or other evidence-bearing graphics. Generative editing can invent or move
signal structure. Acceptable improvements are deterministic:

- regenerate plots from the underlying data;
- increase raster dimensions and set correct print-resolution metadata;
- improve typography, axis labels, legends, line weights, and color contrast;
- remove transparent backgrounds without changing plotted values;
- provide vector PDF companions for line art.

## Photograph treatment

Two generative cleanup trials were inspected and rejected because one changed a
visible frequency readout and the other reinterpreted parts of the receiver
enclosure and displays. Neither is copied into this repository or figure
package.

The supplied Figure 10 is derived from the original photo with deterministic
crop, exposure, white balance, contrast, color, sharpness, resampling, and
300-DPI metadata adjustments only. No content-aware fill, object replacement,
screen redraw, synthetic background, or relabeling is permitted. The original
photo remains unchanged outside the worktree.
