# Raybound on Apple M1 Pro

On December 17, 2026, each browser ran the 326-particle demo on macOS 26.5 at 480 × 360. Each bar shows the median of seven GPU timestamp measurements after warm-up. Frame time runs from intersection through Three.js canvas output, excluding CPU preparation, uploads and hit readback. Speedups divide slope-only time by quadratic time within each view, then take the median of the three ratios.

Both methods had zero false hits, false misses and disjoint brackets among resolved rays in every browser. Per browser, quadratic left 4 of 518,400 rays unresolved and slope-only left 14. Slope-only had lower RMS distance error. [Raw measurements](macos-gpu-results.json) list quadratic first and slope-only second.

## Chrome 159

![Chrome 159 performance](diagrams/macos-chrome-performance.svg)

[Overview PNG](diagrams/macos-chrome-performance.png) · [Intersections](diagrams/macos-chrome-intersection.png) · [GPU frames](diagrams/macos-chrome-gpu-frame.png)

## Firefox 162

![Firefox 162 performance](diagrams/macos-firefox-performance.svg)

[Overview PNG](diagrams/macos-firefox-performance.png) · [Intersections](diagrams/macos-firefox-intersection.png) · [GPU frames](diagrams/macos-firefox-gpu-frame.png)

## Safari 26.5

![Safari 26.5 performance](diagrams/macos-safari-performance.svg)

[Overview PNG](diagrams/macos-safari-performance.png) · [Intersections](diagrams/macos-safari-intersection.png) · [GPU frames](diagrams/macos-safari-gpu-frame.png)
