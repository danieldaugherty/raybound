# Windows GPU test

On 2026-12-16, Raybound commit `1657efa` passed all eight WebGPU edge-case checks and completed all three demo views on Windows Server 2022 with headless Chrome 159 and an NVIDIA Tesla T4. The Google Compute Engine Spot VM used NVIDIA driver 596.86 in WDDM mode. Chrome reported WebGPU as `enabled_readback` and selected the NVIDIA Turing adapter with `isFallbackAdapter` false.

Each view traced 172,800 rays per method. Both methods had zero false hits, false misses, and disjoint hit brackets on resolved rays. The binary64 reference resolved all 518,400 rays. The maximum absolute distance error across views was 0.000105 world units for the quadratic solver and 0.000104 for the slope baseline.

Timings are medians of seven GPU samples from the headless demo. The full-frame timing spans intersection through Three.js canvas output.

| View | Reference hits | Intersection ms, quadratic / slope | Full frame ms, quadratic / slope | Unresolved, quadratic / slope |
| --- | ---: | ---: | ---: | ---: |
| Front | 36,073 | 0.83 / 12.18 | 1.82 / 12.47 | 0 / 1 |
| Oblique | 31,853 | 1.11 / 26.13 | 1.43 / 26.41 | 0 / 4 |
| Edge | 27,777 | 0.46 / 7.95 | 2.01 / 8.19 | 3 / 9 |

The first Spot VM was preempted during graphics driver installation. A second zone lacked capacity. The successful run used `n1-standard-2` with one Tesla T4 Virtual Workstation GPU in `us-central1-b`. An initial harness run rejected the `enabled_readback` status. The rerun accepted that enabled mode and still required a non-fallback NVIDIA adapter.

The local machine-readable report and serial log are under `output/windows-gpu/`. This run covers one Windows Server, browser, and NVIDIA driver combination.

After the run, the successful VM was deleted along with its boot disk. The Compute Engine inventory for the test project showed zero VMs and zero persistent disks. The test created no Vast.ai rental.
