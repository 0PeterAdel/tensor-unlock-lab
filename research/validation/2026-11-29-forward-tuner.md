# Forward microbatch tuner — initial reference validation

Author-reported run at [b5f65b8](https://github.com/0PeterAdel/tensor-unlock-lab/commit/b5f65b85b0733688eb8654e15c0df40c50d7dde3). Local CPU tests 102/102 passed and [CI](https://github.com/0PeterAdel/tensor-unlock-lab/actions/runs/46273991951) succeeded. Initial preflight attempt was blocked by CPU load; a subsequent standalone run returned PASS.

Source SHA-256: a1d69b324c191e8e65d3108681105f1d816dba6752885d80072911092b4034c3
Candidate report SHA-256: e1a23d6fe7db340a0e7521aca4c4a176d80c4d05e644e0abcd427a59cf61188a

Initial CPU 69 C, GPU 52 C, CPU busy 2.63%, 80 W cap, 6971 MiB free VRAM. CPU Turbo manually disabled. Five wall-time samples per candidate, fixed four sequences of 512 tokens.

| Microbatch | Median wall tok/s | Peak allocated MiB | Combined numerical criterion |
|---|---:|---:|---|
| 1 | 22606.31 | 848.27 | FAIL |
| 2 | 42675.24 | 897.96 | FAIL |
| 4 | 53114.12 | 997.71 | PASS |

Selected 4, gain vs batch-4 baseline 0%. No settings applied. The combined criterion does not isolate logit tolerance and top-1 disagreement; this is not evidence of faulty hardware. The batch-4 reference is itself BF16, not independent ground truth. No training, decode, quality or general speedup claim. Raw telemetry and full candidate metadata were not independently audited. Follow-up diagnostics retain the original strict criterion.

## Schema 2 numerical diagnostics

Author transcript at [ac30a09](https://github.com/0PeterAdel/tensor-unlock-lab/commit/ac30a0918e93c87fc64da012a17cbbb97e825ff0), 107/107 local tests, 40-file CLI upgrade, [CI PASS](https://github.com/0PeterAdel/tensor-unlock-lab/actions/runs/46274944558). Source SHA-256 d3e209b6b48c444732dd25e3b353d7bee899c411a52728af590ccf7400dff982; candidate report SHA-256 fa6ff078d0a1f16e43a225f2d5254d8e1147f243d36acdbe82c7a33749f07107. CPU 69 C, GPU 49 C, CPU busy 9.21%, 80 W cap, free VRAM 6938 MiB.

| Microbatch | Wall tok/s | Out of tolerance | Top-1 mismatches | Max abs error | Mean abs error |
|---|---:|---:|---:|---:|---:|
| 1 | 22399.13 | 539662 | 105 | 3.625 | 0.0648599961 |
| 2 | 42974.60 | 504486 | 115 | 3.4375 | 0.0652198225 |
| 4 | 52050.94 | 0 | 0 | 0 | 0 |

100,663,296 logits and 2,048 positions per arm; all finite. Batch 4 retained, no gain over baseline. No causal attribution to unlock, hardware fault, or model quality; the reference is BF16 batch 4. FP32 reference audit is a separate follow-up.
