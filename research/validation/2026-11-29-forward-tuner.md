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
