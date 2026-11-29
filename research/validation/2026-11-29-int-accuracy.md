# INT4/INT8 wrapper validation — 2026-11-29

Author-reported reference-device run at [f646148](https://github.com/0PeterAdel/tensor-unlock-lab/commit/f646148470d233e00bce4f1e5a82e25c0e477b81). Earlier attempts were blocked during preflight, before compilation. A subsequent standalone run completed successfully.

| Precision | Cases | Correct values | Result |
|---|---:|---:|---|
| INT4 | 384 | 49,152/49,152 | PASS |
| INT8 | 384 | 49,152/49,152 | PASS |
| Total | 768 | 98,304/98,304 | PASS |

- Source SHA-256: `f25d795f7ac3db1e95b76339aa4c45285f4cab14cbcd31976bab93ba22819802`.
- Reference Acer PHN16-72, RTX 4060 Laptop (PCI 10de:28e0, SM 8.9).
- Initial CPU 69 C, GPU 49 C, CPU busy 7.17%, 80 W enforced limit, 6,880 MiB free VRAM.
- Wrapper returned phase complete and PASS under its existing sampled safety gates; cumulative throttle counters were nonzero before execution. Raw telemetry and post-run counter readings were not supplied for independent audit.
- This is numerical correctness for the tested cases only, not a throughput comparison, independent replication, or proof of sustained thermal stability. No live recovery or firmware installation was tested.
