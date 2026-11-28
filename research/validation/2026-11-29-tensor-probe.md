# Reference-device CLI validation — 2026-11-29

Evidence: author-supplied terminal transcript. Wrapper revision [03c47f1](https://github.com/0PeterAdel/tensor-unlock-lab/commit/03c47f17d55ab3b76ce6d68f219b86a95812d2dc). Original probe SHA-256: `7ca01b671322e1451cd9b94455762f260082981f39658f5dde22cdef1d32683d`.

## Preflight

| Field | Value |
|---|---|
| System | Predator PHN16-72 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| PCI device ID | 0x28E010DE |
| Compute capability | 8.9 |
| L2 | 33,554,432 bytes |
| Initial CPU | 67 C |
| Initial GPU | 48 C |
| Initial available VRAM | 6,967 MiB |
| Enforced power limit | 80 W |
| Power profile | balanced |

A prior attempt stopped with "Balanced profile required" before the workload ran. The author selected balanced temporarily and reran the same command. The subsequent summary reported PASS.

## Numerical result

| Operation | Correct | Expected |
|---|---:|---:|
| FP8 E4M3 x E4M3 | 128/128 | 32 |
| FP8 E4M3 x E5M2 | 128/128 | 32 |
| FP8 E5M2 x E4M3 | 128/128 | 32 |
| FP8 E5M2 x E5M2 | 128/128 | 32 |
| INT4 x INT4 | 128/128 | 64 |
| INT8 x INT8 | 128/128 | 32 |

Total: 768/768 checks. Native probe: PASS. Local CPU-only tests: 23/23. GitHub [CPU-only CI](https://github.com/0PeterAdel/tensor-unlock-lab/actions/runs/46194819386): success.

This is a single author-reported functional run of a small native probe, not a throughput benchmark or an independent reproduction. The full telemetry and compiler log have not been supplied for review. The remaining four wrappers, installation, recovery and long-duration stability are not validated by this record.
