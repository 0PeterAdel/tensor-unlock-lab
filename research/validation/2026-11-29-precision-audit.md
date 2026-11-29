# FP32 reference precision audit — 2026-11-29

Author transcript at [7b7e966](https://github.com/0PeterAdel/tensor-unlock-lab/commit/7b7e966d94795cc9b95918e2958d4196dfe36361): 111/111 local tests and [CI PASS](https://github.com/0PeterAdel/tensor-unlock-lab/actions/runs/46275801711). Audit complete, mode unlocked, source SHA-256 a0b3d97efd2bf2d8ea8ad4cee6626a32e75174f03daa1b49b8ed1eea16e841ab, candidate SHA-256 5e33710bc76fcdf9abb2ba97e49cc9ac5877f615afde54f23df48cc8f8b2ad62. Input SHA-256 2639fefcad7a787f3b6d0151cdf359c14714f5431aec1776e32e2bae5771d5c8. Model SmolLM2-135M revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2, torch 2.9.1+cu128, CUDA 12.8, seed 20261128, four sequences length 512, TF32 disabled for FP32 reference, rtol .01 and atol .125. Initial CPU 69 C, GPU 50 C, CPU busy 3.75%, cap 80 W, free VRAM 6810 MiB.

| Precision | Batch | Outside tolerance | Top-1 mismatches | Max abs error | Mean abs error |
|---|---:|---:|---:|---:|---:|
| FP32 | 1 | 0 | 0 | 0.0002212524 | 0.00000678538 |
| FP32 | 2 | 0 | 0 | 0 | 0 |
| FP32 | 4 | 0 | 0 | 0 | 0 |
| BF16 | 1 | 168105 | 153 | 1.8959827 | 0.0604051 |
| BF16 | 2 | 155315 | 152 | 1.6939602 | 0.0626909 |
| BF16 | 4 | 192173 | 141 | 2.0279961 | 0.0603545 |

All 100,663,296 logits per arm finite; 2,048 positions per arm. FP32 batch 2 and 4 output digest identical (71e284aad0ed74df2bbf0a63f3401470f8ff1826afa93d94e53f9440e99e53ac). Audit PASS denotes completion, not BF16 numerical agreement. These are synthetic inputs and a same-device FP32 reference, not model quality ground truth. Cannot attribute discrepancies to unlock without matched stock evidence. Raw telemetry and logits not independently audited. No settings applied by tool.
