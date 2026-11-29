# Adaptive workflow — reference device evidence

2026-11-29, author device, commit `95b5655f9f2b37e35b655071ee852999d23f94cb`. Executed through the owner's FreeMCP connection, exit 0, duration 6.411 s. Verified the saved summary and profile hashes using a separate read-only command.

- GPU: RTX 4060 Laptop, PCI 10de:28e0, SM 8.9, 8188 MiB total, measured 80 W cap, driver 615.78.08.
- Host: Acer Predator PHN16-72, Linux 7.2.8-9-omarchy, PyTorch 2.9.1+cu128, CUDA runtime 12.8. Unlock target configured; Turbo enabled.
- Initial discovery: CPU 65 C, GPU 46 C, free VRAM 6764 MiB, GPU busy 3%, available RAM 4805 MiB. AC connected.
- Protocol: integer-valued synthetic GEMM, seed 42, sizes 256/512/1024/2048, FP32/FP16/BF16/TF32, five wall-time samples per combination. 16/16 finite and exact-match flags true; 80 measured samples.

| Size | FP32 | FP16 | BF16 | TF32 | Selected | Gain vs FP32 |
|---:|---:|---:|---:|---:|---|---:|
| 256 | 1.4752 | 1.5469 | 1.7522 | 1.6463 | BF16 | 18.77% |
| 512 | 4.4273 | 9.7436 | 9.4324 | 6.9518 | FP16 | 120.08% |
| 1024 | 6.8486 | 26.7613 | 29.3922 | 16.5817 | BF16 | 329.17% |
| 2048 | 8.0867 | 45.3250 | 45.0368 | 22.9039 | FP16 | 460.49% |

Median wall TFLOPS; gain is relative to same-size FP32 on the already configured device, not unlock acceleration. Fixed-order short pilot, no significance, general accuracy, native instruction or sustained throughput claim. The reported gains must not be extrapolated to training or inference.

SHA-256:
- Benchmark summary: `06f443f41e81aa4b9a9fe3ff73aba44907d737b0f3c08f6e6f0b982cb2351612`
- Exported profile: `4df604769c691f9c518ba53e8b04169ac4f1936f0e2d5aed0f7d356aa4d243c7`
- Worker output: `f045548ef8df6a51b35df036ef2124ec05c658bfc34b5f5123f63a6f2cf5469a`
- Portable source: `5e627c368f4b104973a7fa90ac5ebb3bbbccb8a60221fe7ed593db9ccd26cd35`

No settings changed, no new unlock installed. Raw evidence remains private on the author device; this is a redacted record, not independent replication. CI: https://github.com/0PeterAdel/tensor-unlock-lab/actions/runs/46284806585.
