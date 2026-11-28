# Benchmark methodology

Native throughput: identical executable per matched pair, pre/post numerical checks, five timing runs per case, 80 W enforced cap, GPU telemetry at 100 ms. Effective sparse FLOPS count dense-equivalent work. Actual median power differs; do not equate equal caps with equal energy.

AI workload: HuggingFaceTB/SmolLM2-135M, revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2, 134515008 parameters, PyTorch 2.9.1+cu128, BF16, batch 4, sequence 512, seed 20261128, AdamW lr 1e-5, 3 warmups and 30 measured training steps, 20 measured forward passes. Synthetic inputs. CPU Turbo OFF temporarily, balanced profile. Reported step time excludes inter-step safety checks. Stock median 11402.8610 training tok/s; unlocked repeat medians 13261.4840, 13133.9094, 13385.1871. Median of unlocked medians 13261.4840. CPU sampled peak 72 C; throttle counter unchanged at 383 across final three rounds. Not a long-duration stress test.

Ollama: Q4_K_M models, 2048 context, five prompts, 128 generated tokens each, 100% GPU offload. No material decoding speedup established. Output hash audit pending.

FP8 promotion: chunk size 16 for tested accumulation patterns. Long constant-pattern diagnostics reached 65536 correctly at 2048 loops after promotion. Original path returned 16384 in this pattern. Do not generalize to arbitrary matrices or all numerical ranges.

Evidence import pending: original scripts, SHA256 manifests, telemetry and summaries from local GPU-Unlock-Lab. No raw logs are included in this preview. Redact paths, UUIDs, credentials and private project data before publishing.
