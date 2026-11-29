# Experimental benchmark execution

The reference execution profile is deliberately restricted to the Acer PHN16-72, RTX 4060 Laptop (10de:28e0, SM 8.9), one NVIDIA GPU, Linux, balanced profile, 80 W cap, inactive Dynamic Boost, AC connected and battery >=60%. Even another unit of this model is not independently validated. Other GPUs can use the read-only doctor command.

```bash
python3 tensorctl benchmark
python3 tensorctl benchmark tensor-probe --run --out results/probe-01
python3 tensorctl benchmark gemm --run --out results/gemm-01
python3 tensorctl benchmark memory --run --out results/memory-01
python3 tensorctl benchmark fp8-accuracy --run --out results/fp8-01
python3 tensorctl benchmark int-accuracy --run --out results/int-01
```

Use a new output directory each time. Python workloads need an existing CUDA-enabled PyTorch environment; native workloads require nvcc with SM 8.9 support. No dependency installation, power adjustment or boot modification occurs. Original file hashes are verified before execution. The CLI checks GPU and CPU temperatures, power supply and cap during execution, with a 90-second deadline per child and a process-group stop on failure. Initial CPU/GPU must be below 75/65 C and sampled abort limits are 90/85 C. Sensor polling and termination are best effort, not hardware protection. Stop immediately if the keyboard sticks, cooling fails or the system becomes unstable. Do not run concurrent GPU workloads. 

Logs, telemetry and summary.json remain local. Native verification uses the original program's numerical verdict; GEMM finite outputs are not a full accuracy test. The tensor-probe and promoted FP8 accuracy wrappers passed reference-device runs; integer accuracy initially stopped at preflight, then passed 49,152/49,152 values per precision (INT4 and INT8) in a separate run. GEMM passed a subsequent run with CPU Turbo temporarily disabled by the operator after an earlier CPU thermal stop at 92 C. See [GEMM validation](../research/validation/2026-11-29-gemm.md). Memory subsequently passed copy verification at all four tested sizes, with operator-managed temporary Turbo disable and confirmed restoration. See [memory validation](../research/validation/2026-11-29-memory.md). See [integer validation](../research/validation/2026-11-29-int-accuracy.md). See [validation record](../research/validation/2026-11-29-tensor-probe.md). The historical scripts remain separate, particularly those that change system services. This tool does not unlock hardware or install firmware.

## Read-only readiness check and automatic cooldown

Run `python3 tensorctl preflight` to check readiness without compiling or running GPU code. `--cooldown 120` opts into a bounded wait for three consecutive acceptable samples (CPU <=70 C, GPU <65 C, aggregate CPU busy <=20%). Without a wait, one readiness sample is required. The benchmark command accepts the same option and rechecks readiness after native compilation. An existing cumulative throttle count is not a failure, but any counter change during a run stops validation. The report records the failing phase; preflight and post-build thermal/load stops are BLOCKED, not numerical failures. No automatic process suspension, power changes or Turbo changes occur. These checks are sampled and cannot replace hardware protection. Do not run GPU workloads until cooling is stable; the revised runner has completed the integer accuracy, GEMM and memory wrappers on the reference device; broader hardware validation remains pending.

The additional `bf16-training` case reproduces the archived SmolLM2-135M BF16 synthetic-input experiment with the stricter training gates documented in [optimization](OPTIMIZATION.md). It runs only after explicit `--run` consent, uses the existing 90-second child deadline and sampled monitoring, and checks the historical script's nested summary and trials. No model download or system changes. The BF16 training wrapper passed a reference-device run; see [BF16 validation](../research/validation/2026-11-29-bf16-training.md). All six historical wrappers now have author-reported successful reference-device runs, not independent replication.
