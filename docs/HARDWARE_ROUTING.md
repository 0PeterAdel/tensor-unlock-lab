# Adaptive hardware routing

One CLI, several evidence-scoped routes. Install or upgrade prints a fresh read-only plan; refresh with:

    tensorctl hardware-plan
    # From source without installing:
    python3 lab_hardware.py

Observed OS, kernel, CPU architecture/count, system model, available RAM, CPU temperature when available, AC/battery state, CPU Turbo state where available, NVIDIA inventory, VRAM, current power limit, GPU utilization, driver and compute capability. PyTorch discovery uses import metadata only; it does not confirm a CUDA runtime or load PyTorch. Unknown/missing data cannot grant GPU execution. No downloads, system settings or firmware modifications. Review output before sharing.

| Route | Meaning |
|---|---|
| reference-preflight | Known reference identity and observed 80 W cap; suggests original preflight, which remains authoritative |
| community-smoke | Recognized architecture and basic idle/environment conditions; optional tiny CUDA smoke, with independent execution checks |
| inventory-only | GPUs detected but execution not appropriate yet (Windows, multi-GPU, missing sensors/dependencies, unknown architecture or resource/power blockers) |
| offline-only | No usable NVIDIA inventory; CLI/report tools remain available |

Architecture profiles are derived from compute capability, not marketing name. Ampere SM 8.6 includes RTX 3050 and 3060 variants; FP8 is excluded from their candidate list. Candidate precision is architecture information, not proof of installed kernel support. Volta/Turing/Ampere/Ada/Hopper/Blackwell recognized families; unknown capability is inventory-only. No arbitrary power-limit values or model-specific thermal thresholds are guessed. Existing PHN16-72 benchmarks remain unchanged and cannot run on a new route.

The installer prints, rather than persists, a plan so no cached capability becomes stale authorization. It never auto-executes the recommended command. A changed driver/device/resource state requires fresh discovery and independent runtime gates. Next: verified portable benchmark implementations by architecture, validated per configuration using independent reports.

For community candidates who have passed the tiny smoke, an optional separately guarded portable GEMM pilot is implemented; see [portable benchmark](PORTABLE_BENCHMARK.md). It does not replace the reference runners or validate unlock support.
