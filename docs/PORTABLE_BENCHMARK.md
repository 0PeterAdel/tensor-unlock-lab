# Portable GEMM pilot

Experimental, separate from historical reference-only runners. Start with hardware-plan and community-smoke; do not bypass blockers.

    tensorctl portable-benchmark --run --out NEW_DIRECTORY
    tensorctl export-profile --report-file NEW_DIRECTORY/summary.json

Use existing CUDA PyTorch in the interpreter running the CLI (from source: python tensorctl ...). No dependency installation, firmware, driver, power or security changes. Non-root Linux, exactly one NVIDIA GPU, known architecture, AC/desktop power, reliable CPU/GPU sensors, at least 2048 MiB free VRAM and 4096 MiB available RAM, initial CPU load <=20%. Initial CPU <70 C, GPU <60 C; running CPU <85 C, GPU <75 C. Current observed power cap and device identity must remain unchanged. Parent polls, with a 45-second workload deadline; polling is not a hardware interlock. Do not run concurrent workloads or change system settings.

Free VRAM tiers: 2048–3071 MiB -> 256/512 matrices; 3072–6143 -> add 1024; 6144+ -> add 2048. Conservative bounded pilot, not memory capacity maximization. FP32 and FP16 for recognized architectures; BF16 and TF32 requested when architecture candidates permit. BF16 requires native support reported by runtime. TF32 requested math mode does not establish actual Tensor Core dispatch. FP8 and integer native kernels remain out of scope. Five synchronized wall samples per size/precision; exact integer-valued products against CPU FP32 reference rounded to the output dtype. All sampled outputs checked. These simple patterns do not validate general numerical accuracy. Candidate order fixed, no significance claims.

Reports are private local files. Export recomputes recommendations and checks the same source hash and recorded protocol; it does not authenticate report authorship. Select fastest passing precision for each same-size matrix only if at least 3% faster than FP32; otherwise retain FP32. Report recommendations are not model, training, batch or universal precision guidance. No profile is automatically applied. Do not treat a PASS as hardware certification or unlock speedup. Independent device reports and stronger workloads are still required.
The unified `auto` command combines planning, portable execution and export in one explicit workflow. Standalone commands remain available for research and debugging.
