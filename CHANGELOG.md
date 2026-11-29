# Changelog

## 0.1.0-alpha.1 — Community Preview

First versioned source preview of Tensor Unlock Lab.

### Added
- Read-only NVIDIA inventory, architecture-based precision candidates and adaptive installation planning.
- Portable community smoke and bounded GEMM benchmark, with measured resource checks and opt-in execution.
- Unified `tensorctl auto` workflow for discovery, synthetic GEMM testing and report-derived profile export.
- Historical reference-device benchmarks, offline comparison, precision audit, and experimental forward/training microbatch tuners.
- User-local CLI installation, upgrade, removal, private configuration/boot evidence verification and isolated recovery rehearsals.
- Community compatibility report forms and dedicated RTX 3050/3060 validation issues.
- CLI and installer version reporting.

### Validation
- Previous commit 95b5655: 157 CPU tests passed locally and in GitHub CI (Python 3.11/3.12).
- One RTX 4060 Laptop reference device completed the adaptive GEMM workflow: 16 size/precision combinations, five measured samples each, all reported exact and finite.
- See [adaptive evidence](research/validation/2026-11-29-adaptive-auto.md) and [release gates](docs/RELEASE_GATES.md).

### Limitations
- Experimental source release, not a stable or universal GPU unlock installer.
- No firmware, driver, power, security or boot settings changed by the installer or adaptive workflow.
- Independent RTX 3050/3060 and other GPU validation pending. Windows inventory only; Linux installer and workload gates apply.
- Training tuner hardware validation and live recovery execution pending.
- Synthetic precision gains are relative to FP32 in the same run, not stock-versus-unlocked gains or AI quality claims.
- The original unlock mechanism belongs to Zagitta/gpu-unlock; see NOTICE. No upstream firmware or binaries bundled.
