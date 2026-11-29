<div align="center">

<img src="assets/banner.svg" alt="Tensor Unlock Lab — independent GPU research, measured gains on RTX 4060 Laptop" width="100%"/>

# Tensor Unlock Lab

### Beyond GPU Unlock — performance, precision, and reproducibility.

[![CI](https://github.com/0PeterAdel/tensor-unlock-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/0PeterAdel/tensor-unlock-lab/actions/workflows/ci.yml)
[![Stars](https://img.shields.io/github/stars/0PeterAdel/tensor-unlock-lab?style=flat&color=76b900)](https://github.com/0PeterAdel/tensor-unlock-lab/stargazers)
[![Forks](https://img.shields.io/github/forks/0PeterAdel/tensor-unlock-lab)](https://github.com/0PeterAdel/tensor-unlock-lab/forks)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Linux](https://img.shields.io/badge/Linux-NVIDIA%20RTX-76b900)
![Status](https://img.shields.io/badge/status-research%20preview-orange)
[![Release](https://img.shields.io/github/v/release/0PeterAdel/tensor-unlock-lab?include_prereleases)](https://github.com/0PeterAdel/tensor-unlock-lab/releases)

**+86.55% native FP8 dense · 205.23 effective FP8 sparse TFLOPS · +16.30% BF16 training**

[Quick start](#quick-start) · [Performance](#measured-results) · [What sets us apart](#what-sets-us-apart) · [Compatibility](#compatibility) · [Contribute](#contribute)

[Report your GPU](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=compatibility.yml) · [Join the discussion](https://github.com/0PeterAdel/tensor-unlock-lab/discussions) · [Fork & contribute](https://github.com/0PeterAdel/tensor-unlock-lab/fork)

</div>

> [!WARNING]
> Research preview: currently diagnostics, offline reports and opt-in experimental benchmark wrappers. The original sources are archived in the repository. The native tensor-probe, promoted FP8 accuracy, INT4/INT8 accuracy, GEMM and memory and BF16 training wrappers have passed author-reported reference-device runs. User-local CLI installation is available; automated GPU unlock activation and live system rollback are not implemented. It does not itself unlock a GPU. Firmware-level modifications can cause instability, boot failures, warranty concerns and security risks. Do not disable system security or thermal protections.

## Why this project?

Tensor Unlock Lab separates hardware acceleration, numerical correctness and application-level throughput. It documents what improves, what does not, and how to compare the same workload before and after an experimental GPU configuration change. The underlying unlock mechanism is from [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock); this independent research and validation effort is not the original unlock mechanism and is not affiliated with NVIDIA or Acer.

## What sets us apart

A GPU unlock is the starting point, not the finish line. Tensor Unlock Lab extends the research workflow beyond boot-time activation with native CUDA experiments, numerical verification, sparse Tensor Core kernels, workload tuning and reproducible reporting.

| Research dimension | Tensor Unlock Lab |
|---|---|
| Unlock foundation | Uses the original [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) mechanism; full credit to its maintainers |
| Native precision coverage | FP8 E4M3/E5M2, mixed formats, INT4/INT8, FP16/BF16/TF32 |
| Numerical research | Random and long-accumulation FP8 tests; explicit FP32 promotion |
| Structured sparsity | Native FP8, TF32 and integer benchmarks |
| Real AI | Measured BF16 training and quantized LLM inference; negative results included |
| Reproducibility | 24 hash-pinned historical sources, offline report comparator, reference-profile execution gates |
| Community | Open compatibility reporting, independent replication and small PRs welcome |

The upstream README focuses on unlocking tensor throughput and broad GPU support. Our contribution is a deeper, independently documented measurement and optimization layer. We observed FP8 kernel gains even though upstream describes no expected speedup for FP8 models in its typical workload table. These are different workloads, not contradictory head-to-head results. **No controlled comparison establishes that our implementation is faster than upstream or every other unlock project.** Upstream remains the source of the unlock itself; our own accumulation and workload optimizations are separate.

## Quick start

Linux, Git, Python 3.11+ and nvidia-smi required. Clone and run the read-only diagnostic in one command:

```bash
git clone https://github.com/0PeterAdel/tensor-unlock-lab.git && cd tensor-unlock-lab && python3 tensorctl doctor
```

For an existing checkout:

```bash
python3 tensorctl doctor --json > gpu-diagnostic.json
```

No root access, firmware writes, driver changes, package installation or data uploads are performed by the diagnostic. A missing or null target is not proof of an entirely unmodified system. Review diagnostic output before sharing it.

### Install the CLI locally

For reproducible community testing, use the tagged source distribution rather than a moving branch. See [releases](https://github.com/0PeterAdel/tensor-unlock-lab/releases) and [changelog](CHANGELOG.md).

From a reviewed checkout, run:

```bash
python3 install.py
~/.local/bin/tensorctl --version
```

No sudo, pip or network required. Installation automatically prints a read-only adaptive hardware plan (architecture, observed resources, candidate precision and next route). Refresh with `tensorctl hardware-plan`; skip discovery with `python3 install.py --no-discovery`. This installs the tool only, not the GPU unlock. See [installation and removal](docs/INSTALL.md).

## Setup and recovery planning

Run `python3 tensorctl setup-plan` for a read-only inventory of the reference setup, boot target and selected configuration fingerprints. It does not install anything or authorize installation. Use `python3 tensorctl backup-config --out "$HOME/tensorctl-config-snapshot"` to create a private snapshot of the four selected configuration files, and `python3 tensorctl verify-backup --out "$HOME/tensorctl-config-snapshot"` to check its integrity. This is not a stock backup or boot recovery image. See [setup and recovery gates](docs/SETUP.md).

## Offline Stock vs Unlocked reports

Compare existing local benchmark summaries without running GPU workloads:

```bash
python3 tensorctl report --stock stock/summary.json --unlocked unlocked/summary.json
```

Supports multiple summaries per arm, training metadata validation, Ollama prompt matching and output hash audit. See [report documentation](docs/REPORTS.md) for limitations.

## Development: original benchmark source intake

The [source staging guide](docs/IMPORT.md) documents a local-only, allowlisted import workflow with SHA-256 provenance. The original source archive has passed integrity and initial syntax review; its byte-identical repository import is complete. See [historical intake](research/README.md) and [release gates](docs/RELEASE_GATES.md). CPU-only tests cover the diagnostic parser and staging helper; these tests do not exercise CUDA or validate GPU safety.

## Workload optimization profiles

Use `tensorctl optimize-plan --workload bf16-training` (or `qwen-small`, `qwen-4b`) for historical settings and current-condition checks. No workload or system setting changes. The experimental opt-in `tensorctl tune --run --out NEW_DIRECTORY` compares fixed-input BF16 forward microbatches 1, 2 and 4; the initial tuner run passed and retained microbatch 4 (53,114 wall tok/s, no gain over its own baseline). Candidates 1 and 2 failed the combined numerical criterion. Detailed diagnostics also passed: microbatches 1 and 2 differed from the BF16 batch-4 reference at 105 and 115 of 2,048 top-1 positions. The new opt-in precision-audit command compares FP32 and BF16 against an FP32 batch-4 reference; the reference-device unlocked audit completed, with all FP32 arms passing and all BF16 arms failing the strict agreement criterion. See [precision audit evidence](research/validation/2026-11-29-precision-audit.md). No unlock causation established. See [initial tuner evidence](research/validation/2026-11-29-forward-tuner.md). The experimental `tensorctl training-tune --run --out NEW_DIRECTORY` compares training microbatches with constant effective batch and full parameter-update agreement checks; validation pending. See [optimization scope](docs/OPTIMIZATION.md).

## Experimental benchmarks

**One adaptive workflow:** `tensorctl auto` discovers hardware and proposes a bounded GEMM protocol; `tensorctl auto --run --out NEW_DIRECTORY` explicitly opts in, rechecks the runtime gates and saves the discovery report, benchmark and recommendation profile together. No automatic unlock or system changes. [Adaptive workflow guide](docs/HARDWARE_ROUTING.md).

Portable pilot (non-root Linux, existing CUDA PyTorch): `tensorctl portable-benchmark --run --out NEW_DIRECTORY`. Selects bounded matrix sizes from free VRAM, tests eligible precision modes and exports report-derived recommendations with `tensorctl export-profile --report-file NEW_DIRECTORY/summary.json`. CPU and GPU validation status: see [portable benchmark guide](docs/PORTABLE_BENCHMARK.md). No unlock or system settings applied.

Check readiness without launching a GPU workload: `python3 tensorctl preflight`. An optional `--cooldown 120` waits for stable temperatures and low CPU load. The runner never changes system settings or bypasses thermal gates.

List workloads with `python3 tensorctl benchmark`. On the reference laptop only, opt in with `python3 tensorctl benchmark tensor-probe --run --out results/probe-01`. See [requirements and safety limits](docs/BENCHMARKS.md). The tensor-probe wrapper passed 768/768 numerical checks and the promoted FP8 wrapper passed 545,792/545,792 numerical values on the reference device. The integer wrapper subsequently passed 98,304/98,304 numerical checks after an earlier preflight block. GEMM subsequently passed with CPU Turbo manually disabled for the run: FP16 45.7373, BF16 46.718, TF32 21.8908 and FP32 7.4934 TFLOPS. See [GEMM validation](research/validation/2026-11-29-gemm.md). Memory copy verification passed all four tested sizes, with 223.66–224.15 GB/s at 64–256 MiB. See [memory validation](research/validation/2026-11-29-memory.md). The BF16 training wrapper passed 20 forward and 30 training trials at 57,079.44 and 13,162.12 tok/s, respectively. See [BF16 validation](research/validation/2026-11-29-bf16-training.md). See [integer validation](research/validation/2026-11-29-int-accuracy.md). See [native probe](research/validation/2026-11-29-tensor-probe.md) and [FP8 validation](research/validation/2026-11-29-fp8.md).

## Measured results

![Measured before and after compute throughput](assets/performance.svg)

Author-reported local measurements, November 2026. These historical results are not generated by the current preview CLI. Stock and unlocked runs used an 80 W enforced power limit; actual draw varied.

| Workload | Stock | Unlocked | Change |
|---|---:|---:|---:|
| Native FP8 E4M3 dense (TFLOPS) | 61.16 | 114.10 | +86.55% |
| Native TF32 dense (TFLOPS) | 15.23 | 28.34 | +86.10% |
| Native TF32 sparse (effective TFLOPS) | 30.60 | 55.62 | +81.75% |
| FP8 promoted dense (TFLOPS) | 61.77 | 111.21 | +80.03% |
| FP8 promoted sparse (effective TFLOPS) | 120.92 | 205.23 | +69.73% |
| PyTorch BF16 GEMM (TFLOPS) | 29.55 | 47.01 | +59.09% |
| PyTorch FP16 GEMM (TFLOPS) | 29.18 | 46.08 | +57.94% |
| PyTorch TF32 GEMM (TFLOPS) | 14.13 | 21.97 | +55.46% |
| FP32 (TFLOPS) | 7.431 | 7.454 | +0.31% |
| SmolLM2 BF16 forward (tok/s) | 46,803.74 | 56,899.45 | +21.57% |
| SmolLM2 BF16 training (tok/s) | 11,402.86 | 13,261.48 | +16.30% |
| Qwen3-0.6B Q4 prefill (tok/s) | 19,295.93 | 19,870.12 | +2.98% |
| Qwen3-0.6B Q4 decode (tok/s) | 290.64 | 295.19 | +1.57% |
| Qwen3.5-4B Q4 prefill (tok/s) | 3,132.97 | 3,150.43 | +0.56% |
| Qwen3.5-4B Q4 decode (tok/s) | 67.28 | 67.10 | -0.28% |

### Relative throughput gains

```text
FP8 dense          +86.55%  █████████████████
TF32 dense         +86.10%  █████████████████
TF32 sparse        +81.75%  ████████████████
FP8 promoted sp.   +69.73%  ██████████████
BF16 GEMM          +59.09%  ████████████
Real BF16 forward  +21.57%  ████
Real BF16 training +16.30%  ███
Q4 LLM decoding    ~0–2%   ▏
```

Sparse throughput counts logical dense-equivalent operations, not physical dense FLOPS. No broad gaming, VRAM-capacity or memory-bandwidth gain is claimed. Actual power draw increased in several unlocked tests despite the unchanged cap.

## Numerical accuracy

![FP8 accumulation diagnostic and correction](assets/accuracy.svg)

Our chunked FP32 promotion is a custom-kernel correction, not a universal fix to the GPU or its drivers. It passed the tested patterns in both stock and unlocked modes.

## Research milestones

1. Matched Stock/Unlocked measurements for FP16, BF16, TF32, FP32 and FP8.
2. Native FP8 E4M3/E5M2, mixed formats, INT4/INT8 and structured sparsity diagnostics.
3. FP8 accumulation accuracy: chunked accumulation with explicit FP32 promotion corrected the tested long-accumulation patterns in both modes. 545,792 reported numerical values passed per mode. This is not a universal fix for CUDA or PyTorch.
4. CPU thermal investigation and BF16 batch/sequence tuning: 4,756 to 13,210 tok/s in unlocked mode with Turbo disabled temporarily; this tuning gain is separate from unlock gain.
5. Matched real-model training and quantized inference; three short post-reboot unlocked repeatability runs completed with no new CPU throttle counts.

## Compatibility

**Community GPU Validation is open!** Adaptive routing selects the reference preflight, a tiny community smoke candidate, inventory-only, or offline-only; no new GPU is granted access to historical benchmarks. See [adaptive hardware routing](docs/HARDWARE_ROUTING.md). Start with a sanitized, read-only inventory on your existing NVIDIA driver (Linux or Windows where nvidia-smi is available):

```bash
git clone https://github.com/0PeterAdel/tensor-unlock-lab.git
cd tensor-unlock-lab
python3 lab_community.py
```

For an idle non-root Linux machine with existing CUDA-enabled PyTorch, optionally run `python3 lab_community.py --smoke` (tiny 256×256 exact-value matrix products, no stress test or unlock). Do not install or change firmware, drivers, boot or power settings for this contribution. [Community testing guide](docs/COMMUNITY_TESTING.md) · [Submit GPU report](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=compatibility.yml). RTX 3050 and 3060 are priority candidates; smoke hardware validation pending.


| Device | PCI ID | Status |
|---|---|---|
| Acer Predator Helios Neo 16 PHN16-72 / RTX 4060 Laptop 8 GB | 10de:28e0 | Author-tested, one unit |
| Other RTX 4060 Laptop devices | varies | Unverified; diagnostic reports welcome |
| Other RTX 40-series laptop and desktop GPUs | varies | Unverified |
| RTX 3050 / RTX 3060 (desktop and laptop variants) | varies | Priority community candidates; not yet validated |
| Other RTX 30-series / RTX 50-series / other architectures | varies | Unverified |
| Windows | varies | Inventory path implemented; smoke/unlock not validated |

Reference environment: Omarchy/Arch Linux, kernel 7.2.8-9-omarchy, NVIDIA 615.78.08, PyTorch 2.9.1+cu128, i7-14650HX, 16 GB RAM. Compatibility is not transferable solely from a GPU name or PCI ID. See [compatibility record](compatibility/rtx4060-laptop.md).

## Reproducibility and limits

See [methodology](docs/METHODOLOGY.md). Results are author-reported from local logs; the raw evidence package is pending import and redaction. Training used a real 134.5M-parameter model with synthetic inputs, BF16 autocast, batch 4, sequence 512, AdamW, and CPU Turbo temporarily disabled. The final reported unlocked value is the median of three run medians against one Stock run; background activity was not identical. No hours-long reliability or real-dataset quality improvement is established. Ollama output-hash equivalence is pending audit.

## Roadmap

- [x] Document local experimental results and publish read-only diagnostics.
- [x] Add a local-only source staging helper and CPU-only test suite.
- [x] Verify original archive integrity and initial syntax.
- [x] Commit the 24 original benchmark sources and manifest.
- [ ] Import redacted measurement evidence.
- [x] Add initial reference-profile benchmark CLI and sampled thermal gates.
- [x] Validate six historical wrappers on the reference device.
- [ ] Complete independently tested recovery and portable activation.
- [x] Add offline training and Ollama summary comparison.
- [ ] Add portable CPU/GPU telemetry and numerical test suites.
- [ ] Collect independent results, including negative outcomes and unsupported GPUs.

## Contribute

**Your GPU can help build the next compatibility entry. No firmware modification is needed to contribute.**

1. Clone and run `python3 tensorctl doctor --json`.
2. Review and redact the output, then submit a [GPU compatibility report](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=compatibility.yml).
3. Already have matched benchmark data? Submit a [reproduction report](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=reproduction.yml), including failures.
4. Want to write code? Browse [good first issues](https://github.com/0PeterAdel/tensor-unlock-lab/labels/good%20first%20issue), read [CONTRIBUTING.md](CONTRIBUTING.md), fork and open a PR.

If this research helps you, consider starring the repository or sharing it with CUDA, PyTorch and local AI communities. Independent replication matters more than stars.

## Credit and license

Original research tooling and documentation: Peter Adel (@0PeterAdel). MIT license for original repository material only; retain copyright and permission notices when redistributing. Cite the project using [CITATION.cff](CITATION.cff). Upstream code and firmware retain their original licenses and are not bundled in this preview. See [NOTICE](NOTICE).