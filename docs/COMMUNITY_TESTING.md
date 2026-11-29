# Community GPU validation

Priority: RTX 3050 and RTX 3060, desktop and laptop variants separately. Other NVIDIA GPUs welcome. A GPU name, architecture or upstream success report is not our compatibility certification.

## Level 0 — inventory (no GPU compute)

Clone the repo, review the code, then run:

```sh
python3 lab_community.py > gpu-report.json
git rev-parse HEAD
```

On Windows use `python lab_community.py` with Python 3.11+ and nvidia-smi on PATH. No installation, administrator/root permissions, CUDA toolkit or PyTorch needed for inventory. No device serial, UUID, hostname, usernames, raw boot arguments or private paths are intentionally collected. Review the JSON before posting. Multi-GPU inventory is supported; smoke is not.

## Level 1 — optional tiny smoke

Only non-root Linux, one visible NVIDIA GPU, existing CUDA-enabled PyTorch, idle machine, reliable CPU/GPU temperature sensors, at least 1024 MiB free GPU memory and AC power for laptops. Do not change settings to force eligibility. Close other GPU workloads first. Run:

```sh
python3 lab_community.py --smoke > gpu-smoke.json
```

Uses one 256×256 matrix multiply per FP32 and FP16 and optional native-BF16 capability reported by PyTorch, exact integer-valued inputs, deterministic seed, CPU FP32 reference. Initial CPU <70 C, GPU <60 C, GPU utilization <=20%; post-run CPU <85 C and GPU <75 C; 30-second subprocess timeout. Pre/post checks are not continuous monitoring; this is deliberately not a stress or performance test. No unsupported FP8/TF32 kernel is launched. No unlock activation, driver change, downloads or model training. Missing sensors, dependency, battery or unsupported configuration may block. Do not bypass gates; submit BLOCKED too. Windows is inventory-only.

## Report back

Open [GPU compatibility report](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=compatibility.yml), provide exact commit, GPU model (desktop/laptop), operating system, sanitized inventory and optional smoke. Include negative results; no fork or PR required. Never post secrets, device identifiers, full boot configs or raw private logs. Contributors may later open a documentation PR linking reviewed evidence.

## Evidence levels

| Level | Meaning |
|---|---|
| L0 | Inventory collected |
| L1 | Tiny correctness smoke completed |
| L2 | Architecture-specific bounded benchmark reviewed and passed |
| L3 | Matched stock/modified workload measurements with verified recovery and separate operator consent |
| L4 | Independent reproducibility and sustained safety/recovery evidence |

L0/L1 do not establish unlock compatibility or acceleration. L2–L4 are not available for new devices yet. Historical reference-device runners remain restricted; no changes to their gates. Do not install an unlock just to submit a report.

## More devices

Recruit owners of Ampere/Ada/Turing/Blackwell devices and university lab operators who have permission to run read-only inventory. Hosted notebooks can test ordinary CUDA portability when a GPU is assigned, not kernel/firmware unlock activation. Managed environments often lack CPU sensors or expose multiple GPUs, so the local smoke may correctly block. No paid access needed for the contribution workflow.

Use `python3 lab_hardware.py` (or installed `tensorctl hardware-plan`) for an adaptive next-step recommendation. This is a read-only route, not approval to execute or proof of unlock support. Windows users can use `python lab_hardware.py` directly; the user-local installer is still Linux-only.

After the tiny smoke, the optional experimental portable benchmark is available on eligible Linux systems. Read [portable benchmark](PORTABLE_BENCHMARK.md) before opting in; hardware validation is pending. Report failures, do not bypass gates.
