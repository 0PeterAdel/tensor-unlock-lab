# Contributing to Tensor Unlock Lab

**Every GPU report, test, correction and reproducible result matters.** Whether you are new to open source, a Linux user, a CUDA developer or an AI researcher, you are welcome here. You do not need an unlocked GPU to contribute.

[Good first issues](https://github.com/0PeterAdel/tensor-unlock-lab/labels/good%20first%20issue) · [Help wanted](https://github.com/0PeterAdel/tensor-unlock-lab/labels/help%20wanted) · [Discussions](https://github.com/0PeterAdel/tensor-unlock-lab/discussions) · [Report a GPU](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=compatibility.yml)

## Choose how to contribute

| Your interest | Where to start | GPU required? |
|---|---|---|
| First open-source contribution | Documentation, mocked tests, parser edge cases | No |
| Hardware compatibility | Read-only inventory and compatibility report | NVIDIA GPU for inventory |
| Python development | CLI, reports, setup planning, backup verification | No |
| CUDA and numerical research | Precision, accumulation, sparsity and correctness experiments | For hardware execution only |
| AI workload optimization | Matched training/inference measurements, methodology review | For GPU measurements only |
| Research and documentation | Reproducibility, evidence review, clear explanations | No |

Negative results, unsupported configurations and reproducible failures are just as useful as speedups.

## Make your first contribution

1. Browse the [open issues](https://github.com/0PeterAdel/tensor-unlock-lab/issues). For an unassigned task, leave a short comment describing what you intend to work on. Coordinate before larger changes so that efforts do not overlap.
2. [Fork the repository](https://github.com/0PeterAdel/tensor-unlock-lab/fork), clone **your fork**, and create a focused branch. Replace YOUR_GITHUB_USERNAME with your actual GitHub username.

   ```bash
   git clone https://github.com/YOUR_GITHUB_USERNAME/tensor-unlock-lab.git
   cd tensor-unlock-lab
   git remote add upstream https://github.com/0PeterAdel/tensor-unlock-lab.git
   git fetch upstream
   git switch -c fix/my-contribution upstream/main
   ```

3. Make a small, focused change. Add a regression test for a bug fix; do not change unrelated files.
4. Run the CPU-only tests (Python 3.11 or newer; no CUDA, sudo or physical GPU needed):

   ```bash
   python3 -m unittest discover -s tests -v
   git diff --check
   git status --short
   ```

5. Review your diff, stage only intended files, commit with a descriptive message (for example, `test: reject malformed GPU inventory`), and push your branch.

   ```bash
   git push -u origin fix/my-contribution
   ```

6. Open a pull request against the upstream repository's `main` branch. Link the relevant issue (use `Closes #N` if the change fully resolves it). Describe what changed, why, tests actually run, and any limitations.

### Review and merge

Maintainers review scope, correctness, safety, evidence and CI. GitHub may require a maintainer to approve workflow execution for first-time fork contributors; this is not a test failure. If changes are requested, push them to the same branch rather than opening another PR. A passing CI run alone does not establish hardware correctness. Merge is subject to review; no guaranteed response time or merge is promised. Attribution is preserved through the PR and commit history.

## Repository map

| Path | Purpose |
|---|---|
| `tensorctl` | Command-line entry point and GPU inventory |
| `lab_benchmark.py` | Reference-profile workload runner and thermal gates |
| `lab_report.py` | Offline matched comparisons |
| `lab_setup.py`, `lab_backup.py` | Read-only setup planning and private configuration snapshots |
| `tests/` | CPU-only unit and regression tests |
| `research/original/` | Hash-pinned original research sources; preserve byte identity |
| `research/validation/`, `compatibility/` | Evidence records and tested configurations |
| `docs/` | Methodology, release gates and user/developer guides |

Use existing Python conventions, the standard library where practical, explicit error handling, and descriptive test names. Mock hardware and subprocesses in CPU-only tests. New tests should cover failure cases as well as successful paths. Place improved implementations outside `research/original/`; do not silently edit historical sources or their manifest. Discuss changes to dependencies, boot behavior, safety limits or benchmark protocols before implementation.

## Report hardware compatibility

Start with the separate privacy-minimized community inventory on a machine with nvidia-smi:

```bash
python3 lab_community.py
```

Review the output and submit a [GPU compatibility report](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=compatibility.yml). A matching GPU name or PCI ID alone does not establish support. You do not need to activate an unlock, change firmware, change your bootloader or run a stress test to participate.

## Contribute reproducible research

Read the [methodology](docs/METHODOLOGY.md) and [benchmark restrictions](docs/BENCHMARKS.md). Share existing matched results through the [reproduction form](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=reproduction.yml).

Include:

- GPU model and PCI ID, system model, Linux/kernel, NVIDIA driver and relevant software versions.
- Exact commit, source/binary hashes, workload, precision, seed and model revision where applicable.
- Matched stock/unlocked settings, power cap **and actual draw**, CPU configuration, temperatures, warmups and trial counts.
- Per-run measurements, numerical checks, aggregation method, failures and reasons for excluded runs.

Distinguish physical dense FLOPS from effective sparse FLOPS, functional correctness from throughput, and author-reported results from independent reproduction. Do not infer application gains from a microbenchmark alone. Report hardware limitations and uncertainty alongside positive findings.

## Safety, privacy and licensing

This is a research preview, not a validated general-purpose installer. Historical GPU benchmark and tuner execution remains restricted to the reference profile. An independent optional tiny community smoke is implemented for non-root Linux; see [community testing](docs/COMMUNITY_TESTING.md). Do not bypass thermal or compatibility gates, disable security features, install unreviewed kernel modules, or run concurrent heavy workloads for this project. Installation and actual restore are not implemented.

Never submit raw private configuration snapshots, credentials, serial numbers, UUIDs, or sensitive logs. Use the [security reporting guidance](SECURITY.md) for vulnerability details instead of public issues. Keep contributions respectful and focused on technical discussion.

Submit only material you have the right to license. Original repository contributions follow [MIT](LICENSE); upstream software, firmware and third-party material retain their original terms. Preserve attribution and read [NOTICE](NOTICE) before introducing third-party code. Do not bundle NVIDIA firmware or proprietary binaries.

Thank you for helping make GPU performance research more measurable, reproducible and accessible.
