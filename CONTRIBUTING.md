# Contributing to Tensor Unlock Lab

Every GPU report counts. You do not need to unlock your GPU, run a stress test or have CUDA development experience to contribute.

## Start here

- [GPU inventory](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=compatibility.yml): run the read-only doctor, redact the output and submit it.
- [Benchmark reproduction](https://github.com/0PeterAdel/tensor-unlock-lab/issues/new?template=reproduction.yml): share existing matched evidence, positive or negative.
- [Good first issues](https://github.com/0PeterAdel/tensor-unlock-lab/labels/good%20first%20issue): documentation, parsers, CPU-only tests.
- [Discussions](https://github.com/0PeterAdel/tensor-unlock-lab/discussions): ask before attempting risky hardware changes.

## Code contributions

Fork the repository, clone your fork, create a branch, run `python3 -m unittest discover -s tests -v`, then open a small PR. Do not edit byte-identical historical sources in research/original; put new implementations elsewhere. Include tests and preserve upstream credit. No GPU is needed for CPU-only tests.

## Evidence standard

Include PCI ID, board/laptop, kernel, driver, commit, workload seed, power cap and draw, temperatures, CPU state and all per-run outcomes. Redact identifiers and secrets. No claim of support based on a matching name or a single run. Do not bypass thermal gates or experiment with unsupported firmware for this project. Negative outcomes are valuable.
