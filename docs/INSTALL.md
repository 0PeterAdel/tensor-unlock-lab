# User-local CLI installation

From a reviewed checkout, run `python3 install.py` as a normal Linux user with Python 3.11 or newer. No pip, network, sudo or package manager is needed. The installer copies the CLI, its modules, original source archive and license notices under ~/.local/share/tensor-unlock-lab, performs a help smoke test and creates ~/.local/bin/tensorctl. Add ~/.local/bin to PATH if needed. Python and optional benchmark dependencies are not installed.

Use `tensorctl --help` or `~/.local/bin/tensorctl doctor`. No GPU is needed for help or installation. Benchmark constraints remain unchanged. This does not install or activate GPU unlock.

Use `python3 install.py uninstall` from a checkout to remove the user-local installation only. Existing destinations are never intentionally overwritten. Modified installations, unexpected files and unrelated launchers require manual review. Upgrade an unchanged installation from a reviewed newer checkout with `python3 install.py upgrade`. It stages and verifies the new tree before switching directories, smoke-tests the published CLI and attempts to restore the prior tree on ordinary errors. The previous installation remains in a private directory printed on success. Do not run other installer operations concurrently or use the CLI during switching. A hard interruption can leave a temporary launcher outage; inspect the retained previous tree rather than deleting it. No automatic network update or power-loss atomicity is claimed. A local manifest detects accidental modifications, not malicious modification of both files and manifest. Do not place reports or backups inside the installation directory.

The installer is a first user-local distribution path, not a kernel/firmware installer, recovery image or verified system rollback.

Install and upgrade automatically print a fresh read-only hardware plan using installed discovery code, without importing PyTorch or launching CUDA compute. Discovery failure does not undo successful installation; offline tools remain usable. Use `--no-discovery` to skip it or `tensorctl hardware-plan` to refresh. The report is printed, not cached as authorization. See [hardware routing](HARDWARE_ROUTING.md).

## Versioned source distributions

Download the source archive from the GitHub release page, extract it to a new directory and review it. Run `python3 install.py` (or `python3 install.py upgrade` for an existing installation). Check `tensorctl --version`. The launcher uses `python3` from PATH; for GPU workloads use an existing CUDA-enabled PyTorch environment and run its Python interpreter with `tensorctl` from the extracted source, for example `python tensorctl auto`. No GPU dependencies are bundled or installed automatically.
