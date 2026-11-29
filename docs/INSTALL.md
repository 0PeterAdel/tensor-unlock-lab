# User-local CLI installation

From a reviewed checkout, run `python3 install.py` as a normal Linux user with Python 3.11 or newer. No pip, network, sudo or package manager is needed. The installer copies the CLI, its modules, original source archive and license notices under ~/.local/share/tensor-unlock-lab, performs a help smoke test and creates ~/.local/bin/tensorctl. Add ~/.local/bin to PATH if needed. Python and optional benchmark dependencies are not installed.

Use `tensorctl --help` or `~/.local/bin/tensorctl doctor`. No GPU is needed for help or installation. Benchmark constraints remain unchanged. This does not install or activate GPU unlock.

Use `python3 install.py uninstall` from a checkout to remove the user-local installation only. Existing destinations are never intentionally overwritten. Modified installations, unexpected files and unrelated launchers require manual review. For now, upgrade by removing an unchanged installation then installing from a reviewed newer checkout; no automatic update is provided. A local manifest detects accidental modifications, not malicious modification of both files and manifest. Do not place reports or backups inside the installation directory.

The installer is a first user-local distribution path, not a kernel/firmware installer, recovery image or verified system rollback.
