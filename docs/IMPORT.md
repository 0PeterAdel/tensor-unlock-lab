# Original lab import and release gates

Status: source intake ready; original local source not yet received.

The staging utility copies only 24 explicitly named UTF-8 benchmark source files from an existing GPU-Unlock-Lab directory. It does not run them, install dependencies, modify GPU settings, read raw logs or upload anything. Symlinks and oversized/binary files are rejected. SHA-256 identifies the original staged bytes. The archive is for manual review, not public release.

From a checkout:
```bash
python3 tools/stage_lab.py --source "$HOME/GPU-Unlock-Lab" --out "$HOME/tensor-unlock-lab-source-review.zip"
```

Inspect the archive and every file for credentials, machine-specific identifiers, private paths and third-party code before sharing. The allowlist does not guarantee that source contents contain no secrets. Do not publish the archive as-is. Missing and rejected files are recorded in the manifest; no claim of completeness is made.

## Gates before a distributable benchmark release

1. Verify original source hashes against available historical manifests; identify any mismatches and missing files.
2. Review ownership, upstream licenses, hard-coded paths, device selection, dependencies and safety checks. Keep upstream firmware and kernel components out until licensing and recovery are separately reviewed.
3. Preserve original reviewed sources and provenance. Create portable adapters separately; never present changed code as byte-identical historical evidence.
4. Add sanitized numerical summaries and telemetry, match the two modes, and distinguish synthetic microbenchmarks from real-model workloads.
5. Test CPU-only CI; test GPU workloads on the reference hardware with explicit opt-in, bounds and abort conditions. No unsupported GPU activation.
6. Publish a benchmark release only after those tests. A one-command firmware installer is a separate milestone requiring validated compatibility, backups, rollback and reboot recovery.

CI mocks GPU inventory; it cannot validate CUDA performance or hardware safety.
