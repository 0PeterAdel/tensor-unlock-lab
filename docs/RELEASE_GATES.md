# Release gates

| Gate | Status |
|---|---|
| Research preview and diagnostics | Published |
| CPU-only report comparator | Published |
| Original archive integrity and syntax | Verified during intake |
| Original sources committed to GitHub | Published: 68547a7 |
| Initial benchmark wrappers | Implemented; CPU-only CI passed |
| Hardware validation | 6/6 historical benchmark wrappers PASS on author reference device; independent replication pending |
| Read-only preflight, bounded cooldown, throttle monitoring | Author transcript at f646148: preflight blocked under load, subsequent isolated integer test PASS; broader validation pending |
| Setup planning | Reference-device author transcript PASS (32f3d62); CPU CI passed; execution prohibited |
| Current configuration snapshot and integrity verification | Reference-device author transcript PASS (c66a561); 4/4 selected files, 43/43 local tests; not full recovery |
| Boot artifact inventory and configuration rollback planning | Author transcript at 2cbd702: 50/50 tests, 4/4 unchanged; boot scan blocked by permissions; no restore execution |
| Current boot file archive | Author transcript at 9173e9a: GNU tar comparison and SHA-256 PASS; 29 entries; not full system recovery |
| Offline boot archive verifier | Reference-device author transcript PASS (eed0179); 60/60 tests; 29 entries, 5 EFI files |
| Package and DKMS recovery inventory | Author transcript at a5006dc: 66/66 tests; 25/29 cache candidates; both current kernels report clean DKMS installs |
| Selected-package recovery bundle | Author transcript at d60a6d8: 71/71 tests, 27/29 copied and verified; 2 missing; trust and dependency closure unverified |
| Isolated configuration rollback rehearsal | Author transcript at 01cdc74: 74/74 tests, three applicable scenarios restored 4/4 files; new files N/A; no live restore |
| Isolated boot archive file rehearsal | Author transcript at e85123b: 77/77 tests, 18/18 restored hashes, 1,221,201,003 payload bytes, fixture cleaned; no EFI execution |
| User-local CLI installation/removal | Author transcript at f95c99a: 81/81 tests, installed CLI help/doctor/setup-plan passed; no GPU activation |
| User-local CLI upgrade | Author transcript at 4af5e20: 84/84 tests, upgrade succeeded, previous tree retained |
| Historical workload optimization profiles | Author transcript at 4a527be: 90/90 tests; all profiles correctly blocked by current conditions |
| Guarded historical BF16 training reproduction | 96/96 local CPU tests and CPU CI PASS at f646148; BF16 GPU run PASS at 60cb598 |
| Experimental forward microbatch tuner | Initial run PASS at b5f65b8; 102/102 local tests and CI PASS; microbatch 4 retained, 0% gain over baseline; schema 2 PASS at ac30a09; 107/107 local tests and CI PASS; both smaller batches rejected; no settings applied |
| FP32-reference precision audit | 111/111 local tests and CI PASS at 7b7e966; unlocked audit complete, 3/3 FP32 and 0/3 BF16 strict agreement; fresh stock audit deferred by maintainer; no selection or settings applied |
| Offline precision audit comparison | 115/115 local CPU tests and CI PASS at 08e9787; fresh matched stock evidence deferred |
| Training microbatch tuner | CPU CI PASS at e31ef17; hardware validation pending; no settings applied |
| Community inventory and tiny CUDA smoke | CPU CI PASS at 4b94ab1; external hardware validation pending; reference gates unchanged |
| Adaptive hardware routing at install/upgrade | CPU CI PASS at 884907e; no automatic GPU execution |
| Portable GEMM pilot and offline recommendation export | CPU CI PASS at f026d82; reference-device run PASS at 95b5655; no unlock activation |
| Unified adaptive workflow | 157/157 CPU tests and reference-device auto run PASS at 95b5655; see [evidence](../research/validation/2026-11-29-adaptive-auto.md); independent replication pending |
| Firmware installation, complete recovery coverage and recovery execution | Not implemented |
| Community source alpha v0.1.0-alpha.1 | Candidate; release requires CPU CI and source archive install/upgrade/removal smoke tests; no unlock activation |
| Stable v0.1.0 / universal unlock | Not authorized by validation yet |

The historical archive can be imported without root access:
```bash
python3 tools/import_lab.py --archive "$HOME/tensor-unlock-lab-source-review-20261128-232656.zip"
```

Review `research/original/` and stage only the imported files. Do not commit unrelated private files. Keep experimental runners separate from production commands; require explicit GPU workload consent, compatibility checks, fail-closed monitoring, bounded runtime, and no automatic changes to system power, boot or security settings.

The preview must remain clearly labeled until original code and portable execution paths are validated. A successful CPU-only workflow does not certify hardware behavior.
