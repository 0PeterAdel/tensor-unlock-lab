# Setup and recovery planning

`python3 tensorctl setup-plan` produces a read-only JSON inventory for the reference device. No sudo, network access, package operations, GPU workloads, boot changes or firmware writes. The command always returns PLAN_ONLY and execution_allowed=false, even if all detected prerequisites match.

It compares the current boot target with the single GPU PCI address and module parameter; checks EFI Secure Boot status when readable; fingerprints selected configuration files without outputting their contents; and reports whether relevant tools are on PATH. It does not infer a complete bootloader layout, confirm the module version, verify signatures, certify a recovery boot or prove effective unlocking. Review any output before sharing.

## Pinned upstream

The locally tested upstream revision is [7eb51bc](https://github.com/Zagitta/gpu-unlock/tree/7eb51bccae0a0b7e599e084d971170e9a1e82d0c). Its Makefile is GPL-2.0-only and delegates packaging to distribution-specific targets. Its [firmware notice](https://github.com/Zagitta/gpu-unlock/blob/7eb51bccae0a0b7e599e084d971170e9a1e82d0c/firmware/NOTICE.md) distinguishes NVIDIA firmware terms from source licenses. We do not bundle these files, and redistribution approval is not claimed. The future installer must preserve notices and verify exact inputs; no execution path is provided yet.

## Release sequence

1. Inventory exact boot layout, installed packages, kernels, initramfs/UKI artifacts and available disk space.
2. Create a private, complete backup with an integrity manifest; verify the recovery route independently.
3. Test a narrowly scoped setup/rollback transaction against disposable fixture directories, then a recoverable reference system.
4. Only after explicit approval, use reviewed upstream packaging. Never default to all GPUs or modify Secure Boot/security settings.
5. Verify a stock fallback and post-boot state; a successful plan is not a successful install.

Already configured devices must not be reinstalled simply to test planning.

## Current-configuration snapshot

Run `python3 tensorctl backup-config --out "$HOME/tensorctl-config-snapshot"` with a new directory and existing parent. Verify it later with `python3 tensorctl verify-backup --out "$HOME/tensorctl-config-snapshot"`. The four selected setup configuration paths are copied byte-for-byte when present, absent paths are recorded, files are bounded and leaf symlinks refused. The output directory and files use private permissions. SHA-256 verifies contents against the local manifest, not authenticity or bootability. Incomplete output may remain on failure; never treat it as verified. Do not publish snapshot contents: configuration can contain private parameters. No system configuration is modified, no root is required. This captures current settings only, not a stock backup, full ESP/UKI/initramfs/package inventory, or a recovery image. Restore and installation remain disabled.

## Boot inventory and rollback planning

`python3 tensorctl boot-inventory` enumerates selected boot artifact metadata under `/boot`, `/efi` and `/boot/efi`, detects available kernel module directories and queries mount targets/types. Paths may overlap; inaccessible paths and symlinks require manual review. The scan is bounded and does not copy boot files, establish package ownership or prove EFI coverage. No device identifiers or mount options are requested.

`python3 tensorctl rollback-plan --out PATH_TO_PRIVATE_SNAPSHOT` verifies the selected configuration snapshot and compares it with current files. Changed, newly present and missing paths are flagged for review. Unchanged files need no configuration action. No files are restored or deleted. This is not an automatic recovery procedure; execution remains prohibited.

### Restricted boot mounts

A root-only mounted `/boot` (observed VFAT on the reference system) must remain protected. Inaccessible paths are review-required, not evidence of absence. Do not chmod or remount the ESP for this tool. Keep `tensorctl` unprivileged; if a privileged backup is needed, use independently reviewed operating-system tools to read the mounted filesystem into a private local archive. Compare the archive with the mounted files while updates are stopped, and retain a separate integrity hash. A file-level archive does not include partition tables, NVRAM boot entries or package state, and does not prove recovery bootability. Do not restore or publish it without review.

### Offline boot archive verification

For a private directory containing an uncompressed `boot-current.tar` and its GNU `sha256sum` file `SHA256SUMS`, run `python3 tensorctl verify-boot-backup --out PATH_TO_BOOT_BACKUP`. The verifier checks the archive hash, bounded member metadata, unsafe paths, duplicates, unsupported file types and EFI file presence. It does not extract files, verify EFI signatures or prove completeness of the original capture. The local checksum is not a signature. Current boot contents are not a stock recovery image. Keep archives private and retain independent copies.

### Package and DKMS recovery inventory (Arch)

Run `python3 tensorctl package-inventory` as a normal user. This reads installed relevant package versions and DKMS status and looks for exact-version filename candidates under the default `/var/cache/pacman/pkg` directory. Other cache locations and external build outputs are not searched. A candidate is not verified package content or a verified signature; a missing candidate is not proof of unavailability elsewhere. DKMS warnings and records outside current kernel directories are reported, never repaired or removed. Save the JSON privately alongside the existing backup records; it describes the current system, not an atomic snapshot at archive creation time. Package restoration, dependency closure and recovery boot remain unverified.

### Private selected-package bundle

Run `python3 tensorctl bundle-packages --out NEW_PRIVATE_DIRECTORY` to copy exact-version local cache candidates into a new directory. Repeat `--package-dir DIRECTORY` for additional nonrecursive local build output directories. The tool queries package name/version with pacman -Qp, copies package and available detached signature bytes, records SHA-256, and verifies the resulting bundle. `python3 tensorctl verify-package-bundle --out DIRECTORY` repeats verification. PARTIAL means missing packages are explicitly recorded; PASS means all selected package files are captured, not that dependencies, trusted signatures, or recovery are verified. Never upload these private files or install from the bundle without independent trust and recovery checks. No downloading, installation, removal, or rebuilding is performed.

### Isolated configuration rollback rehearsal

Run `python3 tensorctl rehearse-rollback --out PATH_TO_PRIVATE_SNAPSHOT`. It verifies the snapshot, reconstructs selected configuration files inside a new private temporary directory, injects changed content, missing files, mode drift and newly present files, checks detection, restores the fixture and checks idempotence. Scenarios with no eligible paths are NOT_APPLICABLE. The temporary directory is cleaned up; the original snapshot is not changed. No user-selected restoration target, real system writes, root privileges, package operations or reboot are supported. A successful rehearsal does not validate a real rollback, ownership, bootability or package recovery.

### Isolated boot archive rehearsal

Run `python3 tensorctl rehearse-boot --out PATH_TO_BOOT_BACKUP` as a normal user. After offline verification, the same open archive is read into a newly allocated private temporary directory under HOME. Files are streamed, hashed, reread and compared; the fixture is removed on completion. Free space for the payload plus 128 MiB is required. No caller-selected restore target, boot mount writes, archive permission/ownership restoration, EFI execution or package restoration is supported. This is not a boot test or a live rollback.
