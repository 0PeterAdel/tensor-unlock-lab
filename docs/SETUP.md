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
